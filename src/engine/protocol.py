import dataclasses
import math
import threading
import torch
import torch.distributed as dist

from src.logging_utils import get_logger

logger = get_logger(__name__)

MAGIC = 0x4C545850
VERSION = 7
PACK_ALIGN_BYTES = 256
POOL_ROUND_BYTES = 1 << 20
FIRST_SEQ = 1
KIND_PASS = 1
KIND_STATE = 2
KIND_REF_TOKENS = 3
KIND_LATENTS = 4
KIND_DECODE = 5
KIND_ABORT = 6
KIND_NAMES = {
    KIND_PASS: "pass",
    KIND_STATE: "stage state",
    KIND_REF_TOKENS: "reference tokens",
    KIND_LATENTS: "step latents",
    KIND_DECODE: "decode latents",
    KIND_ABORT: "abort",
}

DTYPE_IDS = {torch.bfloat16: 1, torch.float16: 2, torch.float32: 3, torch.int64: 4, torch.bool: 5}
ID_DTYPES = {identifier: dtype for dtype, identifier in DTYPE_IDS.items()}
MAX_TENSOR_DIMS = 3
# A message carries a fixed, small set of tensors, so a header naming more than this is corrupt
# rather than merely large. The bound is checked before any buffer is sized from that header.
MAX_PAYLOAD_TENSORS = 64


@dataclasses.dataclass(frozen=True)
class MessageHeader:
    """The fields that travel with every message."""
    request_id: int
    lane: int
    stage: int
    step: int
    kind: int
    pass_code: int = 0
    batch: int = 0
    reuse: bool = False
    cache_epoch: int = -1
    video_tokens: int = 0
    video_width: int = 0
    audio_tokens: int = 0
    audio_width: int = 0
    payload_count: int = 0
    seq: int = 0
    carries_conditioning: bool = False

    def describe(self):
        return (
            f"{KIND_NAMES.get(self.kind, self.kind)} request {self.request_id} lane {self.lane} "
            f"stage {self.stage + 1} step {self.step} pass {self.pass_code} batch {self.batch} "
            f"seq {self.seq}"
        )


def _describe_payload(tensors):
    if len(tensors) > MAX_PAYLOAD_TENSORS:
        raise ValueError(
            f"This message carries {len(tensors)} payload tensors, above {MAX_PAYLOAD_TENSORS}."
        )
    descriptor = []
    described = []
    for tensor in tensors:
        if tensor.ndim > MAX_TENSOR_DIMS:
            raise ValueError(
                f"Payload tensors may have at most {MAX_TENSOR_DIMS} dimensions, got {tuple(tensor.shape)}."
            )
        dtype_id = DTYPE_IDS.get(tensor.dtype)
        if dtype_id is None:
            raise ValueError(f"Payload tensors cannot be sent as {tensor.dtype}.")
        shape = tuple(tensor.shape)
        descriptor.append((dtype_id, shape))
        described.append((tensor.dtype, shape))
    return tuple(descriptor), described


def _parse_descriptor(descriptor, payload_count):
    """Validate a CPU pipe payload descriptor and resolve its dtypes and shapes."""
    if not 0 <= payload_count <= MAX_PAYLOAD_TENSORS:
        raise RuntimeError(
            f"The peer channel announced {payload_count} payload tensors, above {MAX_PAYLOAD_TENSORS}; "
            "the halves are out of step."
        )
    if len(descriptor) != payload_count:
        raise RuntimeError(
            f"Header announced {payload_count} payload tensors, but descriptor holds {len(descriptor)}."
        )
    described = []
    for index, (dtype_id, shape) in enumerate(descriptor):
        dtype = ID_DTYPES.get(dtype_id)
        if dtype is None:
            raise RuntimeError(
                f"Payload tensor {index} names dtype code {dtype_id}, which this engine does not know."
            )
        if not 0 <= len(shape) <= MAX_TENSOR_DIMS:
            raise RuntimeError(
                f"Payload tensor {index} names {len(shape)} dimensions, above {MAX_TENSOR_DIMS}."
            )
        if any(dimension < 0 for dimension in shape):
            raise RuntimeError(f"Payload tensor {index} names negative dimensions {tuple(shape)}.")
        described.append((dtype, tuple(shape)))
    return described


def _align_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


def plan_pack_layout(described):
    """Compute aligned byte offsets and total packed buffer bytes for `(dtype, shape)` entries."""
    offsets = []
    cursor = 0
    for dtype, shape in described:
        numel = math.prod(shape)
        if numel == 0:
            offsets.append(-1)
            continue
        offset = _align_up(cursor, PACK_ALIGN_BYTES)
        offsets.append(offset)
        cursor = offset + numel * dtype.itemsize
    total_bytes = _align_up(cursor, PACK_ALIGN_BYTES) if cursor > 0 else 0
    return offsets, total_bytes


def pack_tensors(tensors, offsets, *, buffer):
    """Copy non-empty tensors into aligned slices of one contiguous uint8 buffer."""
    for tensor, offset in zip(tensors, offsets):
        if offset < 0:
            continue
        nbytes = tensor.numel() * tensor.element_size()
        target = buffer[offset : offset + nbytes].view(tensor.dtype).view(tensor.shape)
        target.copy_(tensor)


def unpack_views(buffer, described, offsets, device):
    """Build zero-copy typed views over a received packed buffer (and empty tensors for size-0 items)."""
    views = []
    for (dtype, shape), offset in zip(described, offsets):
        if offset < 0:
            views.append(torch.empty(shape, dtype=dtype, device=device))
        else:
            nbytes = math.prod(shape) * dtype.itemsize
            views.append(buffer[offset : offset + nbytes].view(dtype).view(shape))
    return views


class PackedBufferPool:
    """Bounded reusable byte-buffer pool with optional CUDA event synchronization between streams."""
    def __init__(self, device, max_buffers=4):
        self.device = torch.device(device)
        self._max_buffers = max(1, int(max_buffers))
        self._lock = threading.Lock()
        self._free = []
        self._in_use = 0
        self._closed = False
        self.hits = 0
        self.misses = 0
        self.peak_buffers = 0

    def acquire(self, nbytes, *, wait_stream=None):
        """Return a reusable uint8 buffer with at least `nbytes` capacity."""
        evicted = None
        with self._lock:
            best_idx = -1
            best_size = None
            for idx, (buf, _) in enumerate(self._free):
                cap = buf.numel()
                if cap >= nbytes and (best_size is None or cap < best_size):
                    best_idx = idx
                    best_size = cap
            if best_idx >= 0:
                buf, ready_event = self._free.pop(best_idx)
                self.hits += 1
                self._in_use += 1
                self.peak_buffers = max(self.peak_buffers, self._in_use + len(self._free))
            else:
                buf = None
                ready_event = None
                self.misses += 1
                if self._free and self._in_use + len(self._free) >= self._max_buffers:
                    smallest_idx = min(range(len(self._free)), key=lambda i: self._free[i][0].numel())
                    evicted = self._free.pop(smallest_idx)
                self._in_use += 1
                self.peak_buffers = max(self.peak_buffers, self._in_use + len(self._free))
        if evicted is not None:
            evicted_buf, evicted_event = evicted
            # Synchronize before dropping so PyTorch's caching allocator cannot reuse GPU memory mid-kernel.
            if evicted_event is not None:
                evicted_event.synchronize()
            logger.debug(
                f"Evicted {evicted_buf.numel()}-byte pooled buffer to stay within {self._max_buffers} buffers"
            )
            del evicted_buf
        if buf is not None:
            if wait_stream is not None and ready_event is not None:
                wait_stream.wait_event(ready_event)
            return buf
        alloc_bytes = (
            _align_up(nbytes, POOL_ROUND_BYTES)
            if nbytes >= POOL_ROUND_BYTES
            else _align_up(nbytes, PACK_ALIGN_BYTES)
        )
        try:
            return torch.empty((alloc_bytes,), dtype=torch.uint8, device=self.device)
        except BaseException:
            self.discard()
            raise

    def discard(self):
        with self._lock:
            self._in_use = max(0, self._in_use - 1)

    def release(self, buffer, *, ready_event=None):
        if buffer is None:
            return
        with self._lock:
            self._in_use = max(0, self._in_use - 1)
            if not self._closed and len(self._free) + self._in_use < self._max_buffers:
                self._free.append((buffer, ready_event))
                return
        if ready_event is not None:
            ready_event.synchronize()

    def clear(self):
        with self._lock:
            self._closed = True
            dropped = list(self._free)
            self._free.clear()
        for _, ready_event in dropped:
            if ready_event is not None:
                ready_event.synchronize()

    def stats(self):
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "peak_buffers": self.peak_buffers,
            }


class Outbound:
    def __init__(
        self,
        works,
        buffer,
        *,
        pack_event=None,
        pool=None,
        packed_bytes=0,
        logical_tensors=0,
        nccl_ops=0,
    ):
        self.works = works
        # A send reads its buffer asynchronously, so the packed slab must outlive the work handle.
        self.buffer = buffer
        self.pack_event = pack_event
        self.pool = pool
        self.packed_bytes = packed_bytes
        self.logical_tensors = logical_tensors
        self.nccl_ops = nccl_ops

    def complete(self):
        return (self.pack_event is None or self.pack_event.query()) and (
            not self.works or all(work.is_completed() for work in self.works)
        )

    def release(self):
        if self.pool is not None and self.buffer is not None:
            self.pool.release(self.buffer, ready_event=None)
        self.buffer = None
        self.works = []
        self.pack_event = None


def _post(group, peer, tensors, operation):
    """Post one payload batch over the directional NCCL communicator."""
    return dist.batch_isend_irecv([dist.P2POp(operation, tensor, peer, group) for tensor in tensors])


def post_send(group, peer, peer_connection, header, tensors, *, send_stream, send_pool=None):
    """Pack payload tensors into one contiguous buffer, send metadata, and post one async NCCL send."""
    if header.payload_count != len(tensors):
        raise ValueError(
            f"Header payload_count {header.payload_count} does not match {len(tensors)} tensor(s)."
        )
    descriptor, described = _describe_payload(tensors)
    offsets, total_bytes = plan_pack_layout(described)
    if total_bytes == 0:
        peer_connection.send((MAGIC, VERSION, header, descriptor))
        return Outbound([], None, packed_bytes=0, logical_tensors=len(tensors), nccl_ops=0)
    device = next(tensor.device for tensor in tensors if tensor.numel() > 0)
    compute_stream = torch.cuda.current_stream(device)
    ready_event = torch.cuda.Event()
    ready_event.record(compute_stream)
    with torch.cuda.stream(send_stream):
        send_stream.wait_event(ready_event)
        buffer = (
            send_pool.acquire(total_bytes, wait_stream=send_stream)
            if send_pool is not None
            else torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        )
        pack_tensors(tensors, offsets, buffer=buffer)
        if compute_stream != send_stream:
            for tensor in tensors:
                if tensor.numel() > 0:
                    tensor.record_stream(send_stream)
        pack_event = torch.cuda.Event()
        pack_event.record(send_stream)
        peer_connection.send((MAGIC, VERSION, header, descriptor))
        works = _post(group, peer, [buffer[:total_bytes]], dist.isend)
    return Outbound(
        works,
        buffer,
        pack_event=pack_event,
        pool=send_pool,
        packed_bytes=total_bytes,
        logical_tensors=len(tensors),
        nccl_ops=len(works),
    )


class InboundTransfer:
    """One asynchronously queued message whose packed buffer is exposed as zero-copy views."""
    def __init__(
        self,
        header,
        buffers,
        works,
        device,
        *,
        recv_stream=None,
        packed_buffer=None,
        recv_pool=None,
        pooled=False,
        packed_bytes=0,
        logical_tensors=0,
        nccl_ops=0,
    ):
        self.header = header
        self._buffers = buffers
        self._works = works
        self._device = device
        self._recv_stream = recv_stream
        self._packed_buffer = packed_buffer
        self._recv_pool = recv_pool
        self._pooled = pooled
        self.packed_bytes = packed_bytes
        self.logical_tensors = logical_tensors
        self.nccl_ops = nccl_ops
        self._finished = False

    def finish(self):
        if self._finished:
            raise RuntimeError("A completed inbound transfer was finished twice.")
        for work in self._works:
            work.wait()
        if self._recv_stream is not None and self._packed_buffer is not None and not self._pooled:
            compute_stream = torch.cuda.current_stream(self._device)
            if compute_stream != self._recv_stream:
                self._packed_buffer.record_stream(compute_stream)
        self._works = []
        self._finished = True
        return self.header, self._buffers

    def release(self):
        if self._pooled and self._recv_pool is not None and self._packed_buffer is not None:
            if self._finished:
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(self._device))
                self._recv_pool.release(self._packed_buffer, ready_event=ready_event)
            else:
                self._recv_pool.discard()
        self._packed_buffer = None
        self._buffers = []
        self._works = []


def post_recv(group, peer, envelope, device, recv_stream, recv_pool=None):
    """Acquire a single receive buffer from peer metadata, post one NCCL irecv, and unpack views."""
    magic, version, header, descriptor = envelope
    if magic != MAGIC:
        raise RuntimeError(
            f"The peer channel produced {magic:#x} where a message header should start; "
            "the two halves are out of step with each other."
        )
    if version != VERSION:
        raise RuntimeError(f"Message protocol version {version} arrived, expected {VERSION}.")
    described = _parse_descriptor(descriptor, header.payload_count)
    offsets, total_bytes = plan_pack_layout(described)
    if total_bytes == 0:
        buffers = [torch.empty(shape, dtype=dtype, device=device) for dtype, shape in described]
        return InboundTransfer(
            header,
            buffers,
            [],
            device,
            recv_stream=recv_stream,
            packed_bytes=0,
            logical_tensors=len(described),
            nccl_ops=0,
        )
    pooled = recv_pool is not None and header.kind == KIND_PASS
    with torch.cuda.stream(recv_stream):
        packed_buffer = (
            recv_pool.acquire(total_bytes, wait_stream=recv_stream)
            if pooled
            else torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        )
        works = _post(group, peer, [packed_buffer[:total_bytes]], dist.irecv)
        buffers = unpack_views(packed_buffer, described, offsets, device)
    return InboundTransfer(
        header,
        buffers,
        works,
        device,
        recv_stream=recv_stream,
        packed_buffer=packed_buffer,
        recv_pool=recv_pool,
        pooled=pooled,
        packed_bytes=total_bytes,
        logical_tensors=len(described),
        nccl_ops=len(works),
    )

import contextlib
import dataclasses
import mmap
import multiprocessing.reduction
import os
import tempfile
import torch
import torch.nn as nn

from src.device_memory import BYTES_PER_GB, release_device_memory, require_device_capacity
from src.logging_utils import get_logger
from src.telemetry import trace_span

logger = get_logger(__name__)

PINNED_ALIGNMENT_BYTES = 256
PINNED_SLAB_BYTES = 2 * 1024 ** 3
BOUNCE_BUFFER_BYTES = 256 * 1024 * 1024
MIN_FREE_FRACTION = 0.05


def _create_shared_fd(size, name):
    """Allocate an anonymous shared-memory file descriptor of `size` bytes."""
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(name)
    else:
        fd, path = tempfile.mkstemp(prefix=f"{name}_")
        os.unlink(path)
    try:
        os.ftruncate(fd, size)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _collect_module_storages(module):
    """Collect deduplicated storage blocks and all parameter/buffer targets pointing to them."""
    seen_tensors = set()
    raw_groups = {}
    for _, param in module.named_parameters(recurse=True, remove_duplicate=False):
        if id(param) in seen_tensors:
            continue
        seen_tensors.add(id(param))
        if param.device.type == "meta":
            raise RuntimeError("Cannot stage a module with meta tensors.")
        storage = param.untyped_storage()
        raw_groups.setdefault(storage.data_ptr(), [storage, []])[1].append(param)
    for _, buf in module.named_buffers(recurse=True, remove_duplicate=False):
        if id(buf) in seen_tensors:
            continue
        seen_tensors.add(id(buf))
        if buf.device.type == "meta":
            raise RuntimeError("Cannot stage a module with meta buffers.")
        storage = buf.untyped_storage()
        raw_groups.setdefault(storage.data_ptr(), [storage, []])[1].append(buf)
    return raw_groups


class SharedModuleSlabs:
    """Pack a frozen module's weights into anonymous shared-memory slabs once for all workers."""
    def __init__(self, fds, manifest, total_bytes, raw_storage_count):
        self._fds = list(fds)
        self.manifest = manifest
        self.total_bytes = total_bytes
        self.raw_storage_count = raw_storage_count

    @classmethod
    def from_module(cls, module, name):
        """Serialize a CPU module into aligned shared-memory slabs and a rebinding manifest."""
        named_targets = {}
        for param_name, param in module.named_parameters(recurse=True, remove_duplicate=False):
            named_targets[id(param)] = ("param", param_name)
        for buf_name, buf in module.named_buffers(recurse=True, remove_duplicate=False):
            named_targets[id(buf)] = ("buffer", buf_name)

        raw_groups = _collect_module_storages(module)
        raw_storage_count = len(raw_groups)
        total_bytes = 0
        nonempty = []
        empty_keys = []
        for storage_key, (storage, _) in raw_groups.items():
            nbytes = storage.nbytes()
            if nbytes == 0:
                empty_keys.append(storage_key)
            else:
                nonempty.append((storage_key, nbytes))
                total_bytes += nbytes

        empty_bindings = []
        for storage_key in empty_keys:
            _, targets = raw_groups.pop(storage_key)
            for target in targets:
                kind, target_name = named_targets[id(target)]
                empty_bindings.append(
                    (
                        kind,
                        target_name,
                        target.dtype,
                        tuple(target.shape),
                        tuple(target.stride()),
                        target.storage_offset(),
                    )
                )

        fds = []
        slab_manifests = []
        try:
            for slab_index, slab in enumerate(PinnedModuleStager._plan_slabs(nonempty)):
                size = slab["used"]
                fd = _create_shared_fd(size, f"ltx_{name}_{slab_index}")
                fds.append(fd)
                mm = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
                bindings = []
                try:
                    dst_view = torch.frombuffer(mm, dtype=torch.uint8, count=size)
                    try:
                        for storage_key, byte_offset, nbytes in slab["items"]:
                            storage, targets = raw_groups.pop(storage_key)
                            src_bytes = torch.empty(0, dtype=torch.uint8, device=targets[0].device).set_(
                                storage, 0, (nbytes,)
                            )
                            dst_view[byte_offset : byte_offset + nbytes].copy_(src_bytes)
                            for target in targets:
                                element_size = target.element_size()
                                if byte_offset % element_size != 0:
                                    raise ValueError(
                                        f"Shared slab offset {byte_offset} is not aligned for {target.dtype}."
                                    )
                                elem_offset = (byte_offset // element_size) + target.storage_offset()
                                kind, target_name = named_targets[id(target)]
                                bindings.append(
                                    (
                                        kind,
                                        target_name,
                                        target.dtype,
                                        tuple(target.shape),
                                        tuple(target.stride()),
                                        elem_offset,
                                    )
                                )
                            del storage, src_bytes, targets
                    finally:
                        del dst_view
                finally:
                    mm.close()
                slab_manifests.append({"size": size, "bindings": bindings})
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise

        manifest = {
            "total_bytes": total_bytes,
            "raw_storage_count": raw_storage_count,
            "empty_bindings": empty_bindings,
            "slabs": slab_manifests,
        }
        return cls(fds=fds, manifest=manifest, total_bytes=total_bytes, raw_storage_count=raw_storage_count)

    def dup_fds(self):
        """Wrap backing file descriptors for transfer over multiprocessing pipes."""
        return [multiprocessing.reduction.DupFd(fd) for fd in self._fds]

    def close(self):
        """Release the parent process's handles once workers have mapped their own."""
        for fd in self._fds:
            os.close(fd)
        self._fds.clear()


@dataclasses.dataclass(frozen=True)
class _TensorBinding:
    target: torch.Tensor
    dtype: torch.dtype
    shape: tuple
    stride: tuple
    storage_offset: int


def _materialize_binding_targets(module, manifest):
    """Replace a shell module's parameters and buffers with empty CPU tensors of the manifest dtype"""
    dtypes = {}
    for kind, target_name, dtype, *_ in manifest["empty_bindings"]:
        dtypes[(kind, target_name)] = dtype
    for slab in manifest["slabs"]:
        for kind, target_name, dtype, *_ in slab["bindings"]:
            dtypes[(kind, target_name)] = dtype

    def dtype_for(kind, full_name):
        dtype = dtypes.get((kind, full_name))
        if dtype is None:
            raise ValueError(
                f"The shared slab manifest has no {kind} named {full_name!r}, so its dtype is unknown."
            )
        return dtype

    for prefix, submodule in module.named_modules():
        for attribute, target in list(submodule._parameters.items()):
            if target is None:
                continue
            full_name = f"{prefix}.{attribute}" if prefix else attribute
            submodule._parameters[attribute] = torch.nn.Parameter(
                torch.empty(0, dtype=dtype_for("param", full_name), device="cpu"),
                requires_grad=target.requires_grad,
            )
        for attribute, target in list(submodule._buffers.items()):
            if target is None:
                continue
            full_name = f"{prefix}.{attribute}" if prefix else attribute
            submodule._buffers[attribute] = torch.empty(
                0, dtype=dtype_for("buffer", full_name), device="cpu"
            )


@dataclasses.dataclass
class _StorageGroup:
    master: torch.Tensor
    bindings: list


class PinnedModuleStager:
    """Keep frozen inference weights in pinned host RAM and stage them on GPU only during use"""
    def __init__(self, module, device, name, *, _shared=None):
        if not isinstance(module, nn.Module):
            raise TypeError(f"PinnedModuleStager expects an nn.Module, got {type(module).__name__}.")
        self.device = torch.device(device)
        self.name = name
        self.loaded = False
        self._device_storages = []
        self._shared_mmaps = []
        self._shared_fds = []
        self._bounce_buffers = []
        self._bounce_events = []
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._ready_event = torch.cuda.Event() if self.device.type == "cuda" else None
        if _shared is None:
            self._groups, self.total_bytes, raw_storage_count = self._build_groups(
                module, pin=self.device.type == "cuda"
            )
            residency_desc = "pinned host RAM"
        else:
            self._groups, self.total_bytes, raw_storage_count, self._shared_mmaps, self._shared_fds = _shared
            residency_desc = "shared host RAM"
            if self.device.type == "cuda":
                self._bounce_buffers = [
                    torch.empty(BOUNCE_BUFFER_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
                    for _ in range(2)
                ]
                self._bounce_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._restore_masters()
        logger.info(
            f"Staged {self.name} on {residency_desc}: {self.total_bytes / BYTES_PER_GB:.2f} GB "
            f"across {len(self._groups)} slab(s) (packed from {raw_storage_count} storage block(s))"
        )

    @classmethod
    def from_shared_slabs(cls, module, manifest, dup_fds, device, name):
        """Bind a meta/empty CPU module directly onto shared OS memory slabs."""
        _materialize_binding_targets(module, manifest)
        param_map = dict(module.named_parameters(recurse=True, remove_duplicate=False))
        buffer_map = dict(module.named_buffers(recurse=True, remove_duplicate=False))

        def lookup_target(kind, target_name):
            table = param_map if kind == "param" else buffer_map
            if target_name not in table:
                raise KeyError(f"Shared {name} manifest target {kind}:{target_name!r} missing on module.")
            return table[target_name]

        groups = []
        shared_mmaps = []
        shared_fds = []
        try:
            empty_bindings_raw = manifest["empty_bindings"]
            if empty_bindings_raw:
                master = torch.empty(0, dtype=torch.uint8, device="cpu")
                empty_bindings = [
                    _TensorBinding(
                        target=lookup_target(kind, target_name),
                        dtype=dtype,
                        shape=shape,
                        stride=stride,
                        storage_offset=storage_offset,
                    )
                    for kind, target_name, dtype, shape, stride, storage_offset in empty_bindings_raw
                ]
                groups.append(_StorageGroup(master=master, bindings=empty_bindings))

            for slab_spec, dup in zip(manifest["slabs"], dup_fds):
                fd = dup.detach()
                shared_fds.append(fd)
                size = slab_spec["size"]
                mm = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
                shared_mmaps.append(mm)
                master = torch.frombuffer(mm, dtype=torch.uint8, count=size)
                bindings = [
                    _TensorBinding(
                        target=lookup_target(kind, target_name),
                        dtype=dtype,
                        shape=shape,
                        stride=stride,
                        storage_offset=elem_offset,
                    )
                    for kind, target_name, dtype, shape, stride, elem_offset in slab_spec["bindings"]
                ]
                groups.append(_StorageGroup(master=master, bindings=bindings))
        except BaseException:
            groups.clear()
            for mm in shared_mmaps:
                mm.close()
            for fd in shared_fds:
                os.close(fd)
            raise

        shared_bundle = (
            groups,
            manifest["total_bytes"],
            manifest["raw_storage_count"],
            shared_mmaps,
            shared_fds,
        )
        return cls(module, device, name, _shared=shared_bundle)

    @staticmethod
    def _plan_slabs(items):
        """Pack physical storages into 256-byte-aligned CPU slabs up to PINNED_SLAB_BYTES."""
        slabs = []
        for storage_key, nbytes in sorted(items, key=lambda item: item[1], reverse=True):
            aligned = (nbytes + PINNED_ALIGNMENT_BYTES - 1) // PINNED_ALIGNMENT_BYTES * PINNED_ALIGNMENT_BYTES
            best_slab = None
            best_waste = None
            for slab in slabs:
                if slab["used"] + aligned <= slab["capacity"]:
                    waste = slab["capacity"] - slab["used"] - aligned
                    if best_waste is None or waste < best_waste:
                        best_slab = slab
                        best_waste = waste
            if best_slab is None:
                best_slab = {
                    "used": 0,
                    "capacity": max(PINNED_SLAB_BYTES, aligned),
                    "items": [],
                }
                slabs.append(best_slab)
            best_slab["items"].append((storage_key, best_slab["used"], nbytes))
            best_slab["used"] += aligned
        return slabs

    @classmethod
    def _build_groups(cls, module, *, pin):
        raw_groups = _collect_module_storages(module)
        raw_storage_count = len(raw_groups)
        groups = []
        total_bytes = 0
        nonempty = []
        empty_keys = []
        for storage_key, (storage, _) in raw_groups.items():
            nbytes = storage.nbytes()
            if nbytes == 0:
                empty_keys.append(storage_key)
            else:
                nonempty.append((storage_key, nbytes))
                total_bytes += nbytes
        for storage_key in empty_keys:
            _, targets = raw_groups.pop(storage_key)
            master = torch.empty(0, dtype=torch.uint8, device="cpu")
            bindings = [
                _TensorBinding(
                    target=target,
                    dtype=target.dtype,
                    shape=tuple(target.shape),
                    stride=tuple(target.stride()),
                    storage_offset=target.storage_offset(),
                )
                for target in targets
            ]
            for binding in bindings:
                binding.target.data = torch.empty(0, dtype=binding.dtype, device="cpu").set_(
                    master.untyped_storage(), binding.storage_offset, binding.shape, binding.stride
                )
            groups.append(_StorageGroup(master=master, bindings=bindings))
        # Allocate and populate one slab at a time, rebinding each parameter immediately
        # so unpinned source storage can be freed before the next slab is created.
        for slab in cls._plan_slabs(nonempty):
            master = torch.empty(slab["used"], dtype=torch.uint8, device="cpu", pin_memory=pin)
            bindings = []
            for storage_key, byte_offset, nbytes in slab["items"]:
                storage, targets = raw_groups.pop(storage_key)
                src_bytes = torch.empty(0, dtype=torch.uint8, device=targets[0].device).set_(
                    storage, 0, (nbytes,)
                )
                master[byte_offset : byte_offset + nbytes].copy_(src_bytes)
                for target in targets:
                    element_size = target.element_size()
                    if byte_offset % element_size != 0:
                        raise ValueError(
                            f"Pinned slab offset {byte_offset} is not aligned for {target.dtype}."
                        )
                    elem_offset = (byte_offset // element_size) + target.storage_offset()
                    binding = _TensorBinding(
                        target=target,
                        dtype=target.dtype,
                        shape=tuple(target.shape),
                        stride=tuple(target.stride()),
                        storage_offset=elem_offset,
                    )
                    binding.target.data = torch.empty(0, dtype=binding.dtype, device="cpu").set_(
                        master.untyped_storage(), elem_offset, binding.shape, binding.stride
                    )
                    bindings.append(binding)
                del storage, src_bytes, targets
            groups.append(_StorageGroup(master=master, bindings=bindings))
        return groups, total_bytes, raw_storage_count

    def _bind(self, storages, target_device):
        for storage, group in zip(storages, self._groups):
            raw_storage = storage.untyped_storage()
            for binding in group.bindings:
                binding.target.data = torch.empty(0, dtype=binding.dtype, device=target_device).set_(
                    raw_storage, binding.storage_offset, binding.shape, binding.stride
                )

    def _restore_masters(self):
        self._bind([group.master for group in self._groups], "cpu")

    def _copy_group_to_device(self, device_storage, group):
        total = device_storage.numel()
        if total == 0:
            return
        if group.master.is_pinned():
            with torch.cuda.stream(self.copy_stream):
                device_storage.copy_(group.master, non_blocking=True)
            return
        # Stream unpinned shared-memory slabs through two pinned bounce buffers so CPU
        # copies into the next chunk overlap with asynchronous DMA into GPU VRAM.
        offset = 0
        slot = 0
        while offset < total:
            chunk = min(BOUNCE_BUFFER_BYTES, total - offset)
            self._bounce_events[slot].synchronize()
            bounce = self._bounce_buffers[slot][:chunk]
            bounce.copy_(group.master[offset : offset + chunk])
            with torch.cuda.stream(self.copy_stream):
                device_storage[offset : offset + chunk].copy_(bounce, non_blocking=True)
                self._bounce_events[slot].record(self.copy_stream)
            offset += chunk
            slot ^= 1

    def _load_once(self):
        device_storages = []
        try:
            device_storages = [
                torch.empty(group.master.numel(), dtype=torch.uint8, device=self.device)
                for group in self._groups
            ]
            compute_stream = torch.cuda.current_stream(self.device)
            self.copy_stream.wait_stream(compute_stream)
            for device_storage, group in zip(device_storages, self._groups):
                self._copy_group_to_device(device_storage, group)
            with torch.cuda.stream(self.copy_stream):
                self._ready_event.record(self.copy_stream)
            self._bind(device_storages, self.device)
            compute_stream.wait_event(self._ready_event)
        except BaseException:
            self._cleanup_failed_load(device_storages)
            raise
        self._device_storages = device_storages
        self.loaded = True

    def _cleanup_failed_load(self, device_storages):
        torch.cuda.synchronize(self.device)
        self._restore_masters()
        device_storages.clear()
        self._device_storages.clear()
        self.loaded = False
        release_device_memory(self.device)

    def load(self):
        if self.loaded:
            return
        if self.device.type != "cuda":
            self.loaded = True
            return
        require_device_capacity(self.device, self.total_bytes, f"staging {self.name}")
        with trace_span("transfer", f"{self.name}_h2d_stage", device=self.device, sync=True, reset_peak=True) as meta:
            meta["component"] = self.name
            meta["direction"] = "cpu_to_gpu"
            meta["bytes"] = self.total_bytes
            meta["gb"] = round(self.total_bytes / BYTES_PER_GB, 4)
            meta["slabs"] = len(self._groups)
            meta["oom_retry"] = False
            try:
                self._load_once()
            except torch.OutOfMemoryError:
                meta["oom_retry"] = True
                logger.warning(
                    f"CUDA OOM while staging {self.name} ({self.total_bytes / BYTES_PER_GB:.2f} GB) on "
                    f"{self.device}; clearing allocator cache and retrying once"
                )
                self._load_once()
        logger.debug(f"Staged {self.name} onto {self.device} ({self.total_bytes / BYTES_PER_GB:.2f} GB)")

    def offload(self):
        if not self.loaded:
            return
        if self.device.type != "cuda":
            self.loaded = False
            return
        with trace_span("transfer", f"{self.name}_offload", device=self.device, sync=False) as meta:
            meta["component"] = self.name
            meta["direction"] = "gpu_to_cpu_rebind"
            meta["bytes"] = self.total_bytes
            meta["gb"] = round(self.total_bytes / BYTES_PER_GB, 4)
            meta["zero_d2h_copy"] = True
            try:
                torch.cuda.current_stream(self.device).synchronize()
                self._restore_masters()
            finally:
                self._device_storages.clear()
                self.loaded = False
            free, total = torch.cuda.mem_get_info(self.device)
            empty_cache_triggered = free < MIN_FREE_FRACTION * total
            meta["empty_cache_triggered"] = empty_cache_triggered
            if empty_cache_triggered:
                torch.cuda.empty_cache()
        logger.debug(f"Offloaded {self.name} from {self.device} with zero D2H copy")

    def close(self):
        """Release any shared-memory mappings, file descriptors, and pinned bounce buffers."""
        if self.loaded:
            self.offload()
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for group in self._groups:
            for binding in group.bindings:
                binding.target.data = torch.empty(0, dtype=binding.dtype, device="cpu")
        self._groups.clear()
        self._bounce_buffers.clear()
        self._bounce_events.clear()
        for mm in self._shared_mmaps:
            mm.close()
        self._shared_mmaps.clear()
        for fd in self._shared_fds:
            os.close(fd)
        self._shared_fds.clear()

    @contextlib.contextmanager
    def on_device(self):
        self.load()
        try:
            yield
        finally:
            self.offload()

import dataclasses
from pathlib import Path
import queue
import wave
import imageio.v2 as imageio
import torch

from src.logging_utils import get_logger

logger = get_logger(__name__)

PINNED_POOL_LIMIT = 2


@dataclasses.dataclass
class WriteJob:
    """Decoded CPU arrays queued for muxing and atomic disk write off the GPU compute path."""
    request_id: int
    output_name: str
    video_frames: object
    audio_samples: object
    started: float
    video_buffer: object = None
    audio_buffer: object = None
    timings: object = None


class PinnedOutputPool:
    """Reusable pool of pinned host buffers for decoded video frames and audio waveforms."""

    def __init__(self, limit=PINNED_POOL_LIMIT):
        self._limit = limit
        self._video_pool = queue.SimpleQueue()
        self._audio_pool = queue.SimpleQueue()

    @staticmethod
    def _acquire(pool, numel, dtype):
        while True:
            try:
                buf = pool.get_nowait()
            except queue.Empty:
                return torch.empty(numel, dtype=dtype, pin_memory=True)
            if buf.dtype == dtype and buf.numel() >= numel:
                return buf

    def _release(self, pool, buf):
        if buf is not None and pool.qsize() < self._limit:
            pool.put(buf)

    def acquire_video(self, numel):
        return self._acquire(self._video_pool, numel, torch.uint8)

    def acquire_audio(self, numel):
        return self._acquire(self._audio_pool, numel, torch.int16)

    def release_video(self, buf):
        self._release(self._video_pool, buf)

    def release_audio(self, buf):
        self._release(self._audio_pool, buf)

    def clear(self):
        for pool in (self._video_pool, self._audio_pool):
            while True:
                try:
                    pool.get_nowait()
                except queue.Empty:
                    break


def _quantize_video_uint8(video):
    return (
        video[0]
        .detach()
        .clamp_(-1.0, 1.0)
        .add_(1.0)
        .mul_(127.5)
        .to(torch.uint8)
        .permute(1, 2, 3, 0)
        .contiguous()
    )


def _quantize_audio_int16(audio):
    return (
        audio[0]
        .detach()
        .float()
        .clamp_(-1.0, 1.0)
        .mul_(32767.0)
        .to(torch.int16)
        .contiguous()
    )


def _copy_to_host(stream, entries, *, ready_event=None):
    """Quantize GPU tensors and copy them into pinned host buffers on `stream`."""
    if ready_event is not None:
        stream.wait_event(ready_event)
    acquired = []
    hosts = []
    try:
        with torch.cuda.stream(stream):
            for index, (tensor, quantize_fn, acquire_fn, release_fn) in enumerate(entries):
                quantized = quantize_fn(tensor)
                entries[index] = None
                del tensor
                buf = acquire_fn(quantized.numel())
                acquired.append((release_fn, buf))
                host = buf[: quantized.numel()].view(quantized.shape)
                host.copy_(quantized, non_blocking=True)
                hosts.append(host)
                del quantized
            copy_done = torch.cuda.Event()
            copy_done.record(stream)
        copy_done.synchronize()
        return [host.numpy() for host in hosts], [buf for _, buf in acquired]
    except BaseException:
        for release_fn, buf in acquired:
            release_fn(buf)
        raise


def copy_video_to_host(video, stream, pinned_pool):
    """Quantize a decoded GPU video tensor in place and copy it to a pinned host buffer."""
    entries = [(video, _quantize_video_uint8, pinned_pool.acquire_video, pinned_pool.release_video)]
    del video
    arrays, buffers = _copy_to_host(stream, entries)
    return arrays[0], buffers[0]


def copy_audio_to_host(audio, stream, pinned_pool):
    """Quantize a decoded GPU audio tensor in place and copy it to a pinned host buffer."""
    entries = [(audio, _quantize_audio_int16, pinned_pool.acquire_audio, pinned_pool.release_audio)]
    del audio
    arrays, buffers = _copy_to_host(stream, entries)
    return arrays[0], buffers[0]


def copy_decoded_to_host(video, audio, stream, pinned_pool, *, ready_event=None):
    """Quantize decoded GPU video/audio tensors in place and copy them to pinned host buffers."""
    entries = [
        (video, _quantize_video_uint8, pinned_pool.acquire_video, pinned_pool.release_video),
        (audio, _quantize_audio_int16, pinned_pool.acquire_audio, pinned_pool.release_audio),
    ]
    del video, audio
    arrays, buffers = _copy_to_host(stream, entries, ready_event=ready_event)
    return arrays[0], arrays[1], buffers[0], buffers[1]


def write_video_file(results_dir, request_id, output_name, video_frames, audio_samples, frame_rate, audio_sample_rate):
    """Mux encoded video and AAC audio atomically into one MP4 file."""
    results_path = Path(results_dir)
    video_path = results_path / output_name
    temporary_video_path = video_path.with_name(f".{video_path.stem}.partial{video_path.suffix}")
    temporary_audio_path = video_path.with_name(f".{video_path.stem}.partial.wav")
    results_path.mkdir(parents=True, exist_ok=True)
    if video_path.exists():
        raise FileExistsError(f"Request {request_id} output already exists in {results_path}.")
    frames = int(video_frames.shape[0])
    duration_seconds = frames / frame_rate
    # Audio latent framing can slightly overshoot video duration; trim only trailing excess so
    # video and audio end together without freezing the last frame or truncating video.
    target_samples = round(duration_seconds * audio_sample_rate)
    if audio_samples.shape[1] > target_samples:
        audio_samples = audio_samples[:, :target_samples]
    try:
        with wave.open(str(temporary_audio_path), "wb") as wav_file:
            wav_file.setnchannels(audio_samples.shape[0])
            wav_file.setsampwidth(2)
            wav_file.setframerate(audio_sample_rate)
            wav_file.writeframes(audio_samples.T.tobytes())
        with imageio.get_writer(
            str(temporary_video_path),
            fps=frame_rate,
            audio_path=str(temporary_audio_path),
            audio_codec="aac",
            output_params=["-b:a", "192k", "-movflags", "+faststart"],
        ) as writer:
            for frame in video_frames:
                writer.append_data(frame)
        if not temporary_video_path.is_file() or temporary_video_path.stat().st_size == 0:
            raise RuntimeError(f"Request {request_id} produced an empty output video file.")
        temporary_video_path.replace(video_path)
    except BaseException:
        temporary_video_path.unlink(missing_ok=True)
        raise
    finally:
        temporary_audio_path.unlink(missing_ok=True)
    logger.debug(
        f"Request {request_id} wrote muxed {video_path.name} with {frames} frames ({duration_seconds:.2f}s)"
    )
    return {
        "video": str(video_path),
        "frames": frames,
        "duration_seconds": duration_seconds,
    }

import contextlib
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
    request: int
    output_name: str
    video_frames: object
    audio_samples: object
    started: float
    video_buffer: object = None
    audio_buffer: object = None
    copy_seconds: object = None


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


def copy_decoded_to_host(video, audio, stream, pinned_pool, *, ready_event=None):
    """Quantize decoded GPU video/audio tensors in place and copy them to host numpy arrays."""
    video_buf = None
    audio_buf = None
    try:
        if stream is not None and ready_event is not None:
            stream.wait_event(ready_event)
        scope = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with scope:
            video_uint8 = (
                video[0]
                .detach()
                .clamp_(-1.0, 1.0)
                .add_(1.0)
                .mul_(127.5)
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .contiguous()
            )
            del video
            audio_int16 = (
                audio[0]
                .detach()
                .float()
                .clamp_(-1.0, 1.0)
                .mul_(32767.0)
                .to(torch.int16)
                .contiguous()
            )
            del audio
            if stream is not None:
                video_buf = pinned_pool.acquire_video(video_uint8.numel())
                audio_buf = pinned_pool.acquire_audio(audio_int16.numel())
                video_host = video_buf[: video_uint8.numel()].view(video_uint8.shape)
                audio_host = audio_buf[: audio_int16.numel()].view(audio_int16.shape)
                video_host.copy_(video_uint8, non_blocking=True)
                audio_host.copy_(audio_int16, non_blocking=True)
                copy_done = torch.cuda.Event()
                copy_done.record(stream)
                del video_uint8, audio_int16
                copy_done.synchronize()
                return video_host.numpy(), audio_host.numpy(), video_buf, audio_buf
            video_frames = video_uint8.cpu().numpy()
            audio_samples = audio_int16.cpu().numpy()
            del video_uint8, audio_int16
            return video_frames, audio_samples, None, None
    except BaseException:
        pinned_pool.release_video(video_buf)
        pinned_pool.release_audio(audio_buf)
        raise


def write_media_files(results_dir, request_id, output_name, video_frames, audio_samples, frame_rate, audio_sample_rate):
    """Write MP4 and WAV files atomically through temporary partial paths."""
    results_path = Path(results_dir)
    video_path = results_path / output_name
    audio_path = video_path.with_suffix(".wav")
    temporary_video_path = video_path.with_name(f".{video_path.stem}.partial{video_path.suffix}")
    temporary_audio_path = audio_path.with_name(f".{audio_path.stem}.partial{audio_path.suffix}")
    results_path.mkdir(parents=True, exist_ok=True)
    if video_path.exists() or audio_path.exists():
        raise FileExistsError(f"Request {request_id} output already exists in {results_path}.")
    frames = int(video_frames.shape[0])
    duration_seconds = frames / frame_rate
    video_published = False
    audio_published = False
    try:
        with imageio.get_writer(str(temporary_video_path), fps=frame_rate) as writer:
            for frame in video_frames:
                writer.append_data(frame)
        with wave.open(str(temporary_audio_path), "wb") as wav_file:
            wav_file.setnchannels(audio_samples.shape[0])
            wav_file.setsampwidth(2)
            wav_file.setframerate(audio_sample_rate)
            wav_file.writeframes(audio_samples.T.tobytes())
        temporary_video_path.replace(video_path)
        video_published = True
        temporary_audio_path.replace(audio_path)
        audio_published = True
    except Exception:
        temporary_video_path.unlink(missing_ok=True)
        temporary_audio_path.unlink(missing_ok=True)
        if video_published:
            video_path.unlink(missing_ok=True)
        if audio_published:
            audio_path.unlink(missing_ok=True)
        raise
    logger.debug(
        f"Request {request_id} wrote {video_path.name} with {frames} frames "
        f"({duration_seconds:.2f}s) and {audio_path.name}"
    )
    return {
        "video": str(video_path),
        "audio": str(audio_path),
        "frames": frames,
        "duration_seconds": duration_seconds,
    }

import os
import threading
import time
import torch

from src.logging_utils import get_logger
from src.model.attention_backend import verify_attention_backends

logger = get_logger(__name__)

IDLE_SLEEP_SECONDS = 0.05
STALL_CHECK_SECONDS = 5.0
STALL_EXIT_CODE = 4


class WakeSignal:
    """Self-pipe wake handle for interrupting `multiprocessing.connection.wait`."""

    def __init__(self):
        self.read_fd, self._write_fd = os.pipe()
        os.set_blocking(self.read_fd, False)
        os.set_blocking(self._write_fd, False)
        self._lock = threading.Lock()
        self._signaled = False
        self._closed = False

    def set(self):
        with self._lock:
            if self._closed or self._signaled:
                return
            self._signaled = True
            os.write(self._write_fd, b"\x00")

    def clear(self):
        with self._lock:
            if self._closed or not self._signaled:
                return
            os.read(self.read_fd, 4096)
            self._signaled = False

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            os.close(self.read_fd)
            os.close(self._write_fd)


def configure_worker_threads(default_divisor):
    """Bound per-worker CPU threads while respecting explicit OMP_NUM_THREADS."""
    default_threads = max(1, (os.cpu_count() or 4) // max(1, default_divisor))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", default_threads)))


def receive_control(connection, role, timeout):
    """Wait up to timeout seconds for the next control-pipe message from the engine."""
    deadline = time.monotonic() + timeout
    while True:
        if connection.poll(IDLE_SLEEP_SECONDS):
            return connection.recv()
        if time.monotonic() > deadline:
            raise RuntimeError(f"The engine did not answer {role} within {timeout:.0f}s.")


def verify_and_log_attention(device):
    """Verify compiled attention kernels on this device and log the active backend selection."""
    verification = verify_attention_backends(device)
    if verification["verified"]:
        logger.info(
            f"Attention: {verification['kernel']} {verification['version']} for video "
            f"self-attention on {verification['device']}, cuDNN for video-to-text "
            "attention, SDPA on every other path"
        )
    else:
        logger.info(f"Attention: {verification['reason']}, SDPA on every path")


def worker_runtime_env():
    """Capture active worker backend flags and allocator/thread environment settings."""
    return {
        "backend_flags": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "environment_variables": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "CUDA_LAUNCH_BLOCKING": os.environ.get("CUDA_LAUNCH_BLOCKING"),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
        },
        "torch_num_threads": torch.get_num_threads(),
    }

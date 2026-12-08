import gc
import torch

BYTES_PER_GB = 1024 ** 3

def device_memory(device=None):
    if not torch.cuda.is_available():
        return {}
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if torch.device(device).type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device": str(device),
        "total_gb": round(total / BYTES_PER_GB, 3),
        "free_gb": round(free / BYTES_PER_GB, 3),
        "allocated_gb": round(torch.cuda.memory_allocated(device) / BYTES_PER_GB, 4),
        "reserved_gb": round(torch.cuda.memory_reserved(device) / BYTES_PER_GB, 4),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / BYTES_PER_GB, 4),
    }


def footprint_bytes(module, dtype=None):
    if module is None:
        return 0
    seen = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        # Only a floating-point tensor changes size with the dtype it is about to be moved to;
        # an integer buffer keeps its own size either way.
        size = dtype.itemsize if dtype is not None and tensor.is_floating_point() else tensor.element_size()
        key = (tensor.data_ptr(), tensor.numel(), size)
        if key in seen:
            continue
        seen.add(key)
        total += key[1] * key[2]
    return total


def require_device_capacity(device, required_bytes, what, hint=""):
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    available = free + (reserved - allocated)
    if available >= required_bytes:
        return
    detail = (
        f"{what} needs {required_bytes / BYTES_PER_GB:.2f} GB on {device}, but only "
        f"{available / BYTES_PER_GB:.2f} GB is available: {free / BYTES_PER_GB:.2f} GB of the "
        f"device's {total / BYTES_PER_GB:.2f} GB is free, this process holds "
        f"{allocated / BYTES_PER_GB:.2f} GB live and caches {reserved / BYTES_PER_GB:.2f} GB, "
        f"and the remaining {(total - free - reserved) / BYTES_PER_GB:.2f} GB belongs to "
        f"another process on this device."
    )
    raise RuntimeError(f"{detail} {hint}".strip())


def place_on_device(module, device, dtype, what):
    require_device_capacity(device, footprint_bytes(module, dtype), what)
    return module.to(device=device, dtype=dtype)


def release_device_memory(device=None):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return device_memory(device)

"""Multi-GPU environment discovery, memory monitoring, and nvidia-smi telemetry."""

import csv
import dataclasses
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
import torch

from benchmark.reporting import nearest_rank_percentile
from src.device_memory import BYTES_PER_GB

SAMPLER_INTERVAL_MS = 500
SAMPLER_STOP_TIMEOUT_S = 10
CLOCK_WARNING_FRACTION = 0.9
MIN_CLOCK_SAMPLES = 5
POWER_LIMIT_FRACTION = 0.98
MIB_PER_GB = 1024.0


@dataclasses.dataclass(frozen=True)
class SamplerMetric:
    field: str
    sample_key: str
    scale: float
    digits: int
    unit: str


UTIL_METRIC = SamplerMetric("utilization.gpu", "util_pct", 1.0, 2, "%")
MEM_UTIL_METRIC = SamplerMetric("utilization.memory", "mem_util_pct", 1.0, 2, "%")
MEM_USED_METRIC = SamplerMetric("memory.used", "mem_used_gb", 1.0 / MIB_PER_GB, 3, "GB")
TEMP_METRIC = SamplerMetric("temperature.gpu", "temp_c", 1.0, 2, "C")
POWER_METRIC = SamplerMetric("power.draw", "power_w", 1.0, 2, "W")
SM_CLOCK_METRIC = SamplerMetric("clocks.sm", "clock_sm_mhz", 1.0, 2, "MHz")

SAMPLER_METRICS = (
    UTIL_METRIC,
    MEM_UTIL_METRIC,
    MEM_USED_METRIC,
    TEMP_METRIC,
    POWER_METRIC,
    SM_CLOCK_METRIC,
)


@dataclasses.dataclass(frozen=True)
class ThrottleFlag:
    field: str
    sample_key: str


THROTTLE_FLAGS = (
    ThrottleFlag("clocks_throttle_reasons.sw_power_cap", "power_cap"),
    ThrottleFlag("clocks_throttle_reasons.sw_thermal_slowdown", "thermal_slowdown_sw"),
    ThrottleFlag("clocks_throttle_reasons.hw_thermal_slowdown", "thermal_slowdown_hw"),
)


def have_nvidia_smi():
    return shutil.which("nvidia-smi") is not None


def _nvidia_smi_device_map(device_indices):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        parts = [part.strip() for part in visible.split(",") if part.strip()]
        if parts and all(part.isdigit() for part in parts):
            physical_list = [int(part) for part in parts]
            if all(0 <= idx < len(physical_list) for idx in device_indices):
                logical_to_physical = {idx: physical_list[idx] for idx in device_indices}
                physical_to_logical = {phys: log for log, phys in logical_to_physical.items()}
                return logical_to_physical, physical_to_logical
    identity = {idx: idx for idx in device_indices}
    return identity, dict(identity)


def _query_nvidia_smi(fields, device_indices=None, timeout=30):
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    if device_indices is not None:
        command.extend(["-i", ",".join(str(idx) for idx in device_indices)])
    out = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi query failed: {out.stderr.strip()}")
    return [line.strip() for line in out.stdout.strip().splitlines() if line.strip()]


def _parse_optional_float(value):
    cleaned = value.strip()
    if cleaned in ("", "N/A", "[N/A]", "[Not Supported]", "[Unknown Error]", "[Insufficient Permissions]"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_optional_flag(value):
    cleaned = value.strip().lower()
    if cleaned == "active":
        return True
    if cleaned == "not active":
        return False
    return None


def _in_windows(timestamp_s, windows):
    return any(start_s <= timestamp_s <= end_s for start_s, end_s in windows)


def _container_cpu_limit():
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2.is_file():
        parts = cgroup_v2.read_text(encoding="utf-8").strip().split()
        if len(parts) == 2 and parts[0] != "max":
            quota = _parse_optional_float(parts[0])
            period = _parse_optional_float(parts[1])
            if quota is not None and period is not None and quota > 0 and period > 0:
                return round(quota / period, 2)
        return None
    quota_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_file.is_file() and period_file.is_file():
        quota = _parse_optional_float(quota_file.read_text(encoding="utf-8"))
        period = _parse_optional_float(period_file.read_text(encoding="utf-8"))
        if quota is not None and period is not None and quota > 0 and period > 0:
            return round(quota / period, 2)
    return None


def collect_environment_info(device_indices):
    devices = []
    for idx in device_indices:
        props = torch.cuda.get_device_properties(idx)
        devices.append({
            "index": idx,
            "name": props.name,
            "total_memory_gb": round(props.total_memory / BYTES_PER_GB, 3),
            "multi_processor_count": props.multi_processor_count,
            "cuda_capability": f"{props.major}.{props.minor}",
            "max_sm_clock_mhz": None,
            "power_limit_watts": None,
            "pcie_link": None,
        })

    info = {
        "devices": devices,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "allocator_backend": torch.cuda.get_allocator_backend(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "container_cpu_limit": _container_cpu_limit(),
        "backend_flags": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "environment_variables": {
            name: os.environ.get(name)
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_LAUNCH_BLOCKING",
                "NVIDIA_TF32_OVERRIDE",
                "PYTORCH_CUDA_ALLOC_CONF",
                "OMP_NUM_THREADS",
                "TOKENIZERS_PARALLELISM",
            )
        },
        "driver_version": None,
        "nvidia_smi_error": None,
        "flashinfer_version": None,
        "sageattention_version": None,
    }

    try:
        import flashinfer

        info["flashinfer_version"] = getattr(flashinfer, "__version__", "installed")
    except ImportError:
        info["flashinfer_version"] = None

    try:
        import sageattention

        info["sageattention_version"] = getattr(sageattention, "__version__", "installed")
    except ImportError:
        info["sageattention_version"] = None

    if not have_nvidia_smi():
        return info

    logical_to_physical, physical_to_logical = _nvidia_smi_device_map(device_indices)
    physical_indices = [logical_to_physical[idx] for idx in device_indices]
    try:
        rows = _query_nvidia_smi(
            "index,driver_version,clocks.max.sm,power.limit,pcie.link.gen.max,pcie.link.width.max",
            device_indices=physical_indices,
        )
        by_index = {dev["index"]: dev for dev in devices}
        unavailable_tokens = ("", "N/A", "[N/A]", "[Not Supported]", "[Unknown Error]")
        for row in rows:
            parts = [part.strip() for part in row.split(",")]
            if len(parts) != 6:
                continue
            logical_idx = physical_to_logical.get(int(parts[0]))
            if logical_idx is None:
                continue
            if info["driver_version"] is None and parts[1] not in unavailable_tokens:
                info["driver_version"] = parts[1]
            target = by_index.get(logical_idx)
            if target is not None:
                target["max_sm_clock_mhz"] = _parse_optional_float(parts[2])
                target["power_limit_watts"] = _parse_optional_float(parts[3])
                if parts[4] not in unavailable_tokens and parts[5] not in unavailable_tokens:
                    target["pcie_link"] = f"gen{parts[4]} x{parts[5]}"
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        info["nvidia_smi_error"] = str(exc)
        print(f"nvidia-smi device query failed: {exc}")
    return info


def apply_worker_runtime_env(env_info, worker_runtime_env):
    if not worker_runtime_env:
        return
    env_info["worker_runtime_env"] = dict(worker_runtime_env)
    first_worker = next(iter(worker_runtime_env.values()))
    if first_worker.get("backend_flags"):
        env_info["backend_flags"] = dict(first_worker["backend_flags"])
    if first_worker.get("environment_variables"):
        env_info["environment_variables"] = dict(first_worker["environment_variables"])


def gpu_memory_snapshot(device_indices):
    if have_nvidia_smi():
        logical_to_physical, physical_to_logical = _nvidia_smi_device_map(device_indices)
        physical_indices = [logical_to_physical[idx] for idx in device_indices]
        rows = _query_nvidia_smi(
            "index,memory.total,memory.used,memory.free",
            device_indices=physical_indices,
        )
        parsed = {}
        for row in rows:
            parts = [part.strip() for part in row.split(",")]
            if len(parts) != 4:
                continue
            logical_idx = physical_to_logical.get(int(parts[0]))
            if logical_idx is None:
                continue
            total_mib = _parse_optional_float(parts[1])
            used_mib = _parse_optional_float(parts[2])
            free_mib = _parse_optional_float(parts[3])
            if total_mib is None or used_mib is None or free_mib is None:
                continue
            total_gb = round(total_mib / MIB_PER_GB, 3)
            used_gb = round(used_mib / MIB_PER_GB, 3)
            free_gb = round(free_mib / MIB_PER_GB, 3)
            parsed[logical_idx] = {
                "device": f"cuda:{logical_idx}",
                "total_gb": total_gb,
                "used_gb": used_gb,
                "free_gb": free_gb,
                "used_percent": round(100.0 * used_mib / total_mib, 2) if total_mib > 0 else 0.0,
            }
        missing = [idx for idx in device_indices if idx not in parsed]
        if missing:
            raise RuntimeError(
                f"nvidia-smi memory snapshot did not return values for device(s) {missing}."
            )
        return {f"cuda:{idx}": parsed[idx] for idx in device_indices}

    snapshot = {}
    for idx in device_indices:
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_bytes = total_bytes - free_bytes
        snapshot[f"cuda:{idx}"] = {
            "device": f"cuda:{idx}",
            "total_gb": round(total_bytes / BYTES_PER_GB, 3),
            "used_gb": round(used_bytes / BYTES_PER_GB, 3),
            "free_gb": round(free_bytes / BYTES_PER_GB, 3),
            "used_percent": round(100.0 * used_bytes / total_bytes, 2) if total_bytes > 0 else 0.0,
        }
    return snapshot


class MultiGpuSampler:

    def __init__(self, device_indices, interval_ms=SAMPLER_INTERVAL_MS):
        self.device_indices = tuple(device_indices)
        self._logical_to_physical, self._physical_to_logical = _nvidia_smi_device_map(
            self.device_indices
        )
        self.interval_ms = interval_ms
        self.query_fields = ",".join(
            ["index"]
            + [metric.field for metric in SAMPLER_METRICS]
            + [flag.field for flag in THROTTLE_FLAGS]
        )
        self.expected_field_count = 1 + len(SAMPLER_METRICS) + len(THROTTLE_FLAGS)
        self.samples = []
        self.stage = "startup"
        self.failed_line_count = 0
        self.unavailable_reason = None
        self.started_at_s = None
        self.ended_at_s = None
        self.process = None
        self.reader = None
        self.exit_code = None

    def set_stage(self, stage):
        self.stage = stage

    def start(self):
        self.started_at_s = time.monotonic()
        if not have_nvidia_smi():
            self.unavailable_reason = "nvidia-smi not found"
            print("gpu telemetry disabled: nvidia-smi not found")
            return False
        physical_indices = [str(self._logical_to_physical[idx]) for idx in self.device_indices]
        command = [
            "nvidia-smi",
            "-i",
            ",".join(physical_indices),
            f"--query-gpu={self.query_fields}",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.reader = threading.Thread(target=self._read_stream, daemon=True)
        self.reader.start()
        return True

    def _read_stream(self):
        for line in self.process.stdout:
            row = [col.strip() for col in line.strip().split(",")]
            if len(row) != self.expected_field_count:
                self.failed_line_count += 1
                continue
            try:
                raw_gpu_index = int(row[0])
            except ValueError:
                self.failed_line_count += 1
                continue
            gpu_index = self._physical_to_logical.get(raw_gpu_index)
            if gpu_index is None:
                self.failed_line_count += 1
                continue
            sample = {
                "timestamp_monotonic_s": time.monotonic(),
                "stage": self.stage,
                "gpu_index": gpu_index,
            }
            for metric, raw_value in zip(SAMPLER_METRICS, row[1 : 1 + len(SAMPLER_METRICS)]):
                sample[metric.sample_key] = _parse_optional_float(raw_value)
            flag_offset = 1 + len(SAMPLER_METRICS)
            for flag, raw_value in zip(THROTTLE_FLAGS, row[flag_offset:]):
                sample[flag.sample_key] = _parse_optional_flag(raw_value)
            self.samples.append(sample)

    def stop(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=SAMPLER_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=SAMPLER_STOP_TIMEOUT_S)
            self.exit_code = self.process.returncode
            self.reader.join(timeout=SAMPLER_STOP_TIMEOUT_S)
            if self.process.stdout is not None:
                self.process.stdout.close()
        self.ended_at_s = time.monotonic()
        if self.unavailable_reason is None and not self.samples:
            self.unavailable_reason = (
                f"nvidia-smi stream produced no usable samples "
                f"(exit code {self.exit_code}, dropped lines {self.failed_line_count})"
            )
        return self.samples


def _summarize_gpu_samples(window_samples, device_meta):
    boost_clock_mhz = device_meta.get("max_sm_clock_mhz")
    power_limit_watts = device_meta.get("power_limit_watts")
    metrics = {}
    for metric in SAMPLER_METRICS:
        ordered = sorted(
            sample[metric.sample_key] * metric.scale
            for sample in window_samples
            if sample.get(metric.sample_key) is not None
        )
        metrics[metric.sample_key] = {
            "unit": metric.unit,
            "valid_sample_count": len(ordered),
            "median": round(statistics.median(ordered), metric.digits) if ordered else None,
            "mean": round(statistics.mean(ordered), metric.digits) if ordered else None,
            "min": round(ordered[0], metric.digits) if ordered else None,
            "max": round(ordered[-1], metric.digits) if ordered else None,
            "p95": round(nearest_rank_percentile(ordered, 0.95), metric.digits) if ordered else None,
        }

    clock_values = [
        sample[SM_CLOCK_METRIC.sample_key]
        for sample in window_samples
        if sample.get(SM_CLOCK_METRIC.sample_key) is not None
    ]
    clock_median = round(statistics.median(clock_values), SM_CLOCK_METRIC.digits) if clock_values else None
    threshold_mhz = round(boost_clock_mhz * CLOCK_WARNING_FRACTION, 2) if boost_clock_mhz else None
    if threshold_mhz is None:
        clock_verdict = "unknown"
    elif len(clock_values) < MIN_CLOCK_SAMPLES:
        clock_verdict = "insufficient_samples"
    elif clock_median < threshold_mhz:
        clock_verdict = "below_threshold"
    else:
        clock_verdict = "sustained"

    power_values = [
        sample[POWER_METRIC.sample_key]
        for sample in window_samples
        if sample.get(POWER_METRIC.sample_key) is not None
    ]
    if power_limit_watts is None or not power_values:
        power_verdict = "unknown"
    elif statistics.median(power_values) >= power_limit_watts * POWER_LIMIT_FRACTION:
        power_verdict = "at_limit"
    else:
        power_verdict = "below_limit"

    throttle_reasons = {}
    for flag in THROTTLE_FLAGS:
        active = sum(1 for sample in window_samples if sample.get(flag.sample_key) is True)
        inactive = sum(1 for sample in window_samples if sample.get(flag.sample_key) is False)
        unknown = sum(1 for sample in window_samples if sample.get(flag.sample_key) is None)
        verdict = "active" if active else ("inactive" if inactive else "unknown")
        throttle_reasons[flag.sample_key] = {
            "active_sample_count": active,
            "inactive_sample_count": inactive,
            "unknown_sample_count": unknown,
            "verdict": verdict,
        }

    return {
        "sample_count": len(window_samples),
        "metrics": metrics,
        "sm_clock": {
            "warning_threshold_mhz": threshold_mhz,
            "median_mhz": clock_median,
            "verdict": clock_verdict,
        },
        "power_limit": {
            "limit_watts": power_limit_watts,
            "verdict": power_verdict,
        },
        "throttle_reasons": throttle_reasons,
    }


def summarize_window_telemetry(
    samples,
    windows,
    device_metas,
    unavailable_reason=None,
    device_windows=None,
):
    per_gpu = {}
    for meta in device_metas:
        idx = meta["index"]
        gpu_windows = device_windows.get(idx, ()) if device_windows is not None else windows
        gpu_samples = [
            sample
            for sample in samples
            if sample.get("gpu_index") == idx
            and _in_windows(sample["timestamp_monotonic_s"], gpu_windows)
        ]
        per_gpu[f"cuda:{idx}"] = _summarize_gpu_samples(gpu_samples, meta)

    return {
        "unavailable_reason": unavailable_reason,
        "sample_count": sum(gpu_stats["sample_count"] for gpu_stats in per_gpu.values()),
        "per_gpu": per_gpu,
    }


def summarize_memory_peaks(
    samples,
    windows,
    device_metas,
    boundary_snapshots=(),
    device_windows=None,
):
    peaks = {}
    for meta in device_metas:
        idx = meta["index"]
        key = f"cuda:{idx}"
        total_gb = meta.get("total_memory_gb")
        gpu_windows = device_windows.get(idx, ()) if device_windows is not None else windows
        used_values = [
            round(sample[MEM_USED_METRIC.sample_key] * MEM_USED_METRIC.scale, MEM_USED_METRIC.digits)
            for sample in samples
            if sample.get("gpu_index") == idx
            and sample.get(MEM_USED_METRIC.sample_key) is not None
            and _in_windows(sample["timestamp_monotonic_s"], gpu_windows)
        ]
        for snap in boundary_snapshots:
            if snap and key in snap and snap[key].get("used_gb") is not None:
                used_values.append(float(snap[key]["used_gb"]))
        peak_used_gb = round(max(used_values), 3) if used_values else None
        min_free_gb = (
            round(max(0.0, total_gb - peak_used_gb), 3)
            if total_gb is not None and peak_used_gb is not None
            else None
        )
        peaks[key] = {
            "total_gb": total_gb,
            "peak_used_gb": peak_used_gb,
            "min_free_gb": min_free_gb,
            "sample_count": len(used_values),
        }
    return peaks


def write_raw_samples_csv(output_path, samples, started_at_s):
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    csv_path = destination.with_name(f"{destination.stem}_raw_samples.csv")
    temporary = destination.parent / f".{csv_path.name}.tmp"
    columns = [metric.sample_key for metric in SAMPLER_METRICS] + [flag.sample_key for flag in THROTTLE_FLAGS]
    try:
        with temporary.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["elapsed_s", "gpu_index", "stage", *columns])
            for sample in samples:
                row = [
                    round(sample["timestamp_monotonic_s"] - started_at_s, 3),
                    sample.get("gpu_index"),
                    sample.get("stage"),
                ]
                for metric in SAMPLER_METRICS:
                    value = sample.get(metric.sample_key)
                    row.append("" if value is None else round(value * metric.scale, metric.digits))
                for flag in THROTTLE_FLAGS:
                    value = sample.get(flag.sample_key)
                    row.append("" if value is None else int(value))
                writer.writerow(row)
        temporary.replace(csv_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return csv_path

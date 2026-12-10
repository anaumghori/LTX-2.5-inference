import argparse
import bisect
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import torch

from src.config import (
    ENGINE_ROOT,
    EngineConfig,
    PARALLELISM_DATA,
    PARALLELISM_MODES,
    PARALLELISM_PIPELINE,
    PRECISION_MODES,
)
from src.logging_utils import ENV_LEVEL
from src.parallelism.topology import DEFAULT_LANE_COUNT
from src.profiling import ENV_LAST_REQUEST, ENV_REQUEST, ENV_STEPS, parse_windows

PROJECT_ROOT = ENGINE_ROOT
RESULTS_ROOT = Path(__file__).resolve().parent / "results"
DEFAULT_TRACE_APIS = ("cuda", "nvtx")
BASE_STATS_REPORTS = (
    "nvtx_sum",
    "nvtx_gpu_proj_sum",
    "cuda_gpu_kern_sum",
    "cuda_api_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_gpu_mem_size_sum",
)
DEFAULT_CAPTURE_STEPS = "8-12,24-"
MINIMUM_NSYS_RELEASE = (2024, 1)
PROMPT = (
    "A cinematic wide shot frames a red fox walking through a snowy forest at dawn, captured from "
    "a side angle as the camera tracks smoothly alongside it. Pale golden light filters through "
    "tall pines and the fox's breath shows in the cold air. A gust stirs loose snow from the "
    "branches while distant crows call and wind moves softly through the needles. Warm cinematic "
    "lighting, richly saturated film-grade color, crisp high-resolution detail in fur and snow."
)
IMAGE_PROMPT = (
    "Animate the butterfly in the reference image as it flaps its wings, lifts off from the flowers, "
    "and flies gently upward before hovering in the air. Keep the same butterfly, orange-and-black "
    "wing pattern, flowers, and blue background."
)


def parse_args(argv=None):
    defaults = EngineConfig()
    parser = argparse.ArgumentParser(
        prog="python -m profiling.profile_engine",
        description=(
            "Standalone Nsight Systems profiler for the production engine in data (default) or "
            "pipeline parallelism mode. Requires CUDA GPUs, the model checkpoint, and the nsys CLI (>= 2024.1)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--parallelism",
        choices=PARALLELISM_MODES,
        default=PARALLELISM_DATA,
        help="Execution mode to profile: 'data' (default) or 'pipeline'.",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated CUDA device indices (e.g. '0,1').",
    )
    parser.add_argument("--label", default=None, help="Results folder name; defaults to the start time.")
    parser.add_argument(
        "--image-path",
        default="",
        help="Reference image path for image-to-video profiling; selects a butterfly motion prompt.",
    )
    parser.add_argument("--clip-seconds", type=float, default=12.0, help="Length of the generated clip.")
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.generation.num_inference_steps,
        help="Coarse-stage denoising steps.",
    )
    parser.add_argument(
        "--capture-steps",
        default=DEFAULT_CAPTURE_STEPS,
        help=(
            "Coarse-stage steps to collect, as `start-end` ranges separated by commas; `start-` "
            "runs to the end of the measured requests. Collection is skipped between ranges, and "
            "each range stays open until every request collecting in it finishes its end step."
        ),
    )
    parser.add_argument(
        "--concurrent-requests",
        type=int,
        default=None,
        help=(
            "Requests measured at the same time (defaults to 2 in pipeline mode, or the replica "
            "count in data mode). In data mode, requests beyond the replica count run in later "
            "waves, and each wave is captured as its own range."
        ),
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=None,
        help=(
            "Requests to run before the measured ones to compile graphs and grow the allocator "
            "(defaults to 1 in pipeline mode, or the replica count in data mode)."
        ),
    )
    parser.add_argument("--front-device", type=int, default=None, help="Pipeline mode only: GPU running the leading blocks.")
    parser.add_argument("--back-device", type=int, default=None, help="Pipeline mode only: GPU running the trailing blocks.")
    parser.add_argument(
        "--lane-count",
        type=int,
        default=None,
        help="Pipeline mode only: concurrent in-flight lanes (defaults to --concurrent-requests).",
    )
    parser.add_argument(
        "--precision",
        choices=PRECISION_MODES,
        default=None,
        help="Transformer linear precision ('nvfp4_svdquant' default, 'fp8', or 'bf16').",
    )
    parser.add_argument("--checkpoint-dir", default="", help="Local checkpoint folder instead of downloading it.")
    parser.add_argument(
        "--osrt",
        action="store_true",
        help="Also trace OS runtime library calls (`--trace=...,osrt`) and export `osrt_sum`.",
    )
    parser.add_argument(
        "--cpu-sampling",
        action="store_true",
        help=(
            "Enable CPU IP sampling and context-switch tracing (`--sample=process-tree "
            "--cpuctxsw=process-tree`); requires Linux perf permissions."
        ),
    )
    parser.add_argument(
        "--python-sampling",
        action="store_true",
        help=(
            "Sample Python call stacks (`--python-sampling=true`); also enables process-tree CPU "
            "sampling (`--sample=process-tree --cpuctxsw=process-tree`)."
        ),
    )
    parser.add_argument(
        "--gpu-metrics",
        action="store_true",
        help=(
            "Collect hardware GPU metrics on the active devices (`--gpu-metrics-devices`); "
            "requires NVIDIA profiling permissions."
        ),
    )
    parser.add_argument(
        "--cuda-memory-usage",
        action="store_true",
        help="Track CUDA memory allocations on the timeline (`--cuda-memory-usage=true`); adds runtime overhead.",
    )
    return parser.parse_args(argv)


def _resolve_run_settings(args):
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    if args.image_path and not Path(args.image_path).is_file():
        raise SystemExit(f"--image-path does not point to a file: {args.image_path!r}.")

    parsed_devices = None
    if args.devices is not None:
        parts = [part.strip() for part in args.devices.split(",") if part.strip()]
        if not parts:
            raise SystemExit("--devices cannot be empty.")
        try:
            parsed_devices = tuple(int(part) for part in parts)
        except ValueError:
            raise SystemExit(f"--devices must be comma-separated integers, got {args.devices!r}.") from None
        if any(device < 0 for device in parsed_devices) or len(set(parsed_devices)) != len(parsed_devices):
            raise SystemExit(f"--devices must list unique non-negative GPU indices, got {parsed_devices}.")

    defaults = EngineConfig()
    if not math.isfinite(args.clip_seconds) or not (
        defaults.min_seconds <= args.clip_seconds <= defaults.max_seconds
    ):
        raise SystemExit(
            f"--clip-seconds must be within [{defaults.min_seconds:g}, {defaults.max_seconds:g}], "
            f"got {args.clip_seconds!r}."
        )

    available = torch.cuda.device_count()
    if args.parallelism == PARALLELISM_PIPELINE:
        if available < 2:
            raise SystemExit(f"Pipeline parallelism requires 2 visible CUDA devices, got {available}.")
        if parsed_devices is not None:
            if args.front_device is not None or args.back_device is not None:
                raise SystemExit("--devices cannot be combined with --front-device or --back-device.")
            if len(parsed_devices) != 2:
                raise SystemExit(f"--parallelism pipeline requires 2 devices, got {parsed_devices}.")
            devices = parsed_devices
        else:
            front = 0 if args.front_device is None else args.front_device
            back = 1 if args.back_device is None else args.back_device
            if front < 0 or back < 0:
                raise SystemExit("--front-device and --back-device must be non-negative.")
            if front == back:
                raise SystemExit("--front-device and --back-device have to differ; each half needs a GPU.")
            devices = (front, back)
        if any(device >= available for device in devices):
            raise SystemExit(
                f"Requested CUDA device(s) {devices}, but only {available} CUDA device(s) are visible."
            )
        device_roles = {devices[0]: "front", devices[1]: "back"}
        warmup_requests = 1 if args.warmup_requests is None else args.warmup_requests
        concurrent_requests = DEFAULT_LANE_COUNT if args.concurrent_requests is None else args.concurrent_requests
        if warmup_requests < 1:
            raise SystemExit(
                "--warmup-requests has to be at least 1: the warmup request is what builds the compiled "
                "graphs before collection starts."
            )
        lane_count = concurrent_requests if args.lane_count is None else args.lane_count
        if lane_count < 1:
            raise SystemExit("--lane-count must be at least 1.")
    else:
        if args.front_device is not None or args.back_device is not None:
            raise SystemExit("--front-device and --back-device apply only to --parallelism pipeline.")
        if args.lane_count is not None:
            raise SystemExit("--lane-count applies only to --parallelism pipeline.")
        if available < 1:
            raise SystemExit("Data parallelism requires at least one visible CUDA device.")
        if parsed_devices is not None:
            if any(device >= available for device in parsed_devices):
                raise SystemExit(
                    f"Requested CUDA device(s) {parsed_devices}, but only {available} CUDA device(s) are visible."
                )
            devices = parsed_devices
        else:
            devices = tuple(range(available))
        device_roles = {device: f"replica-{idx}" for idx, device in enumerate(devices)}
        warmup_requests = len(devices) if args.warmup_requests is None else args.warmup_requests
        concurrent_requests = len(devices) if args.concurrent_requests is None else args.concurrent_requests
        if warmup_requests < len(devices):
            raise SystemExit(
                f"--warmup-requests ({warmup_requests}) must be at least the number of replicas "
                f"({len(devices)}) so every replica compiles graphs before collection starts."
            )
        lane_count = None

    if concurrent_requests < 1:
        raise SystemExit("--concurrent-requests has to be at least 1, or the run measures nothing.")
    return devices, device_roles, warmup_requests, concurrent_requests, lane_count


def require_nsys():
    path = shutil.which("nsys")
    if path is None:
        raise SystemExit(
            "nsys is not on PATH. Install the Nsight Systems CLI from NVIDIA's apt repository "
            "(`apt install nsight-systems`) or from its tarball, and put it on PATH."
        )
    version = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    release = re.search(r"version\s+(\d{4})\.(\d+)", version)
    if release is None or (int(release.group(1)), int(release.group(2))) < MINIMUM_NSYS_RELEASE:
        raise SystemExit(
            f"This script needs Nsight Systems {MINIMUM_NSYS_RELEASE[0]}.{MINIMUM_NSYS_RELEASE[1]} "
            f"or newer: it ends a profiler-API capture range explicitly. {path} reports "
            f"{version!r}."
        )
    return path, version


def make_run_dirs(label):
    root = RESULTS_ROOT / label
    if root.exists():
        raise SystemExit(f"{root} already exists; pick a label that has not been used.")
    paths = {name: root / name for name in ("reports", "stats", "logs", "outputs")}
    for path in paths.values():
        path.mkdir(parents=True)
    return root, paths


def _format_window(start, end):
    return f"{start}-" if end is None else f"{start}-{end}"


def _gpu_metrics_devices_arg(devices):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return ",".join(str(device) for device in devices)
    parts = [part.strip() for part in visible.split(",") if part.strip()]
    if parts and all(part.isdigit() for part in parts) and all(device < len(parts) for device in devices):
        return ",".join(parts[device] for device in devices)
    return "cuda-visible"


def profile_command(nsys, args, paths, devices, warmup_requests, concurrent_requests, lane_count):
    traced = list(DEFAULT_TRACE_APIS)
    if args.osrt:
        traced.append("osrt")
    command = [
        nsys,
        "profile",
        "--output",
        str(paths["reports"] / "engine"),
        f"--trace={','.join(traced)}",
        "--capture-range=cudaProfilerApi",
        # Every range becomes its own report, so a later wave or a reopened window is kept apart.
        "--capture-range-end=repeat",
    ]
    if args.cpu_sampling or args.python_sampling:
        command.extend(["--sample=process-tree", "--cpuctxsw=process-tree"])
    else:
        command.extend(["--sample=none", "--cpuctxsw=none"])
    if args.python_sampling:
        command.append("--python-sampling=true")
    if args.gpu_metrics:
        command.append(f"--gpu-metrics-devices={_gpu_metrics_devices_arg(devices)}")
    if args.cuda_memory_usage:
        command.append("--cuda-memory-usage=true")
    command.extend([
        sys.executable,
        "-m",
        "main",
        "--parallelism",
        args.parallelism,
        "--prompt",
        IMAGE_PROMPT if args.image_path else PROMPT,
        "--duration-seconds",
        str(args.clip_seconds),
        "--warmup",
        str(warmup_requests),
        "--repeat",
        str(concurrent_requests),
        "--height",
        str(EngineConfig().generation.height),
        "--width",
        str(EngineConfig().generation.width),
        "--steps",
        str(args.steps),
        "--results-dir",
        str(paths["outputs"]),
        "--checkpoint-dir",
        args.checkpoint_dir,
    ])
    if args.precision is not None:
        command.extend(["--precision", args.precision])
    if args.image_path:
        command.extend(["--image-path", args.image_path])
    if args.parallelism == PARALLELISM_PIPELINE:
        command.extend([
            "--lane-count",
            str(lane_count),
            "--front-device",
            str(devices[0]),
            "--back-device",
            str(devices[1]),
        ])
    else:
        command.extend([
            "--devices",
            ",".join(str(device) for device in devices),
        ])
    return command


def profile_environment(measured_request, last_request, capture_steps):
    return {
        **os.environ,
        ENV_REQUEST: str(measured_request),
        ENV_LAST_REQUEST: str(last_request),
        ENV_STEPS: capture_steps,
        ENV_LEVEL: "DEBUG",
    }


def run_profiled(command, paths, environment):
    log_path = paths["logs"] / "session.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        returncode = process.wait()
    if returncode != 0:
        raise SystemExit(
            f"The profiled run exited with {returncode}. Its output, including the engine's "
            f"traceback, is in {log_path}."
        )
    return log_path


def worker_pids(log_path):
    pattern = re.compile(r"Started the (front|back|replica-\d+) worker as pid (\d+)")
    found = {}
    for line in log_path.read_text().splitlines():
        match = pattern.search(line)
        if match:
            found[int(match.group(2))] = match.group(1)
    return found


def capture_ranges(log_path, windows):
    step_pattern = re.compile(
        r"Profiling capture range (\d+) \(window (\d+)/(\d+)\) opened at stage (\d+) step (\d+) "
        r"of request (\d+)"
    )
    image_pattern = re.compile(
        r"Profiling capture range (\d+) \(image preparation\) opened at request (\d+)"
    )
    found = []
    for line in log_path.read_text().splitlines():
        image_match = image_pattern.search(line)
        if image_match is not None:
            found.append({
                "range": int(image_match.group(1)),
                "kind": "image_preparation",
                "steps": "image preparation",
                "step": None,
                "request": int(image_match.group(2)),
            })
            continue
        step_match = step_pattern.search(line)
        if step_match is not None:
            start, end = windows[int(step_match.group(2)) - 1]
            found.append({
                "range": int(step_match.group(1)),
                "kind": "denoising_steps",
                "step_window": int(step_match.group(2)),
                "steps": _format_window(start, end),
                "step": int(step_match.group(5)),
                "request": int(step_match.group(6)),
            })
    return sorted(found, key=lambda entry: entry["range"])


def name_reports(reports_dir, pids):
    pattern = re.compile(r"^(?P<stem>engine)(?:_(?P<pid>\d+))?(?:\.(?P<window>\d+))?\.nsys-rep$")
    parsed = []
    for path in sorted(reports_dir.glob("*.nsys-rep")):
        match = pattern.match(path.name)
        pid = int(match.group("pid")) if match and match.group("pid") else None
        window = int(match.group("window")) if match and match.group("window") else None
        base_role = pids.get(pid, f"process-{pid}" if pid is not None else "engine")
        label = f"{base_role}_w{window}" if window is not None else base_role
        parsed.append((base_role, label, window, pid, path))
    parsed.sort(key=lambda item: (item[0], item[2] or 0, item[3] or 0))
    named = []
    for base_role, label, window, pid, path in parsed:
        target = reports_dir / f"{label}.nsys-rep"
        if target != path:
            if target.exists():
                raise RuntimeError(
                    f"Refusing to overwrite {target} when renaming profiler report {path}."
                )
            path.rename(target)
        named.append((label, base_role, window, pid, target))
    if not named:
        raise SystemExit(f"nsys wrote no report into {reports_dir}; see the session log beside it.")
    return named


def write_stats(nsys, named, paths, include_osrt=False):
    reports = BASE_STATS_REPORTS + (("osrt_sum",) if include_osrt else ())
    failures = {}
    for label, _, _, _, report in named:
        result = subprocess.run(
            [
                nsys,
                "stats",
                "--report",
                ",".join(reports),
                "--format",
                "csv",
                "--force-export=true",
                "--output",
                str(paths["stats"] / label),
                str(report),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            failures[label] = detail[-1] if detail else f"exit status {result.returncode}"
    return failures


def kernel_rows(paths, label):
    table = paths["stats"] / f"{label}_cuda_gpu_kern_sum.csv"
    if not table.exists():
        return 0
    with table.open() as rows:
        return max(0, sum(1 for _ in rows) - 1)


def _merge_intervals(intervals):
    """Collapse overlapping [start, end) intervals into disjoint spans."""
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def _covered_ns(merged):
    return sum(end - start for start, end in merged)


def _overlap_within_ns(merged, low, high):
    """Total nanoseconds of merged intervals overlapping [low, high)."""
    if high <= low or not merged:
        return 0
    total = 0
    for start, end in merged:
        if end <= low:
            continue
        if start >= high:
            break
        total += min(end, high) - max(start, low)
    return total


def _clip_intervals(merged, low, high):
    clipped = []
    for start, end in merged:
        if end <= low:
            continue
        if start >= high:
            break
        clipped.append((max(start, low), min(end, high)))
    return clipped


def _two_gpu_overlap(compute_front, nccl_front, compute_back, nccl_back, low, high):
    """Exact sweep-line breakdown of simultaneous front and back GPU states over [low, high)."""
    events = []
    for kind, intervals in (
        (0, _clip_intervals(compute_front, low, high)),
        (1, _clip_intervals(nccl_front, low, high)),
        (2, _clip_intervals(compute_back, low, high)),
        (3, _clip_intervals(nccl_back, low, high)),
    ):
        for start, end in intervals:
            events.append((start, kind, 1))
            events.append((end, kind, -1))
    events.sort()
    buckets = {
        "both_compute": 0,
        "front_compute_back_nccl": 0,
        "back_compute_front_nccl": 0,
        "both_nccl": 0,
        "front_compute_back_idle": 0,
        "back_compute_front_idle": 0,
        "one_nccl_one_idle": 0,
        "both_idle": 0,
    }
    active = [0, 0, 0, 0]
    cursor = low
    index = 0
    total_events = len(events)
    while index < total_events:
        stamp = events[index][0]
        if stamp > cursor:
            dt = stamp - cursor
            front_state = "compute" if active[0] > 0 else ("nccl" if active[1] > 0 else "idle")
            back_state = "compute" if active[2] > 0 else ("nccl" if active[3] > 0 else "idle")
            if front_state == "compute" and back_state == "compute":
                buckets["both_compute"] += dt
            elif front_state == "compute" and back_state == "nccl":
                buckets["front_compute_back_nccl"] += dt
            elif front_state == "nccl" and back_state == "compute":
                buckets["back_compute_front_nccl"] += dt
            elif front_state == "nccl" and back_state == "nccl":
                buckets["both_nccl"] += dt
            elif front_state == "compute":
                buckets["front_compute_back_idle"] += dt
            elif back_state == "compute":
                buckets["back_compute_front_idle"] += dt
            elif front_state == "nccl" or back_state == "nccl":
                buckets["one_nccl_one_idle"] += dt
            else:
                buckets["both_idle"] += dt
            cursor = stamp
        while index < total_events and events[index][0] == stamp:
            _, kind, delta = events[index]
            active[kind] += delta
            index += 1
    if cursor < high:
        buckets["both_idle"] += high - cursor
    span = high - low
    return {
        "window_s": round(span / 1e9, 3),
        **{
            key: {"s": round(ns / 1e9, 3), "pct": round(100.0 * ns / span, 2)}
            for key, ns in buckets.items()
        },
    }


def _replica_overlap(device_compute, devices, low, high):
    """Exact sweep-line concurrency breakdown across all data-parallel replicas over [low, high)."""
    events = []
    for idx, device_id in enumerate(devices):
        for start, end in _clip_intervals(device_compute[device_id], low, high):
            events.append((start, idx, 1))
            events.append((end, idx, -1))
    events.sort()
    buckets = {"all_compute": 0, "partial_compute": 0, "all_idle": 0}
    active = [0] * len(devices)
    cursor = low
    index = 0
    total_events = len(events)
    while index < total_events:
        stamp = events[index][0]
        if stamp > cursor:
            dt = stamp - cursor
            busy_count = sum(1 for count in active if count > 0)
            if busy_count == len(devices):
                buckets["all_compute"] += dt
            elif busy_count > 0:
                buckets["partial_compute"] += dt
            else:
                buckets["all_idle"] += dt
            cursor = stamp
        while index < total_events and events[index][0] == stamp:
            _, idx, delta = events[index]
            active[idx] += delta
            index += 1
    if cursor < high:
        buckets["all_idle"] += high - cursor
    span = high - low
    per_device_ns = [_overlap_within_ns(device_compute[d], low, high) for d in devices]
    max_ns = max(per_device_ns) if per_device_ns else 0
    balance = round(min(per_device_ns) / max_ns, 4) if max_ns > 0 else 1.0
    return {
        "window_s": round(span / 1e9, 3),
        "compute_balance_ratio": balance,
        **{
            key: {"s": round(ns / 1e9, 3), "pct": round(100.0 * ns / span, 2)}
            for key, ns in buckets.items()
        },
    }


def _find_innermost_range(indexed_ranges, launch_ts):
    """Find the innermost PushPop NVTX range on a thread enclosing `launch_ts`."""
    if indexed_ranges is None:
        return None
    starts, ranges, max_ends = indexed_ranges
    idx = bisect.bisect_right(starts, launch_ts) - 1
    while idx >= 0 and max_ends[idx] > launch_ts:
        if ranges[idx][1] > launch_ts:
            return ranges[idx][2]
        idx -= 1
    return None


def analyze_report(sqlite_path, mode, device_roles, devices, pids):
    db = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        names = {row[0]: row[1] for row in db.execute("SELECT id, value FROM StringIds")}
        kernels = db.execute(
            "SELECT start, end, deviceId, contextId, correlationId, globalPid, shortName, demangledName "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchall()
        context_pid = (
            {
                (context_id, device_id): process_id
                for process_id, device_id, context_id in db.execute(
                    "SELECT processId, deviceId, contextId FROM TARGET_INFO_CUDA_CONTEXT_INFO"
                )
            }
            if "TARGET_INFO_CUDA_CONTEXT_INFO" in tables
            else {}
        )
        runtime_rows = (
            db.execute(
                "SELECT start, end, globalTid, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
            ).fetchall()
            if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables
            else []
        )
        nvtx_rows = (
            db.execute(
                "SELECT start, end, eventType, text, globalTid, textId, domainId FROM NVTX_EVENTS"
            ).fetchall()
            if "NVTX_EVENTS" in tables
            else []
        )
        sync_rows = (
            db.execute(
                "SELECT COALESCE(e.name, CAST(s.syncType AS TEXT)), COUNT(*), SUM(s.end - s.start) "
                "FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION s "
                "LEFT JOIN ENUM_CUPTI_SYNC_TYPE e ON s.syncType = e.id "
                "GROUP BY s.syncType"
            ).fetchall()
            if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables
            else []
        )
        memcpy_rows = (
            db.execute(
                "SELECT COALESCE(e.label, e.name, CAST(m.copyKind AS TEXT)), COUNT(*), "
                "SUM(m.end - m.start), SUM(m.bytes), MAX(m.end - m.start), MAX(m.bytes) "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY m "
                "LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind = e.id "
                "GROUP BY m.copyKind"
            ).fetchall()
            if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables
            else []
        )
        diagnostic_rows = (
            db.execute(
                "SELECT timestamp, severity, text, globalPid FROM DIAGNOSTIC_EVENT ORDER BY timestamp"
            ).fetchall()
            if "DIAGNOSTIC_EVENT" in tables
            else []
        )
    finally:
        db.close()

    def resolve_pid(device_id, context_id, global_pid):
        if global_pid is not None:
            decoded = (global_pid >> 24) & 0xFFFFFF
            if decoded > 0:
                return decoded
        return context_pid.get((context_id, device_id))

    role_pids = {role: pid for pid, role in pids.items()}

    kernel_end_ns = max((end for _, end, *_ in kernels if end is not None), default=None)
    runtime_end_ns = max((end for _, end, *_ in runtime_rows if end is not None), default=None)
    end_candidates = [ts for ts in (kernel_end_ns, runtime_end_ns) if ts is not None]
    report_end_ns = max(end_candidates) if end_candidates else None

    by_device = {}
    for start, end, device_id, context_id, correlation_id, global_pid, short_id, demangled_id in kernels:
        short_name = names.get(short_id, "?")
        display_name = names.get(demangled_id) or short_name
        by_device.setdefault(device_id, []).append(
            (start, end, context_id, correlation_id, global_pid, short_name, display_name)
        )

    per_device = {}
    device_busy = {}
    device_compute = {}
    device_nccl = {}
    pid_to_device = {}
    for device_id in sorted(by_device):
        entries = by_device[device_id]
        all_intervals = [(s, e) for s, e, _, _, _, _, _ in entries]
        compute_intervals = [
            (s, e)
            for s, e, _, _, _, short_name, display_name in entries
            if "nccl" not in short_name.lower() and "nccl" not in display_name.lower()
        ]
        nccl_intervals = [
            (s, e)
            for s, e, _, _, _, short_name, display_name in entries
            if "nccl" in short_name.lower() or "nccl" in display_name.lower()
        ]
        merged_busy = _merge_intervals(all_intervals)
        if not merged_busy:
            continue
        merged_compute = _merge_intervals(compute_intervals)
        merged_nccl = _merge_intervals(nccl_intervals)
        device_busy[device_id] = merged_busy
        device_compute[device_id] = merged_compute
        device_nccl[device_id] = merged_nccl

        pid_counts = {}
        kernel_totals = {}
        for s, e, context_id, _, global_pid, _, display_name in entries:
            pid = resolve_pid(device_id, context_id, global_pid)
            if pid is not None:
                pid_counts[pid] = pid_counts.get(pid, 0) + 1
            kernel_totals[display_name] = kernel_totals.get(display_name, 0) + (e - s)
        dominant_pid = max(pid_counts, key=pid_counts.get) if pid_counts else None
        if dominant_pid is not None:
            pid_to_device[dominant_pid] = device_id

        span_ns = merged_busy[-1][1] - merged_busy[0][0]
        kernel_sum_ns = sum(e - s for s, e in all_intervals)
        busy_ns = _covered_ns(merged_busy)
        compute_ns = _covered_ns(merged_compute)
        nccl_ns = _covered_ns(merged_nccl)
        nccl_exposed_ns = busy_ns - compute_ns
        nccl_overlapped_ns = max(0, nccl_ns - nccl_exposed_ns)
        idle_ns = span_ns - busy_ns
        gaps = sorted(
            ((merged_busy[i][1], merged_busy[i + 1][0] - merged_busy[i][1]) for i in range(len(merged_busy) - 1)),
            key=lambda item: -item[1],
        )
        top_kernels = [
            {
                "name": name,
                "total_s": round(total_ns / 1e9, 3),
                "pct_of_kernel_sum": round(100.0 * total_ns / max(1, kernel_sum_ns), 2),
            }
            for name, total_ns in sorted(kernel_totals.items(), key=lambda item: -item[1])[:10]
        ]
        role = device_roles.get(device_id, f"device-{device_id}")
        per_device[str(device_id)] = {
            "role": role,
            "device_id": device_id,
            "pid": dominant_pid if dominant_pid is not None else role_pids.get(role),
            "kernel_count": len(entries),
            "span_s": round(span_ns / 1e9, 3),
            "kernel_sum_s": round(kernel_sum_ns / 1e9, 3),
            "busy_s": round(busy_ns / 1e9, 3),
            "busy_pct": round(100.0 * busy_ns / max(1, span_ns), 2),
            "compute_s": round(compute_ns / 1e9, 3),
            "compute_pct": round(100.0 * compute_ns / max(1, span_ns), 2),
            "nccl_s": round(nccl_ns / 1e9, 3),
            "nccl_exposed_s": round(nccl_exposed_ns / 1e9, 3),
            "nccl_overlapped_s": round(nccl_overlapped_ns / 1e9, 3),
            "idle_s": round(idle_ns / 1e9, 3),
            "idle_pct": round(100.0 * idle_ns / max(1, span_ns), 2),
            "intra_device_overlap_s": round(max(0, kernel_sum_ns - busy_ns) / 1e9, 3),
            "gap_count": len(gaps),
            "gap_total_s": round(sum(gap for _, gap in gaps) / 1e9, 3),
            "gaps_over_1ms": sum(1 for _, gap in gaps if gap >= 1_000_000),
            "gaps_over_10ms": sum(1 for _, gap in gaps if gap >= 10_000_000),
            "gaps_over_100ms": sum(1 for _, gap in gaps if gap >= 100_000_000),
            "top_gaps": [{"at_s": round(at / 1e9, 3), "ms": round(gap / 1e6, 2)} for at, gap in gaps[:10]],
            "top_kernels": top_kernels,
        }

    two_gpu_overlap = None
    replica_overlap = None
    if mode == PARALLELISM_PIPELINE:
        front_device, back_device = devices
        if front_device in device_busy and back_device in device_busy:
            overlap_low = max(device_busy[front_device][0][0], device_busy[back_device][0][0])
            overlap_high = min(device_busy[front_device][-1][1], device_busy[back_device][-1][1])
            if overlap_high > overlap_low:
                two_gpu_overlap = _two_gpu_overlap(
                    device_compute[front_device],
                    device_nccl[front_device],
                    device_compute[back_device],
                    device_nccl[back_device],
                    overlap_low,
                    overlap_high,
                )
    elif len(devices) > 1 and all(device in device_busy for device in devices):
        overlap_low = max(device_busy[device][0][0] for device in devices)
        overlap_high = min(device_busy[device][-1][1] for device in devices)
        if overlap_high > overlap_low:
            replica_overlap = _replica_overlap(device_compute, devices, overlap_low, overlap_high)

    custom_domains = {
        domain_id
        for _, _, event_type, _, _, _, domain_id in nvtx_rows
        if event_type == 75
    }

    pushpop_by_tid = {}
    startend_ranges = []
    cache_marks = 0
    phase_stats = {}
    for start, end, event_type, text, global_tid, text_id, domain_id in nvtx_rows:
        if domain_id in custom_domains:
            continue
        label = text or names.get(text_id)
        if event_type == 34:
            if (label or "").startswith("cache "):
                cache_marks += 1
        elif event_type == 59:
            effective_end = end
            if effective_end is None:
                if report_end_ns is None or start > report_end_ns:
                    continue
                effective_end = report_end_ns
            phase_name = label or "unlabelled"
            pushpop_by_tid.setdefault(global_tid, []).append((start, effective_end, phase_name))
            entry = phase_stats.setdefault(
                phase_name,
                {"instances": 0, "cpu_wall_ns": 0, "gpu_kernel_sum_ns": 0, "gpu_compute_ns": 0, "gpu_nccl_ns": 0, "kernels": 0},
            )
            entry["instances"] += 1
            entry["cpu_wall_ns"] += max(0, effective_end - start)
        elif event_type == 60:
            if label == "image/reference_preparation":
                continue
            truncated = end is None or (report_end_ns is not None and end > report_end_ns + 1_000_000_000)
            if truncated:
                if report_end_ns is None:
                    continue
                effective_end = max(start, report_end_ns)
            else:
                effective_end = end
            startend_ranges.append(
                (start, effective_end, (global_tid >> 24) & 0xFFFFFF, label or "unlabelled", truncated)
            )

    indexed_pushpop = {}
    for global_tid, ranges in pushpop_by_tid.items():
        ranges.sort(key=lambda item: (item[0], -item[1]))
        starts = [item[0] for item in ranges]
        max_ends = []
        running_max = -1
        for _, end, _ in ranges:
            if end > running_max:
                running_max = end
            max_ends.append(running_max)
        indexed_pushpop[global_tid] = (starts, ranges, max_ends)

    runtime_launches = {}
    runtime_api_totals = {}
    for start, end, global_tid, correlation_id, name_id in runtime_rows:
        pid = (global_tid >> 24) & 0xFFFFFF
        if correlation_id is not None:
            runtime_launches[(pid, correlation_id)] = (global_tid, start)
        api_name = names.get(name_id, str(name_id))
        dur = end - start
        api_entry = runtime_api_totals.setdefault(
            api_name, {"calls": 0, "total_ns": 0, "max_ns": 0, "slow_calls": 0, "slow_ns": 0}
        )
        api_entry["calls"] += 1
        api_entry["total_ns"] += dur
        if dur > api_entry["max_ns"]:
            api_entry["max_ns"] = dur
        if dur >= 1_000_000:
            api_entry["slow_calls"] += 1
            api_entry["slow_ns"] += dur

    for start, end, device_id, context_id, correlation_id, global_pid, short_id, demangled_id in kernels:
        pid = resolve_pid(device_id, context_id, global_pid)
        launch = runtime_launches.get((pid, correlation_id)) if pid is not None and correlation_id is not None else None
        if launch is not None:
            phase_name = _find_innermost_range(indexed_pushpop.get(launch[0]), launch[1]) or "unlabelled"
        else:
            phase_name = "unlabelled"
        entry = phase_stats.setdefault(
            phase_name,
            {"instances": 0, "cpu_wall_ns": 0, "gpu_kernel_sum_ns": 0, "gpu_compute_ns": 0, "gpu_nccl_ns": 0, "kernels": 0},
        )
        dur = end - start
        entry["gpu_kernel_sum_ns"] += dur
        entry["kernels"] += 1
        short_name = names.get(short_id, "")
        demangled_name = names.get(demangled_id, "")
        if "nccl" in short_name.lower() or "nccl" in demangled_name.lower():
            entry["gpu_nccl_ns"] += dur
        else:
            entry["gpu_compute_ns"] += dur

    phases = {
        name: {
            "instances": entry["instances"],
            "cpu_wall_s": round(entry["cpu_wall_ns"] / 1e9, 3),
            "gpu_kernel_sum_s": round(entry["gpu_kernel_sum_ns"] / 1e9, 3),
            "gpu_compute_s": round(entry["gpu_compute_ns"] / 1e9, 3),
            "gpu_nccl_s": round(entry["gpu_nccl_ns"] / 1e9, 3),
            "kernels": entry["kernels"],
        }
        for name, entry in sorted(phase_stats.items(), key=lambda item: -item[1]["gpu_kernel_sum_ns"])
    }

    role_to_device = {role: device_id for device_id, role in device_roles.items()}
    steps = {}
    for start, end, pid, label, truncated in sorted(startend_ranges):
        device_id = pid_to_device.get(pid)
        if device_id is None and pid in pids:
            device_id = role_to_device.get(pids[pid])
        busy_ns = _overlap_within_ns(device_busy.get(device_id, []), start, end) if device_id is not None else 0
        compute_ns = _overlap_within_ns(device_compute.get(device_id, []), start, end) if device_id is not None else 0
        nccl_ns = _overlap_within_ns(device_nccl.get(device_id, []), start, end) if device_id is not None else 0
        step_entry = {
            "pid": pid,
            "device_id": device_id,
            "start_s": round(start / 1e9, 3),
            "wall_s": round((end - start) / 1e9, 3),
            "device_busy_s": round(busy_ns / 1e9, 3),
            "device_compute_s": round(compute_ns / 1e9, 3),
            "device_nccl_s": round(nccl_ns / 1e9, 3),
        }
        if truncated:
            step_entry["truncated"] = True
        steps.setdefault(label, []).append(step_entry)

    synchronization = {
        name: {"count": count, "total_s": round((total_ns or 0) / 1e9, 3)}
        for name, count, total_ns in sync_rows
    }
    runtime_api = {
        name: {
            "calls": entry["calls"],
            "total_s": round(entry["total_ns"] / 1e9, 3),
            "avg_us": round(entry["total_ns"] / entry["calls"] / 1e3, 2),
            "max_ms": round(entry["max_ns"] / 1e6, 2),
            "calls_over_1ms": entry["slow_calls"],
            "time_over_1ms_s": round(entry["slow_ns"] / 1e9, 3),
        }
        for name, entry in sorted(runtime_api_totals.items(), key=lambda item: -item[1]["total_ns"])[:12]
    }
    memcpy = {
        kind: {
            "count": count,
            "total_s": round((total_ns or 0) / 1e9, 3),
            "total_mb": round((total_bytes or 0) / (1024 ** 2), 2),
            "max_ms": round((max_ns or 0) / 1e6, 2),
            "max_mb": round((max_bytes or 0) / (1024 ** 2), 2),
        }
        for kind, count, total_ns, total_bytes, max_ns, max_bytes in memcpy_rows
    }

    warning_tokens = ("ignored", "discarded", "dropped", "failed", "error")
    diagnostics = {"warnings": [], "info_count": 0}
    for ts, severity, text, global_pid in diagnostic_rows:
        lower = (text or "").lower()
        if severity >= 2 or any(token in lower for token in warning_tokens):
            diagnostics["warnings"].append({
                "at_s": round(ts / 1e9, 3),
                "severity": severity,
                "pid": (global_pid >> 24) & 0xFFFFFF if global_pid is not None else None,
                "text": text,
            })
        else:
            diagnostics["info_count"] += 1

    return {
        "per_device": per_device,
        "two_gpu_overlap": two_gpu_overlap,
        "replica_overlap": replica_overlap,
        "phases": phases,
        "steps": steps,
        "cache_marks": cache_marks,
        "synchronization": synchronization,
        "runtime_api": runtime_api,
        "memcpy": memcpy,
        "diagnostics": diagnostics,
    }


def write_summaries(nsys, named, paths, args, device_roles, devices, pids):
    summaries = {}
    for label, _, _, _, report in named:
        sqlite_path = report.with_suffix(".sqlite")
        if not sqlite_path.exists():
            subprocess.run(
                [
                    nsys,
                    "export",
                    "--type",
                    "sqlite",
                    "--force-overwrite=true",
                    "--output",
                    str(sqlite_path),
                    str(report),
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )
        summary = analyze_report(sqlite_path, args.parallelism, device_roles, devices, pids)
        summary_path = paths["stats"] / f"{label}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        summaries[label] = (summary_path, summary)
    return summaries


def gpu_names(indices):
    return [{"index": index, "name": torch.cuda.get_device_name(index)} for index in indices]


def manifest(
    args,
    root,
    paths,
    nsys,
    version,
    command,
    devices,
    warmup_requests,
    concurrent_requests,
    lane_count,
    measured_request,
    last_request,
    log_path,
    named,
    pids,
    ranges,
    summaries,
):
    """Everything a later reader needs to tell what this run measured."""
    def entries(directory, pattern):
        return [
            {"path": str(path.relative_to(root)), "bytes": path.stat().st_size}
            for path in sorted(directory.glob(pattern))
        ]

    traced = list(DEFAULT_TRACE_APIS)
    if args.osrt:
        traced.append("osrt")
    captured = {entry["range"]: entry for entry in ranges}
    defaults = EngineConfig()
    workload = {
        "parallelism_mode": args.parallelism,
        "precision": args.precision or defaults.resolved_precision,
        "devices": list(devices),
        "clip_seconds": args.clip_seconds,
        "height": defaults.generation.height,
        "width": defaults.generation.width,
        "steps": args.steps,
        "concurrent_requests": concurrent_requests,
        "warmup_requests": warmup_requests,
        "measured_requests": [measured_request, last_request],
        "checkpoint_dir": args.checkpoint_dir,
        "image_path": args.image_path or None,
    }
    if args.parallelism == PARALLELISM_PIPELINE:
        workload["lane_count"] = lane_count
    return {
        "label": root.name,
        "nsys": {
            "path": nsys,
            "version": version,
            "command": command,
            "options": {
                "trace": ",".join(traced),
                "cpu_sampling": args.cpu_sampling or args.python_sampling,
                "python_sampling": args.python_sampling,
                "gpu_metrics": args.gpu_metrics,
                "cuda_memory_usage": args.cuda_memory_usage,
            },
        },
        "workload": workload,
        "capture": {
            "requests": [measured_request, last_request],
            "steps": args.capture_steps,
            "ranges": ranges,
            "end": (
                "the image-encoding range covers reference-image preparation for the first measured "
                "request; denoising ranges close on the capture-owner worker after their selected "
                "step windows finish"
            ),
        },
        "gpus": gpu_names(devices),
        "processes": {role: pid for pid, role in pids.items()},
        "reports": [
            {
                "role": base_role,
                "label": label,
                "window": window,
                "capture_kind": captured.get(window if window is not None else 1, {}).get("kind", "denoising_steps"),
                "window_steps": captured.get(window if window is not None else 1, {}).get("steps", args.capture_steps),
                "opened_by_request": captured.get(window if window is not None else 1, {}).get("request"),
                "pid": pid,
                "path": str(report.relative_to(root)),
                "bytes": report.stat().st_size,
                "kernel_rows": kernel_rows(paths, label),
                "summary": str(summaries[label][0].relative_to(root)),
                "diagnostic_warnings": len(summaries[label][1]["diagnostics"]["warnings"]),
            }
            for label, base_role, window, pid, report in named
        ],
        "stats": entries(root / "stats", "*.csv"),
        "summaries": entries(root / "stats", "*_summary.json"),
        "outputs": entries(root / "outputs", "*"),
        "log": str(log_path.relative_to(root)),
    }


def main(argv=None):
    args = parse_args(argv)
    devices, device_roles, warmup_requests, concurrent_requests, lane_count = _resolve_run_settings(args)
    try:
        windows = parse_windows(args.capture_steps)
    except ValueError as error:
        raise SystemExit(f"--capture-steps: {error}") from None
    for start, end in windows:
        for step in (start, end):
            if step is not None and step >= args.steps:
                raise SystemExit(
                    f"--capture-steps {args.capture_steps} names step {step}, which is outside the "
                    f"{args.steps} coarse steps, so that window would never open."
                )
    nsys, version = require_nsys()
    label = args.label or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    root, paths = make_run_dirs(label)
    measured_request = warmup_requests + 1
    last_request = measured_request + concurrent_requests - 1
    command = profile_command(
        nsys, args, paths, devices, warmup_requests, concurrent_requests, lane_count
    )
    started = datetime.datetime.now().astimezone()
    print(
        f"Profiling ({args.parallelism} mode on devices {list(devices)}) into {root}: "
        f"loading, compiling, and running {warmup_requests + concurrent_requests} clips of "
        f"{args.clip_seconds:g}s."
    )
    log_path = run_profiled(
        command, paths, profile_environment(measured_request, last_request, args.capture_steps)
    )
    pids = worker_pids(log_path)
    ranges = capture_ranges(log_path, windows)
    named = name_reports(paths["reports"], pids)
    stats_failures = write_stats(nsys, named, paths, include_osrt=args.osrt)
    kernel_counts = {label: kernel_rows(paths, label) for label, _, _, _, _ in named}
    non_empty = [item for item in named if kernel_counts[item[0]] > 0]
    empty_reports = [
        label
        for label, _, _, _, _ in named
        if label not in stats_failures and kernel_counts[label] == 0
    ]
    summaries = write_summaries(nsys, non_empty, paths, args, device_roles, devices, pids)
    for database in paths["reports"].glob("*.sqlite"):
        database.unlink()
    problems = []
    found_windows = sorted({window if window is not None else 1 for _, _, window, _, _ in named})
    if not ranges:
        problems.append(
            "The session log names no profiling capture range, so the reports cannot be matched "
            "to the steps they hold."
        )
    if args.image_path and not any(entry["kind"] == "image_preparation" for entry in ranges):
        problems.append(
            "An image was supplied, but the session log contains no image-preparation capture range."
        )
    if ranges and found_windows != list(range(1, len(ranges) + 1)):
        problems.append(
            f"The session log names {len(ranges)} capture range(s), but nsys wrote "
            f"{found_windows}."
        )
    if empty_reports:
        problems.append(
            f"Report(s) {', '.join(empty_reports)} in {paths['reports']} hold no CUDA kernels, so "
            "capture failed to record device work."
        )
    for label, reason in stats_failures.items():
        problems.append(f"nsys stats failed for {label}: {reason}")
    if problems:
        raise SystemExit("\n".join(problems) + f"\nSee {paths['stats']} and {log_path}.")
    summary = manifest(
        args,
        root,
        paths,
        nsys,
        version,
        command,
        devices,
        warmup_requests,
        concurrent_requests,
        lane_count,
        measured_request,
        last_request,
        log_path,
        named,
        pids,
        ranges,
        summaries,
    )
    summary["started_at"] = started.isoformat()
    summary["elapsed_seconds"] = round((datetime.datetime.now().astimezone() - started).total_seconds(), 1)
    (root / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Reports in {paths['reports']}:")
    for report in summary["reports"]:
        report_summary = summaries[report["label"]][1]
        print(
            f"  {report['path']} (steps {report['window_steps']})  "
            f"{report['bytes'] / 1024 ** 2:.1f} MB, {report['kernel_rows']} kernel types, pid {report['pid']}"
        )
        for device_info in report_summary["per_device"].values():
            print(
                f"    gpu {device_info['device_id']} ({device_info['role']}): "
                f"busy {device_info['busy_pct']:.1f}%, compute {device_info['compute_pct']:.1f}%, "
                f"exposed nccl {device_info['nccl_exposed_s']:.2f}s"
            )
        overlap = report_summary["two_gpu_overlap"]
        if overlap is not None:
            print(
                f"    two-gpu overlap ({overlap['window_s']:.1f}s): "
                f"both_compute {overlap['both_compute']['pct']:.1f}%, "
                f"front_compute_back_nccl {overlap['front_compute_back_nccl']['pct']:.1f}%, "
                f"back_compute_front_nccl {overlap['back_compute_front_nccl']['pct']:.1f}%, "
                f"both_idle {overlap['both_idle']['pct']:.1f}%"
            )
        rep_overlap = report_summary["replica_overlap"]
        if rep_overlap is not None:
            print(
                f"    replica overlap ({rep_overlap['window_s']:.1f}s): "
                f"all_compute {rep_overlap['all_compute']['pct']:.1f}%, "
                f"partial_compute {rep_overlap['partial_compute']['pct']:.1f}%, "
                f"all_idle {rep_overlap['all_idle']['pct']:.1f}%, "
                f"balance {rep_overlap['compute_balance_ratio']:.3f}"
            )
        warnings = report_summary["diagnostics"]["warnings"]
        if warnings:
            print(f"    nsys diagnostic warnings: {len(warnings)} (see {report['summary']})")
    print(f"Tables: {len(summary['stats'])} CSVs and {len(summary['summaries'])} summary JSONs in {paths['stats']}")
    print(f"Manifest: {root / 'run.json'}")
    print(
        "Open each report once: one whose name carries no pid is the whole launch, with all "
        "workers already inside the same file."
    )


if __name__ == "__main__":
    main()

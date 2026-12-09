"""Unified benchmark suite for LTX-2.5 across BF16, FP8, NVFP4 SVDQuant, DP, and PP.

Usage:
    python -m benchmark.benchmark_engine [options]

Running with neither --parallelism nor --precision benchmarks all 7 standard
configurations sequentially. Pass both together to benchmark one configuration.

Options:
    -h, --help
        Show this help message and exit.

    --parallelism {data,pipeline}
        Execution mode. "data" runs independent workers on separate devices;
        "pipeline" splits the model across devices and streams request lanes
        through the stages.

    --precision {bf16,fp8,nvfp4_svdquant}
        Model precision. Must be passed together with --parallelism.

    --devices IDS
        Comma-separated CUDA device indices, e.g. "0" or "0,1". Individual mode
        only. Pipeline mode requires exactly two devices. Defaults to the first
        two visible devices; data mode uses all visible devices when fewer than
        two exist.

    --lane-count N
        Pipeline individual mode only. Number of concurrent request lanes.
        Defaults to 2.

    --concurrency-sweep COUNTS
        Pipeline individual mode only. Comma-separated lane counts to sweep,
        e.g. "3,4". Runs a throughput burst at each lane count and writes
        concurrency_sweep.json instead of the standard benchmark report.

    --warmup-requests N
        Warmup requests per configuration, excluded from metrics. Default: 2.

    --latency-requests N
        Sequential 12-second latency requests per configuration, alternating
        between T2V and I2V. Default: 2.

    --throughput-requests N
        Concurrent mixed-workload requests in the throughput burst. Default: 6.
        Set to 0 to skip the throughput phase.

    --checkpoint-dir PATH
        Local checkpoint directory. Empty uses the EngineConfig default.

    --results-root PATH
        Root directory for JSON reports and saved MP4 samples.
        Default: benchmark/results.

    --no-save-sample
        Skip saving the representative T2V and I2V MP4s. By default both
        latency samples are saved beside the report.

    --emit-raw-samples
        Write raw per-GPU nvidia-smi telemetry samples as CSV beside each report.

    --no-compile
        Ablation: disable torch.compile on transformer blocks.

    --no-residual-cache
        Ablation: disable step-level residual caching.

    --no-fuse-qkv
        Ablation: disable QKV/KV linear fusion.

Ablation flags write to the same results/<suite>/<precision> directory, so they
overwrite the standard benchmark report and samples for that configuration.
"""

import argparse
import concurrent.futures
import copy
import dataclasses
import gc
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import torch

from benchmark.reporting import (
    aggregate_component_timings,
    cleanup_temp_outputs,
    collect_warnings,
    compute_theoretical_max_lanes,
    compute_throughput,
    diff_transfer_stats,
    sample_filename,
    save_representative_video,
    summarize_values,
    write_report_atomic,
)
from benchmark.telemetry import (
    MultiGpuSampler,
    apply_worker_runtime_env,
    collect_environment_info,
    gpu_memory_snapshot,
    summarize_memory_peaks,
    summarize_window_telemetry,
    write_raw_samples_csv,
)
from benchmark.workloads import (
    BenchmarkConfigSpec,
    DEFAULT_LATENCY_REQUESTS,
    DEFAULT_THROUGHPUT_REQUESTS,
    DEFAULT_WARMUP_REQUESTS,
    FIXED_DURATION_SECONDS,
    FIXED_HEIGHT,
    FIXED_SEED,
    FIXED_STEPS,
    FIXED_WIDTH,
    MODE_I2V,
    MODE_T2V,
    build_latency_requests,
    build_throughput_requests,
    build_warmup_requests,
    canonical_matrix_configs,
    require_reference_images,
    resolve_suite_name,
)
from src.config import (
    EngineConfig,
    PARALLELISM_DATA,
    PARALLELISM_MODES,
    PARALLELISM_PIPELINE,
    PRECISION_MODES,
)
from src.device_memory import BYTES_PER_GB
from src.engine import Engine
from src.model.pipeline import LatentGeometry

DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _parse_int_list(raw_value, flag_name):
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{flag_name} cannot be empty.")
    values = tuple(int(part) for part in parts)
    if len(set(values)) != len(values):
        raise ValueError(f"{flag_name} must not contain duplicate values, got {values}.")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.benchmark_engine",
        description=(
            "Benchmark the optimized LTX-2.5 engine across BF16, FP8, and NVFP4 SVDQuant "
            "in data-parallel and pipeline-parallel modes. Running without --parallelism and "
            "--precision benchmarks all 7 standard configurations sequentially."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--parallelism",
        choices=PARALLELISM_MODES,
        default=None,
        help="Execution mode for individual benchmark mode: 'data' or 'pipeline'.",
    )
    parser.add_argument(
        "--precision",
        choices=PRECISION_MODES,
        default=None,
        help="Precision format for individual benchmark mode: 'bf16', 'fp8', or 'nvfp4_svdquant'.",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated CUDA device indices for individual mode (e.g. '0' or '0,1').",
    )
    parser.add_argument(
        "--lane-count",
        type=int,
        default=None,
        help="Pipeline mode only: override lane count (default remains 2).",
    )
    parser.add_argument(
        "--concurrency-sweep",
        default=None,
        help=(
            "Pipeline mode only: comma-separated lane counts to sweep explicitly (e.g. '3,4'). "
            "Not run in default mode."
        ),
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=DEFAULT_WARMUP_REQUESTS,
        help="Number of warmup requests per configuration (excluded from metrics).",
    )
    parser.add_argument(
        "--latency-requests",
        type=int,
        default=DEFAULT_LATENCY_REQUESTS,
        help="Number of sequential 12.0s latency requests per configuration (T2V + I2V).",
    )
    parser.add_argument(
        "--throughput-requests",
        type=int,
        default=DEFAULT_THROUGHPUT_REQUESTS,
        help="Number of concurrent mixed-workload requests in the throughput burst.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Local checkpoint directory (leave empty to use EngineConfig default).",
    )
    parser.add_argument(
        "--results-root",
        default=str(DEFAULT_RESULTS_ROOT),
        help="Root directory for benchmark JSON reports and saved muxed MP4 samples.",
    )
    parser.add_argument(
        "--no-save-sample",
        dest="save_sample",
        action="store_false",
        help="Skip saving representative muxed MP4s.",
    )
    parser.add_argument(
        "--emit-raw-samples",
        action="store_true",
        help="Write raw per-GPU nvidia-smi telemetry samples as CSV beside each report.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Ablation: disable torch.compile on transformer blocks.",
    )
    parser.add_argument(
        "--no-residual-cache",
        action="store_true",
        help="Ablation: disable step-level residual caching.",
    )
    parser.add_argument(
        "--no-fuse-qkv",
        action="store_true",
        help="Ablation: disable QKV/KV linear fusion.",
    )
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def _validate_args(parser, args):
    if (args.parallelism is None) != (args.precision is None):
        parser.error("--parallelism and --precision must be passed together in individual mode.")

    is_individual = args.parallelism is not None
    if not is_individual:
        if args.devices is not None:
            parser.error("--devices applies only in individual mode with --parallelism and --precision.")
        if args.lane_count is not None:
            parser.error("--lane-count applies only in individual mode with --parallelism pipeline.")
        if args.concurrency_sweep is not None:
            parser.error("--concurrency-sweep applies only in individual mode with --parallelism pipeline.")

    if args.parallelism == PARALLELISM_DATA:
        if args.lane_count is not None:
            parser.error("--lane-count applies only to --parallelism pipeline.")
        if args.concurrency_sweep is not None:
            parser.error("--concurrency-sweep applies only to --parallelism pipeline.")

    if args.lane_count is not None and args.lane_count < 1:
        parser.error("--lane-count must be >= 1.")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be >= 0.")
    if args.latency_requests < 1 and args.concurrency_sweep is None:
        parser.error("--latency-requests must be >= 1.")
    if args.throughput_requests < 0:
        parser.error("--throughput-requests must be >= 0.")

    args.parsed_devices = None
    if args.devices is not None:
        try:
            devices = _parse_int_list(args.devices, "--devices")
        except ValueError as exc:
            parser.error(str(exc))
        if any(idx < 0 for idx in devices):
            parser.error(f"--devices indices must be non-negative, got {devices}.")
        if args.parallelism == PARALLELISM_PIPELINE and len(devices) != 2:
            parser.error(f"--parallelism pipeline requires 2 devices, got {devices}.")
        args.parsed_devices = devices

    args.sweep_lanes = None
    if args.concurrency_sweep is not None:
        try:
            lanes = _parse_int_list(args.concurrency_sweep, "--concurrency-sweep")
        except ValueError as exc:
            parser.error(str(exc))
        if any(lane < 1 for lane in lanes):
            parser.error(f"--concurrency-sweep lane counts must be >= 1, got {lanes}.")
        args.sweep_lanes = lanes


def _build_engine_config(spec, temp_media_dir, args):
    config = EngineConfig()
    config.parallelism_mode = spec.parallelism
    config.devices = spec.devices
    if spec.parallelism == PARALLELISM_PIPELINE and spec.lane_count is not None:
        config.lane_count = spec.lane_count
    config.precision = spec.precision
    config.checkpoint_dir = args.checkpoint_dir
    config.results_dir = str(temp_media_dir)
    config.generation.height = FIXED_HEIGHT
    config.generation.width = FIXED_WIDTH
    config.generation.num_inference_steps = FIXED_STEPS
    config.generation.seed = FIXED_SEED

    if args.no_compile:
        config.compile_blocks = False
    if args.no_fuse_qkv:
        config.fuse_qkv = False
    if args.no_residual_cache:
        config.cache.leading_blocks = 0
        config.cache.tail_blocks = 0
    return config


def _validate_generation_result(result, item, geometry, engine_config):
    if result.frames <= 0 or result.duration_seconds <= 0.0:
        raise RuntimeError(
            f"Request {item.label!r} produced invalid output dimensions: "
            f"frames={result.frames}, duration={result.duration_seconds}."
        )
    if item.requested_duration_seconds is not None:
        expected_frames = geometry.resolve_frames(item.requested_duration_seconds)
        if result.frames != expected_frames:
            raise RuntimeError(
                f"Request {item.label!r} produced {result.frames} frames, expected "
                f"{expected_frames} for {item.requested_duration_seconds}s."
            )
    else:
        min_frames = geometry.resolve_frames(engine_config.min_seconds)
        max_frames = geometry.resolve_frames(engine_config.max_seconds)
        if not min_frames <= result.frames <= max_frames:
            raise RuntimeError(
                f"Auto-duration request {item.label!r} produced {result.frames} frames, "
                f"outside bounds [{min_frames}, {max_frames}]."
            )
    video_path = Path(result.video_path)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Request {item.label!r} did not produce a non-empty MP4 at {video_path}.")


def _capture_clock_anchor(started_at_s):
    now_utc = datetime.now(timezone.utc)
    delta_s = max(0.0, time.monotonic() - started_at_s)
    return started_at_s, now_utc - timedelta(seconds=delta_s)


def _mono_to_utc_iso(mono_s, clock_anchor):
    anchor_mono, anchor_utc = clock_anchor
    return (anchor_utc + timedelta(seconds=mono_s - anchor_mono)).isoformat()


def _build_timestamp_fields(submitted_s, started_s, finished_s, phase_start_s, clock_anchor):
    anchor_mono = clock_anchor[0]
    return {
        "submitted_at_utc": _mono_to_utc_iso(submitted_s, clock_anchor),
        "started_at_utc": _mono_to_utc_iso(started_s, clock_anchor),
        "finished_at_utc": _mono_to_utc_iso(finished_s, clock_anchor),
        "submitted_offset_s": round(submitted_s - phase_start_s, 4),
        "started_offset_s": round(started_s - phase_start_s, 4),
        "finished_offset_s": round(finished_s - phase_start_s, 4),
        "benchmark_elapsed_start_s": round(started_s - anchor_mono, 4),
        "benchmark_elapsed_end_s": round(finished_s - anchor_mono, 4),
    }


def _build_request_record(
    item,
    result,
    geometry,
    wall_seconds,
    timings,
    timestamps,
    *,
    execution_seconds=None,
    queue_wait_seconds=None,
):
    duration = float(result.duration_seconds)
    service_s = execution_seconds if execution_seconds is not None else wall_seconds
    video_grid = geometry.video_grid_for(result.frames, FIXED_HEIGHT, FIXED_WIDTH)
    audio_grid = geometry.audio_grid(result.frames)
    record = {
        "label": item.label,
        "mode": item.mode,
        "requested_duration_seconds": item.requested_duration_seconds,
        "duration_source": "duration_head" if item.requested_duration_seconds is None else "fixed",
        "has_reference_image": bool(item.image_path),
        "reference_image": Path(item.image_path).name if item.image_path else None,
        "engine_request_id": result.request_id,
        "frames": result.frames,
        "stage1_video_tokens": video_grid.tokens,
        "stage2_video_tokens": video_grid.refined().tokens,
        "audio_tokens": audio_grid.tokens,
        "duration_seconds": round(duration, 4),
        "wall_seconds_per_video_second": round(wall_seconds / duration, 4) if duration > 0 else None,
        "execution_seconds_per_video_second": round(service_s / duration, 4) if duration > 0 else None,
        "frames_per_second": round(result.frames / service_s, 4) if service_s > 0 else None,
        **timestamps,
        "video_path": str(result.video_path),
        "timings": timings or None,
    }
    if execution_seconds is not None:
        record["execution_seconds"] = round(execution_seconds, 4)
    if queue_wait_seconds is not None:
        record["queue_wait_seconds"] = round(queue_wait_seconds, 4)
    return record


def _run_concurrent_batch(engine, items, geometry, clock_anchor):
    batch_start = time.monotonic()
    futures = {}
    for index, item in enumerate(items):
        submit_start = time.monotonic()
        future = engine.submit(item.to_request())
        futures[future] = {
            "batch_index": index,
            "item": item,
            "submit_start_s": submit_start,
            "submit_call_seconds": round(time.monotonic() - submit_start, 6),
        }

    records = []
    completion_order = []
    for rank, future in enumerate(concurrent.futures.as_completed(futures), start=1):
        meta = futures[future]
        item = meta["item"]
        result = future.result()
        done_s = time.monotonic()
        _validate_generation_result(result, item, geometry, engine.engine_config)
        elapsed = done_s - batch_start
        timings = dict(result.timings) if result.timings else {}
        submitted_s = timings.pop("submitted_monotonic_s", meta["submit_start_s"])
        started_s = timings.pop("started_monotonic_s", submitted_s)
        timings.pop("finished_monotonic_s", None)
        timestamps = _build_timestamp_fields(submitted_s, started_s, done_s, batch_start, clock_anchor)
        completion_order.append(item.label)
        record = _build_request_record(
            item,
            result,
            geometry,
            elapsed,
            timings,
            timestamps,
            execution_seconds=timings.get("execution_s"),
            queue_wait_seconds=timings.get("queue_wait_s"),
        )
        record["batch_index"] = meta["batch_index"]
        record["completion_rank"] = rank
        record["submit_call_seconds"] = meta["submit_call_seconds"]
        record["caller_wall_seconds"] = round(elapsed, 4)
        records.append(record)

    batch_end = time.monotonic()
    batch_wall_seconds = round(batch_end - batch_start, 4)
    records.sort(key=lambda entry: entry["batch_index"])
    return batch_wall_seconds, completion_order, records, (batch_start, batch_end)


def _run_sequential_requests(engine, items, geometry, clock_anchor):
    phase_start = time.monotonic()
    records = []
    for index, item in enumerate(items):
        start_s = time.monotonic()
        result = engine.generate([item.to_request()])[0]
        end_s = time.monotonic()
        wall_seconds = end_s - start_s
        _validate_generation_result(result, item, geometry, engine.engine_config)
        timings = dict(result.timings) if result.timings else {}
        submitted_s = timings.pop("submitted_monotonic_s", start_s)
        started_s = timings.pop("started_monotonic_s", start_s)
        timings.pop("finished_monotonic_s", None)
        timestamps = _build_timestamp_fields(submitted_s, started_s, end_s, phase_start, clock_anchor)
        record = _build_request_record(
            item,
            result,
            geometry,
            wall_seconds,
            timings,
            timestamps,
            execution_seconds=timings.get("execution_s"),
            queue_wait_seconds=timings.get("queue_wait_s"),
        )
        record["run_index"] = index + 1
        record["wall_seconds"] = round(wall_seconds, 4)
        record["window_monotonic_s"] = [start_s, end_s]
        records.append(record)
    phase_end = time.monotonic()
    return records, (phase_start, phase_end)


def _run_warmup(engine, spec, warmup_requests, geometry, sampler, clock_anchor):
    if warmup_requests <= 0:
        return {
            "requested": 0,
            "wall_seconds": 0.0,
            "started_at_utc": None,
            "finished_at_utc": None,
            "requests": [],
        }
    sampler.set_stage("warmup")
    items = build_warmup_requests(warmup_requests)
    concurrency = len(spec.devices) if spec.parallelism == PARALLELISM_DATA else (spec.lane_count or 2)
    if concurrency >= 2 and len(items) >= 2:
        wall_s, order, records, warmup_window = _run_concurrent_batch(
            engine, items, geometry, clock_anchor
        )
        return {
            "requested": len(items),
            "mode": "concurrent",
            "wall_seconds": wall_s,
            "started_at_utc": _mono_to_utc_iso(warmup_window[0], clock_anchor),
            "finished_at_utc": _mono_to_utc_iso(warmup_window[1], clock_anchor),
            "completion_order": order,
            "requests": _strip_transient_paths(records),
        }
    records, warmup_window = _run_sequential_requests(engine, items, geometry, clock_anchor)
    return {
        "requested": len(items),
        "mode": "sequential",
        "wall_seconds": round(sum(rec["wall_seconds"] for rec in records), 4),
        "started_at_utc": _mono_to_utc_iso(warmup_window[0], clock_anchor),
        "finished_at_utc": _mono_to_utc_iso(warmup_window[1], clock_anchor),
        "requests": _strip_transient_paths(records),
    }


def _resolve_text_encoder_residency(engine, spec):
    coordinator = engine._coordinator
    if spec.parallelism == PARALLELISM_PIPELINE:
        staged = coordinator._staged_peak_bytes.get("front", 0)
        return "host_staged" if staged > 0 else "gpu_resident"
    if coordinator._keep_text_encoder_on_gpu:
        return "gpu_resident"
    return "host_staged"


def _strip_transient_paths(records):
    cleaned = []
    for rec in records:
        copy_rec = dict(rec)
        copy_rec.pop("video_path", None)
        copy_rec.pop("window_monotonic_s", None)
        cleaned.append(copy_rec)
    return cleaned


def _output_dir_for_spec(results_root, spec):
    return Path(results_root) / spec.suite_name / spec.precision


def _save_latency_samples(latency_records, spec, out_dir):
    saved = {}
    for media_kind, mode in (("t2v", MODE_T2V), ("i2v", MODE_I2V)):
        match = next((rec for rec in latency_records if rec["mode"] == mode), None)
        if match is None:
            saved[media_kind] = None
            continue
        fname = sample_filename(spec.parallelism, spec.precision, spec.devices, media_kind=media_kind)
        meta = save_representative_video(match["video_path"], out_dir / fname)
        print(
            f"saved representative {media_kind} muxed MP4: {meta['filename']} "
            f"({meta['size_mb']} MB, video={meta['video_codec']}, audio={meta['audio_codec']})"
        )
        saved[media_kind] = meta
    return saved


def _summarize_mode_latency(records, num_gpus):
    if not records:
        return summarize_values([]), compute_throughput(0, 0.0, 0.0, num_gpus, request_count=0)
    walls = [rec["wall_seconds"] for rec in records]
    frames = sum(rec["frames"] for rec in records)
    vid_s = sum(rec["duration_seconds"] for rec in records)
    return (
        summarize_values(walls),
        compute_throughput(frames, vid_s, sum(walls), num_gpus, request_count=len(records)),
    )


def _summarize_concurrent_phase(
    records,
    batch_wall,
    completion_order,
    devices,
    sampler,
    window,
    device_metas,
    boundary_snapshots,
    clock_anchor,
    *,
    latency_aggregate_fps=None,
    transfer_stats=None,
):
    total_frames = sum(rec["frames"] for rec in records)
    total_stage1_video_tokens = sum(rec["stage1_video_tokens"] for rec in records)
    total_stage2_video_tokens = sum(rec["stage2_video_tokens"] for rec in records)
    total_audio_tokens = sum(rec["audio_tokens"] for rec in records)
    total_vid_s = sum(rec["duration_seconds"] for rec in records)
    req_walls = [rec["caller_wall_seconds"] for rec in records]
    exec_walls = [
        rec["execution_seconds"] if rec.get("execution_seconds") is not None else rec["caller_wall_seconds"]
        for rec in records
    ]
    queue_waits = [rec["queue_wait_seconds"] for rec in records if rec.get("queue_wait_seconds") is not None]
    first_done = min(req_walls) if req_walls else None
    last_done = max(req_walls) if req_walls else None
    telemetry = summarize_window_telemetry(
        sampler.samples,
        [window],
        device_metas,
        unavailable_reason=sampler.unavailable_reason,
    )
    gpu_memory_peaks = summarize_memory_peaks(
        sampler.samples,
        [window],
        device_metas,
        boundary_snapshots=boundary_snapshots,
    )
    throughput_stats = compute_throughput(
        total_frames,
        total_vid_s,
        batch_wall,
        len(devices),
        request_count=len(records),
    )
    agg_fps = throughput_stats.get("aggregate_fps")
    speedup_vs_latency = (
        round(agg_fps / latency_aggregate_fps, 4)
        if agg_fps and latency_aggregate_fps and latency_aggregate_fps > 0
        else None
    )
    auto_predictions = [
        {
            "label": rec["label"],
            "predicted_duration_seconds": rec["duration_seconds"],
            "frames": rec["frames"],
        }
        for rec in records
        if rec["duration_source"] == "duration_head"
    ]
    summary = {
        "request_count": len(records),
        "started_at_utc": _mono_to_utc_iso(window[0], clock_anchor),
        "finished_at_utc": _mono_to_utc_iso(window[1], clock_anchor),
        "total_frames": total_frames,
        "total_stage1_video_tokens": total_stage1_video_tokens,
        "total_stage2_video_tokens": total_stage2_video_tokens,
        "total_audio_tokens": total_audio_tokens,
        "total_generated_video_seconds": round(total_vid_s, 4),
        "batch_wall_seconds": batch_wall,
        "first_completion_seconds": round(first_done, 4) if first_done is not None else None,
        "last_completion_seconds": round(last_done, 4) if last_done is not None else None,
        "completion_spread_seconds": (
            round(last_done - first_done, 4) if (first_done is not None and last_done is not None) else None
        ),
        "avg_inflight_requests": (
            round(sum(exec_walls) / batch_wall, 4) if batch_wall > 0 and exec_walls else None
        ),
        "throughput_speedup_vs_latency": speedup_vs_latency,
        "request_wall_seconds": summarize_values(req_walls),
        "request_execution_seconds": summarize_values(exec_walls),
        "request_queue_wait_seconds": summarize_values(queue_waits),
        "completion_order": completion_order,
        "auto_duration_predictions": auto_predictions,
        "throughput": throughput_stats,
        "gpu_memory_peaks": gpu_memory_peaks,
        "component_timings": aggregate_component_timings(records),
        "gpu_telemetry": telemetry,
        "requests": _strip_transient_paths(records),
    }
    if transfer_stats is not None:
        summary["transfer_stats"] = transfer_stats
    return summary


def _latency_device_windows(latency_records, spec):
    if spec.parallelism != PARALLELISM_DATA:
        return None
    device_windows = {idx: [] for idx in spec.devices}
    for rec in latency_records:
        dev_str = (rec.get("timings") or {}).get("device")
        if not dev_str or not dev_str.startswith("cuda:"):
            raise RuntimeError(
                f"Latency record {rec.get('label')!r} is missing worker device timing metadata: {dev_str!r}."
            )
        idx = int(dev_str.split(":", 1)[1])
        if idx not in device_windows:
            raise RuntimeError(
                f"Latency record {rec.get('label')!r} ran on unexpected device {dev_str!r} "
                f"outside configured {spec.devices}."
            )
        device_windows[idx].append(tuple(rec["window_monotonic_s"]))
    return device_windows


def _run_single_configuration(spec, args):
    out_dir = _output_dir_for_spec(args.results_root, spec)
    report_path = out_dir / "results.json"
    temp_media_dir = out_dir / "_tmp_media"

    print(
        f"starting benchmark: suite={spec.suite_name} parallelism={spec.parallelism} "
        f"precision={spec.precision} devices={spec.devices} lane_count={spec.lane_count}"
    )

    env_info = collect_environment_info(spec.devices)
    pre_load_mem = gpu_memory_snapshot(spec.devices)
    config = _build_engine_config(spec, temp_media_dir, args)

    latency_items = build_latency_requests(args.latency_requests)
    throughput_items = (
        build_throughput_requests(args.throughput_requests) if args.throughput_requests > 0 else []
    )

    sampler = MultiGpuSampler(spec.devices)
    engine = None
    representative_media = None
    latency_records = []
    lat_pre_mem = None
    lat_post_mem = None
    thr_raw = None
    pipeline_info = None
    warmup_summary = None
    text_encoder_residency = None
    staged_peak_gb = {}
    post_load_mem = None
    startup_seconds = None
    lat_phase_window = None
    post_warmup_transfers = None
    post_latency_transfers = None
    post_throughput_transfers = None
    clock_anchor = None
    try:
        load_start = time.monotonic()
        engine = Engine(config)
        startup_seconds = round(time.monotonic() - load_start, 4)
        geometry = LatentGeometry.from_configs(engine.model_config, engine.engine_config)
        post_load_mem = gpu_memory_snapshot(spec.devices)
        coordinator = engine._coordinator
        apply_worker_runtime_env(env_info, coordinator._worker_runtime_env)
        text_encoder_residency = _resolve_text_encoder_residency(engine, spec)
        staged_peak_gb = {
            role: round(val / BYTES_PER_GB, 3)
            for role, val in coordinator._staged_peak_bytes.items()
        }

        if spec.parallelism == PARALLELISM_PIPELINE:
            pipeline_info = {
                "lane_count": coordinator.lane_count,
                "split": dataclasses.asdict(coordinator.split),
                "split_description": coordinator.split.describe(),
                "theoretical_max_lanes": compute_theoretical_max_lanes(
                    coordinator._memory_reports,
                    coordinator._staged_peak_bytes,
                    engine.model_config,
                    engine.engine_config,
                ),
            }

        sampler.start()
        clock_anchor = _capture_clock_anchor(sampler.started_at_s)
        warmup_summary = _run_warmup(engine, spec, args.warmup_requests, geometry, sampler, clock_anchor)
        if spec.parallelism == PARALLELISM_PIPELINE:
            post_warmup_transfers = copy.deepcopy(coordinator._transfer_stats)

        # Phase 1: Controlled 12.0s single-request latency (T2V + I2V)
        sampler.set_stage("latency")
        lat_pre_mem = gpu_memory_snapshot(spec.devices)
        latency_records, lat_phase_window = _run_sequential_requests(
            engine, latency_items, geometry, clock_anchor
        )
        lat_post_mem = gpu_memory_snapshot(spec.devices)
        if spec.parallelism == PARALLELISM_PIPELINE:
            post_latency_transfers = copy.deepcopy(coordinator._transfer_stats)

        if args.save_sample and latency_records:
            representative_media = _save_latency_samples(latency_records, spec, out_dir)

        # Phase 2: Mixed production concurrent throughput burst (varying durations + T2V/I2V)
        if throughput_items:
            sampler.set_stage("throughput")
            thr_pre_mem = gpu_memory_snapshot(spec.devices)
            batch_wall, completion_order, thr_records, thr_window = _run_concurrent_batch(
                engine, throughput_items, geometry, clock_anchor
            )
            thr_post_mem = gpu_memory_snapshot(spec.devices)
            if spec.parallelism == PARALLELISM_PIPELINE:
                post_throughput_transfers = copy.deepcopy(coordinator._transfer_stats)
            thr_raw = {
                "batch_wall": batch_wall,
                "completion_order": completion_order,
                "records": thr_records,
                "window": thr_window,
                "boundary_snapshots": (thr_pre_mem, thr_post_mem),
            }

        if spec.parallelism == PARALLELISM_PIPELINE:
            pipeline_info["transfer_stats"] = dict(coordinator._transfer_stats)
    finally:
        sampler.stop()
        if engine is not None:
            engine.close()
        cleanup_temp_outputs(temp_media_dir)
        gc.collect()

    t2v_records = [rec for rec in latency_records if rec["mode"] == MODE_T2V]
    i2v_records = [rec for rec in latency_records if rec["mode"] == MODE_I2V]
    latency_active_gpus = 1 if spec.parallelism == PARALLELISM_DATA else len(spec.devices)
    t2v_wall_stats, t2v_throughput = _summarize_mode_latency(t2v_records, latency_active_gpus)
    i2v_wall_stats, i2v_throughput = _summarize_mode_latency(i2v_records, latency_active_gpus)
    all_wall_stats, all_throughput = _summarize_mode_latency(latency_records, latency_active_gpus)

    lat_transfer_stats = diff_transfer_stats(post_latency_transfers, post_warmup_transfers)
    thr_transfer_stats = diff_transfer_stats(post_throughput_transfers, post_latency_transfers)

    throughput_summary = None
    if thr_raw is not None:
        throughput_summary = _summarize_concurrent_phase(
            thr_raw["records"],
            thr_raw["batch_wall"],
            thr_raw["completion_order"],
            spec.devices,
            sampler,
            thr_raw["window"],
            env_info["devices"],
            thr_raw["boundary_snapshots"],
            clock_anchor,
            latency_aggregate_fps=all_throughput.get("aggregate_fps"),
            transfer_stats=thr_transfer_stats,
        )

    i2v_overhead = None
    if t2v_wall_stats["median"] and i2v_wall_stats["median"]:
        delta = i2v_wall_stats["median"] - t2v_wall_stats["median"]
        i2v_overhead = {
            "delta_seconds": round(delta, 4),
            "overhead_percent": round(100.0 * delta / t2v_wall_stats["median"], 2),
            "ratio": round(i2v_wall_stats["median"] / t2v_wall_stats["median"], 4),
        }

    lat_windows = [tuple(rec["window_monotonic_s"]) for rec in latency_records]
    lat_device_windows = _latency_device_windows(latency_records, spec)
    lat_telemetry = summarize_window_telemetry(
        sampler.samples,
        lat_windows,
        env_info["devices"],
        unavailable_reason=sampler.unavailable_reason,
        device_windows=lat_device_windows,
    )
    lat_mem_peaks = summarize_memory_peaks(
        sampler.samples,
        lat_windows,
        env_info["devices"],
        boundary_snapshots=(lat_pre_mem, lat_post_mem),
        device_windows=lat_device_windows,
    )

    latency_phase = {
        "request_count": len(latency_records),
        "started_at_utc": _mono_to_utc_iso(lat_phase_window[0], clock_anchor) if lat_phase_window else None,
        "finished_at_utc": _mono_to_utc_iso(lat_phase_window[1], clock_anchor) if lat_phase_window else None,
        "active_gpus": latency_active_gpus,
        "wall_seconds": all_wall_stats,
        "t2v_wall_seconds": t2v_wall_stats,
        "i2v_wall_seconds": i2v_wall_stats,
        "i2v_overhead": i2v_overhead,
        "throughput": all_throughput,
        "t2v_throughput": t2v_throughput,
        "i2v_throughput": i2v_throughput,
        "gpu_memory_peaks": lat_mem_peaks,
        "component_timings": aggregate_component_timings(latency_records),
        "t2v_component_timings": aggregate_component_timings(t2v_records),
        "i2v_component_timings": aggregate_component_timings(i2v_records),
        "gpu_telemetry": lat_telemetry,
        "requests": _strip_transient_paths(latency_records),
    }
    if lat_transfer_stats is not None:
        latency_phase["transfer_stats"] = lat_transfer_stats

    telemetry_sections = {"latency": lat_telemetry}
    if throughput_summary is not None:
        telemetry_sections["throughput"] = throughput_summary["gpu_telemetry"]
    warnings = collect_warnings(
        {"t2v": t2v_wall_stats, "i2v": i2v_wall_stats},
        telemetry_sections,
        text_encoder_residency=text_encoder_residency,
    )
    for warning in warnings:
        print(f"warning: {warning}")

    if args.emit_raw_samples:
        csv_path = write_raw_samples_csv(report_path, sampler.samples, sampler.started_at_s)
        print(f"raw telemetry written to {csv_path}")

    report = {
        "status": "ok",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "suite_name": spec.suite_name,
        "parallelism_mode": spec.parallelism,
        "precision": spec.precision,
        "devices": list(spec.devices),
        "num_gpus": len(spec.devices),
        "text_encoder_residency": text_encoder_residency,
        "staged_peak_gb": staged_peak_gb,
        "ablations": {
            "compile_blocks": not args.no_compile,
            "residual_cache": not args.no_residual_cache,
            "fuse_qkv": not args.no_fuse_qkv,
        },
        "warnings": warnings,
        "environment": env_info,
        "workload": {
            "latency_duration_seconds": FIXED_DURATION_SECONDS,
            "stage1_height": FIXED_HEIGHT,
            "stage1_width": FIXED_WIDTH,
            "output_height": FIXED_HEIGHT * 2,
            "output_width": FIXED_WIDTH * 2,
            "steps": FIXED_STEPS,
            "seed": FIXED_SEED,
            "warmup_requests": args.warmup_requests,
            "latency_requests": args.latency_requests,
            "throughput_requests": args.throughput_requests,
            "latency_modes": [item.mode for item in latency_items],
            "throughput_mix": [
                {
                    "label": item.label,
                    "mode": item.mode,
                    "requested_duration_seconds": item.requested_duration_seconds,
                }
                for item in throughput_items
            ],
        },
        "startup_seconds": startup_seconds,
        "pre_load_gpu_memory": pre_load_mem,
        "post_load_gpu_memory": post_load_mem,
        "pipeline_info": pipeline_info,
        "warmup_phase": warmup_summary,
        "latency_phase": latency_phase,
        "throughput_phase": throughput_summary,
        "representative_media": representative_media,
    }
    write_report_atomic(report_path, report)
    print(f"report written to {report_path}")
    print(
        f"summary [{spec.suite_name}/{spec.precision}]: "
        f"t2v_12s={t2v_wall_stats['median']}s i2v_12s={i2v_wall_stats['median']}s "
        f"mixed_fps={throughput_summary['throughput']['aggregate_fps'] if throughput_summary else 'N/A'}"
    )
    return report


def _run_pipeline_concurrency_sweep(devices, precision, args):
    out_dir = Path(args.results_root) / "pipeline_parallel" / precision
    sweep_path = out_dir / "concurrency_sweep.json"
    sweep_request_count = max(args.throughput_requests, max(args.sweep_lanes))
    sweep_items = build_throughput_requests(sweep_request_count)
    lane_results = []

    for lane_count in args.sweep_lanes:
        spec = BenchmarkConfigSpec(
            suite_name="pipeline_parallel",
            parallelism=PARALLELISM_PIPELINE,
            precision=precision,
            devices=devices,
            lane_count=lane_count,
        )
        temp_media_dir = out_dir / f"_tmp_sweep_l{lane_count}"
        print(
            f"starting pipeline concurrency sweep: precision={precision} "
            f"devices={devices} lane_count={lane_count} requests={sweep_request_count}"
        )
        env_info = collect_environment_info(devices)
        pre_load_mem = gpu_memory_snapshot(devices)
        config = _build_engine_config(spec, temp_media_dir, args)
        sampler = MultiGpuSampler(devices)
        engine = None
        staged_peak_gb = {}
        try:
            load_start = time.monotonic()
            engine = Engine(config)
            startup_seconds = round(time.monotonic() - load_start, 4)
            geometry = LatentGeometry.from_configs(engine.model_config, engine.engine_config)
            post_load_mem = gpu_memory_snapshot(devices)
            coordinator = engine._coordinator
            apply_worker_runtime_env(env_info, coordinator._worker_runtime_env)
            text_encoder_residency = _resolve_text_encoder_residency(engine, spec)
            staged_peak_gb = {
                role: round(val / BYTES_PER_GB, 3)
                for role, val in coordinator._staged_peak_bytes.items()
            }

            sampler.start()
            clock_anchor = _capture_clock_anchor(sampler.started_at_s)
            warmup_count = min(args.warmup_requests, lane_count) if args.warmup_requests > 0 else 0
            warmup_summary = _run_warmup(engine, spec, warmup_count, geometry, sampler, clock_anchor)
            post_warmup_transfers = copy.deepcopy(coordinator._transfer_stats)

            sampler.set_stage(f"sweep_l{lane_count}")
            pre_mem = gpu_memory_snapshot(devices)
            batch_wall, completion_order, records, sweep_window = _run_concurrent_batch(
                engine, sweep_items, geometry, clock_anchor
            )
            post_mem = gpu_memory_snapshot(devices)
            transfer_stats = dict(coordinator._transfer_stats)
        finally:
            sampler.stop()
            if engine is not None:
                engine.close()
            cleanup_temp_outputs(temp_media_dir)
            gc.collect()

        phase_summary = _summarize_concurrent_phase(
            records,
            batch_wall,
            completion_order,
            devices,
            sampler,
            sweep_window,
            env_info["devices"],
            (pre_mem, post_mem),
            clock_anchor,
            transfer_stats=diff_transfer_stats(transfer_stats, post_warmup_transfers),
        )
        warnings = collect_warnings(
            {},
            {f"sweep_l{lane_count}": phase_summary["gpu_telemetry"]},
            text_encoder_residency=text_encoder_residency,
        )
        for warning in warnings:
            print(f"warning: {warning}")

        if args.emit_raw_samples:
            csv_path = write_raw_samples_csv(
                out_dir / f"concurrency_sweep_l{lane_count}.json",
                sampler.samples,
                sampler.started_at_s,
            )
            print(f"raw telemetry written to {csv_path}")

        lane_entry = {
            "lane_count": lane_count,
            "startup_seconds": startup_seconds,
            "environment": env_info,
            "text_encoder_residency": text_encoder_residency,
            "staged_peak_gb": staged_peak_gb,
            "warnings": warnings,
            "pre_load_gpu_memory": pre_load_mem,
            "post_load_gpu_memory": post_load_mem,
            "warmup_phase": warmup_summary,
            **phase_summary,
            "cumulative_transfer_stats": transfer_stats,
        }
        lane_results.append(lane_entry)
        print(
            f"sweep lane_count={lane_count}: wall={batch_wall}s "
            f"fps={lane_entry['throughput']['aggregate_fps']}"
        )

    sweep_report = {
        "status": "ok",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parallelism_mode": PARALLELISM_PIPELINE,
        "precision": precision,
        "devices": list(devices),
        "swept_lane_counts": list(args.sweep_lanes),
        "sweep_request_count": sweep_request_count,
        "workload_mix": [
            {
                "label": item.label,
                "mode": item.mode,
                "requested_duration_seconds": item.requested_duration_seconds,
            }
            for item in sweep_items
        ],
        "lane_results": lane_results,
    }
    write_report_atomic(sweep_path, sweep_report)
    print(f"concurrency sweep written to {sweep_path}")
    return sweep_report


def main(argv=None):
    args = parse_args(argv)
    require_reference_images()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmark_engine, none found.")
    visible_count = torch.cuda.device_count()
    available_devices = tuple(range(visible_count))

    if args.parallelism is None:
        configs = canonical_matrix_configs(available_devices)
        for spec in configs:
            _run_single_configuration(spec, args)
        return

    if args.parsed_devices is not None:
        for idx in args.parsed_devices:
            if idx >= visible_count:
                raise SystemExit(
                    f"Requested device {idx}, but only {visible_count} CUDA device(s) are visible."
                )
        devices = args.parsed_devices
    elif args.parallelism == PARALLELISM_PIPELINE:
        if visible_count < 2:
            raise SystemExit(
                f"Pipeline parallelism requires 2 CUDA devices, found {visible_count}."
            )
        devices = (0, 1)
    else:
        devices = available_devices[:2] if visible_count >= 2 else available_devices

    if args.sweep_lanes is not None:
        _run_pipeline_concurrency_sweep(devices, args.precision, args)
        return

    suite_name = resolve_suite_name(args.parallelism, devices)
    spec = BenchmarkConfigSpec(
        suite_name=suite_name,
        parallelism=args.parallelism,
        precision=args.precision,
        devices=devices,
        lane_count=(args.lane_count if args.parallelism == PARALLELISM_PIPELINE else None),
    )
    _run_single_configuration(spec, args)


if __name__ == "__main__":
    main()

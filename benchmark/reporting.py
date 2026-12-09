"""Statistical summaries, throughput math, component aggregation, atomic JSON reporting, and sample MP4 handling."""

import json
import math
import re
import shutil
import statistics
import subprocess
from pathlib import Path
import imageio_ffmpeg

from src.config import PARALLELISM_PIPELINE, PRECISION_MODES
from src.device_memory import BYTES_PER_GB
from src.parallelism.topology import request_allowance_bytes

SPREAD_WARNING_PERCENT = 5.0
BYTES_PER_MB = 1024 ** 2
STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*?:\s+(Video|Audio):\s+([^\s,(]+)")
VIDEO_RES_RE = re.compile(r"Stream\s+#\d+:\d+.*?:\s+Video:[^\n]*?,\s*(\d{2,5})x(\d{2,5})\b")
DURATION_RE = re.compile(r"Duration:\s+(\d+):(\d+):(\d+(?:\.\d+)?)")


def nearest_rank_percentile(ordered, fraction):
    if not ordered:
        return None
    rank = min(len(ordered), max(1, math.ceil(fraction * len(ordered))))
    return ordered[rank - 1]


def summarize_values(values):
    if not values:
        return {
            "n": 0,
            "median": None,
            "mean": None,
            "min": None,
            "max": None,
            "p95": None,
            "spread_percent": None,
        }
    ordered = sorted(float(value) for value in values)
    median = statistics.median(ordered)
    return {
        "n": len(ordered),
        "median": round(median, 4),
        "mean": round(statistics.mean(ordered), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "p95": round(nearest_rank_percentile(ordered, 0.95), 4),
        "spread_percent": (
            round(100.0 * (ordered[-1] - ordered[0]) / median, 2)
            if len(ordered) >= 2 and median > 0
            else None
        ),
    }


def compute_throughput(total_frames, total_video_seconds, wall_seconds, num_gpus, request_count=1):
    if wall_seconds <= 0.0 or total_frames <= 0 or total_video_seconds <= 0.0 or num_gpus < 1:
        return {
            "aggregate_fps": None,
            "seconds_per_frame": None,
            "video_seconds_per_wall_second": None,
            "realtime_factor": None,
            "clips_per_hour": None,
            "per_gpu_fps": None,
            "per_gpu_video_seconds_per_wall_second": None,
            "per_gpu_clips_per_hour": None,
        }
    agg_fps = total_frames / wall_seconds
    agg_vid_rate = total_video_seconds / wall_seconds
    clips_per_hour = request_count * 3600.0 / wall_seconds
    return {
        "aggregate_fps": round(agg_fps, 4),
        "seconds_per_frame": round(wall_seconds / total_frames, 4),
        "video_seconds_per_wall_second": round(agg_vid_rate, 4),
        "realtime_factor": round(wall_seconds / total_video_seconds, 4),
        "clips_per_hour": round(clips_per_hour, 2),
        "per_gpu_fps": round(agg_fps / num_gpus, 4),
        "per_gpu_video_seconds_per_wall_second": round(agg_vid_rate / num_gpus, 4),
        "per_gpu_clips_per_hour": round(clips_per_hour / num_gpus, 2),
    }


def aggregate_component_timings(request_records):
    timing_keys = (
        "queue_wait_s",
        "prepare_s",
        "front_prepare_s",
        "back_prepare_s",
        "stage1_denoise_s",
        "stage2_refine_s",
        "denoise_total_s",
        "decode_submit_s",
        "d2h_copy_s",
        "decode_queue_wait_s",
        "decode_plus_d2h_s",
        "mux_write_s",
        "execution_s",
    )
    stage_summaries = {}
    for key in timing_keys:
        vals = [
            record["timings"][key]
            for record in request_records
            if record.get("timings") and record["timings"].get(key) is not None
        ]
        if vals:
            stage_summaries[key] = summarize_values(vals)

    reused_steps = []
    total_steps = []
    pos_hits = 0
    neg_hits = 0
    prompt_observations = 0
    for record in request_records:
        timings = record.get("timings") or {}
        if timings.get("residual_cache_reused_steps") is not None:
            reused_steps.append(int(timings["residual_cache_reused_steps"]))
        if timings.get("stage1_steps") is not None:
            total_steps.append(int(timings["stage1_steps"]))
        if "positive_prompt_cache_hit" in timings:
            prompt_observations += 1
            if timings["positive_prompt_cache_hit"]:
                pos_hits += 1
            if timings.get("negative_prompt_cache_hit"):
                neg_hits += 1

    mean_reused = statistics.mean(reused_steps) if reused_steps else None
    mean_total = statistics.mean(total_steps) if total_steps else None
    return {
        "stages": stage_summaries,
        "residual_cache": {
            "requests_observed": len(reused_steps),
            "stage1_steps": round(mean_total, 2) if mean_total is not None else None,
            "reused_steps_mean": round(mean_reused, 2) if mean_reused is not None else None,
            "reused_fraction": (
                round(mean_reused / mean_total, 4)
                if mean_reused is not None and mean_total
                else None
            ),
        },
        "prompt_cache": {
            "requests_observed": prompt_observations,
            "positive_hits": pos_hits,
            "negative_hits": neg_hits,
        },
    }


def compute_theoretical_max_lanes(worker_memory_reports, staged_peak_bytes, model_config, engine_config):
    single_lane_bytes = request_allowance_bytes(model_config, engine_config)
    if single_lane_bytes <= 0:
        return {"single_lane_allowance_gb": None, "per_role_max_lanes": {}, "max_lanes": None}

    per_role = {}
    for role in ("front", "back"):
        report = worker_memory_reports.get(role) or {}
        free_gb = report.get("free_gb")
        if free_gb is None:
            continue
        free_bytes = free_gb * BYTES_PER_GB
        staged_bytes = int(staged_peak_bytes.get(role, 0))
        if staged_bytes <= single_lane_bytes:
            max_lanes = int(free_bytes // single_lane_bytes)
        elif free_bytes < staged_bytes:
            max_lanes = 0
        else:
            max_lanes = 1 + int((free_bytes - staged_bytes) // single_lane_bytes)
        per_role[role] = {
            "post_load_free_gb": free_gb,
            "staged_peak_gb": round(staged_bytes / BYTES_PER_GB, 3),
            "max_lanes": max(0, max_lanes),
        }

    overall_max = min((info["max_lanes"] for info in per_role.values()), default=None)
    return {
        "single_lane_allowance_gb": round(single_lane_bytes / BYTES_PER_GB, 3),
        "per_role_max_lanes": per_role,
        "max_lanes": overall_max,
    }


TRANSFER_COUNTER_KEYS = (
    "packed_messages_sent",
    "logical_tensors_sent",
    "nccl_ops_sent",
    "packed_bytes_sent",
    "packed_messages_received",
    "logical_tensors_received",
    "nccl_ops_received",
    "packed_bytes_received",
)


def diff_transfer_stats(after_stats, before_stats=None):
    if not after_stats:
        return None
    before = before_stats or {}
    delta = {}
    for role, after_role in after_stats.items():
        if not isinstance(after_role, dict):
            continue
        before_role = before.get(role) or {}
        role_delta = {
            key: int(after_role.get(key, 0)) - int(before_role.get(key, 0))
            for key in TRANSFER_COUNTER_KEYS
        }
        role_delta["packed_gb_sent"] = round(role_delta["packed_bytes_sent"] / BYTES_PER_GB, 4)
        role_delta["packed_gb_received"] = round(role_delta["packed_bytes_received"] / BYTES_PER_GB, 4)
        delta[role] = role_delta
    return delta


def collect_warnings(latency_stats_by_mode, telemetry_sections, text_encoder_residency=None):
    warnings = []
    for mode_name, stats in (latency_stats_by_mode or {}).items():
        if not stats:
            continue
        spread = stats.get("spread_percent")
        if (stats.get("n") or 0) >= 2 and spread is not None and spread > SPREAD_WARNING_PERCENT:
            warnings.append(
                f"Single-request {mode_name} latency spread is {spread}% across {stats['n']} run(s), "
                f"above {SPREAD_WARNING_PERCENT}%."
            )

    for section_name, telemetry in telemetry_sections.items():
        if not telemetry:
            continue
        if telemetry.get("unavailable_reason"):
            warnings.append(
                f"{section_name} GPU telemetry unavailable: {telemetry['unavailable_reason']}"
            )
            continue
        for gpu_key, gpu_stats in (telemetry.get("per_gpu") or {}).items():
            clock_verdict = (gpu_stats.get("sm_clock") or {}).get("verdict")
            if clock_verdict == "below_threshold":
                warnings.append(
                    f"{section_name} {gpu_key} median SM clock "
                    f"{gpu_stats['sm_clock']['median_mhz']}MHz is below 90% threshold "
                    f"({gpu_stats['sm_clock']['warning_threshold_mhz']}MHz)."
                )
            power_info = gpu_stats.get("power_limit") or {}
            if power_info.get("verdict") == "at_limit":
                median_power = ((gpu_stats.get("metrics") or {}).get("power_w") or {}).get("median")
                warnings.append(
                    f"{section_name} {gpu_key} median power {median_power}W is at or near the "
                    f"{power_info.get('limit_watts')}W power limit."
                )
            sample_count = gpu_stats.get("sample_count", 0)
            for flag_name, flag_info in (gpu_stats.get("throttle_reasons") or {}).items():
                if flag_info.get("verdict") == "active":
                    warnings.append(
                        f"{section_name} {gpu_key} observed active {flag_name} on "
                        f"{flag_info['active_sample_count']}/{sample_count} sample(s)."
                    )

    if text_encoder_residency == "host_staged":
        warnings.append(
            "Text encoder fell back to host-staged transfers due to per-GPU VRAM headroom."
        )
    return warnings


def write_report_atomic(output_path, report):
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.tmp"
    try:
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def sample_filename(parallelism, precision, devices, media_kind="t2v"):
    if precision not in PRECISION_MODES:
        raise ValueError(f"Unsupported precision {precision!r}, expected one of {PRECISION_MODES}.")
    if media_kind not in ("t2v", "i2v"):
        raise ValueError(f"Unsupported media_kind {media_kind!r}, expected 't2v' or 'i2v'.")
    if parallelism == PARALLELISM_PIPELINE:
        short_mode = "pp"
    elif len(devices) == 1:
        short_mode = "single_gpu"
    else:
        short_mode = "dp"
    return f"sample_{short_mode}_{precision}_{media_kind}.mp4"


def _probe_with_ffprobe(ffprobe_exe, video_path):
    out = subprocess.run(
        [
            ffprobe_exe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {out.stderr.strip()}")
    payload = json.loads(out.stdout)
    streams = payload.get("streams") or []
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    duration_raw = (payload.get("format") or {}).get("duration")
    video_stream = video_streams[0] if video_streams else {}
    audio_stream = audio_streams[0] if audio_streams else {}
    return {
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name"),
        "width": video_stream.get("width"),
        "height": video_stream.get("height"),
        "duration_seconds": round(float(duration_raw), 3) if duration_raw else None,
    }


def _probe_with_ffmpeg(ffmpeg_exe, video_path):
    out = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    stderr = out.stderr
    video_codec = None
    audio_codec = None
    for stream_type, codec_name in STREAM_RE.findall(stderr):
        if stream_type == "Video" and video_codec is None:
            video_codec = codec_name
        elif stream_type == "Audio" and audio_codec is None:
            audio_codec = codec_name
    width = None
    height = None
    res_match = VIDEO_RES_RE.search(stderr)
    if res_match:
        width = int(res_match.group(1))
        height = int(res_match.group(2))
    duration_seconds = None
    match = DURATION_RE.search(stderr)
    if match:
        hours, minutes, seconds = match.groups()
        duration_seconds = round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 3)
    return {
        "has_video": video_codec is not None,
        "has_audio": audio_codec is not None,
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "width": width,
        "height": height,
        "duration_seconds": duration_seconds,
    }


def inspect_muxed_mp4(video_path):
    path = Path(video_path)
    if not path.is_file():
        raise RuntimeError(f"Expected muxed MP4 file does not exist: {path}")
    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise RuntimeError(f"Generated muxed MP4 file is empty: {path}")

    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe is not None:
        details = _probe_with_ffprobe(ffprobe_exe, path)
    else:
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe is None:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        details = _probe_with_ffmpeg(ffmpeg_exe, path)

    if not details["has_video"] or not details["has_audio"]:
        raise RuntimeError(
            f"Muxed MP4 {path} is missing a required stream: "
            f"has_video={details['has_video']}, has_audio={details['has_audio']}."
        )
    return {
        "filename": path.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / BYTES_PER_MB, 3),
        **details,
    }


def save_representative_video(source_path, destination_path):
    src = Path(source_path)
    dst = Path(destination_path)
    if not src.is_file():
        raise RuntimeError(f"Representative source MP4 is missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(f".{dst.name}.tmp")
    try:
        shutil.copy2(src, temporary)
        temporary.replace(dst)
    finally:
        if temporary.exists():
            temporary.unlink()
    return inspect_muxed_mp4(dst)


def cleanup_temp_outputs(temp_dir):
    path = Path(temp_dir)
    if path.exists():
        shutil.rmtree(path)

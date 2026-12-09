import argparse
import json
import multiprocessing
from pathlib import Path
import queue
import sys
import time
import torch

from src.config import DEFAULT_NVFP4_AUTOTUNE_CACHE, EngineConfig
from src.logging_utils import configure_script_logging, get_logger
from src.model.nvfp4 import resolve_nvfp4_backend
from src.model.nvfp4_autotune import (
    DEFAULT_NVFP4_AUTOTUNE_ANCHORS,
    check_flashinfer_metadata,
    collect_flashinfer_environment_metadata,
    device_supports_pdl,
    expand_nvfp4_autotune_anchors,
    expected_nvfp4_linear_shapes,
    find_sm120_anchor_record,
    load_and_validate_nvfp4_autotune_cache,
    save_json_atomic,
    select_nvfp4_anchor_token_counts,
    supported_nvfp4_token_counts,
    tune_nvfp4_shape_point,
)
from src.model.weights import load_model_configs

logger = get_logger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m scripts.tune_nvfp4",
        description=(
            "Autotune SM 12.0 NVFP4 SVDQuant anchors across all visible RTX PRO 6000 GPUs "
            "and expand exact FlashInfer cache keys covering 3s-20s Stage 1 and Stage 2."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Local checkpoint folder instead of downloading from Hugging Face.",
    )
    return parser.parse_args(argv)


def _missing_anchor_points(all_anchor_points, anchor_payload, *, rank, enable_pdl):
    return [
        point
        for point in all_anchor_points
        if find_sm120_anchor_record(anchor_payload, *point, rank=rank, enable_pdl=enable_pdl)[0] is None
    ]


def _tune_worker(device_idx, points, rank, backend, result_queue):
    configure_script_logging()
    device = torch.device("cuda", device_idx)
    torch.cuda.set_device(device)
    try:
        for point in points:
            m, in_features, out_features, has_bias = point
            try:
                metadata, entries, elapsed = tune_nvfp4_shape_point(
                    m,
                    in_features,
                    out_features,
                    has_bias,
                    rank=rank,
                    backend=backend,
                    device=device,
                )
                result_queue.put(
                    {
                        "kind": "point_done",
                        "device": device_idx,
                        "point": point,
                        "metadata": metadata,
                        "entries": entries,
                        "elapsed": elapsed,
                    }
                )
            except Exception as error:
                logger.exception(
                    f"GPU {device_idx} failed tuning M={m} K={in_features} N={out_features} bias={has_bias}"
                )
                result_queue.put(
                    {
                        "kind": "point_failed",
                        "device": device_idx,
                        "point": point,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
    except KeyboardInterrupt:
        return
    finally:
        result_queue.put({"kind": "worker_done", "device": device_idx})


def _assign_points_snake(points, devices):
    ordered = sorted(points, key=lambda p: (-p[0], -p[1] * p[2], p[1], p[2], p[3]))
    assignments = {dev: [] for dev in devices}
    num_devs = len(devices)
    for idx, point in enumerate(ordered):
        cycle = idx % (2 * num_devs)
        slot = cycle if cycle < num_devs else (2 * num_devs - 1 - cycle)
        assignments[devices[slot]].append(point)
    return assignments


def main(argv=None):
    configure_script_logging()
    args = parse_args(argv)

    devices = tuple(range(torch.cuda.device_count()))
    if not devices:
        raise RuntimeError("No CUDA devices visible; NVFP4 tuning requires RTX PRO 6000 GPUs.")

    engine_config = EngineConfig()
    engine_config.checkpoint_dir = args.checkpoint_dir
    rank = int(engine_config.nvfp4_svd_rank)

    backend = "cutlass-sm120"
    for dev_idx in devices:
        dev = torch.device("cuda", dev_idx)
        resolved = resolve_nvfp4_backend(dev, engine_config.nvfp4_backend, rank=rank)
        if resolved != backend:
            raise RuntimeError(
                f"scripts.tune_nvfp4 targets RTX PRO 6000 (SM 12.0 'cutlass-sm120'), "
                f"but cuda:{dev_idx} ({torch.cuda.get_device_name(dev)}) resolved to {resolved!r}."
            )
        logger.info(f"Tuning device cuda:{dev_idx}: {torch.cuda.get_device_name(dev)} ({resolved})")

    model_config, _ = load_model_configs(
        engine_config=engine_config,
        checkpoint_dir=args.checkpoint_dir or None,
    )
    primary_device = torch.device("cuda", devices[0])
    shapes = expected_nvfp4_linear_shapes(model_config, engine_config, device=primary_device)
    all_token_counts = supported_nvfp4_token_counts(model_config, engine_config)
    anchor_token_counts = select_nvfp4_anchor_token_counts(all_token_counts)

    logger.info(
        f"Duration window [{engine_config.min_seconds}s, {engine_config.max_seconds}s] at "
        f"{engine_config.generation.height}x{engine_config.generation.width}: "
        f"{len(shapes)} linear shapes x {len(all_token_counts)} exact token counts "
        f"({all_token_counts[0]}..{all_token_counts[-1]})"
    )
    logger.info(f"Selected {len(anchor_token_counts)} M anchors: {anchor_token_counts}")

    current_meta = collect_flashinfer_environment_metadata(primary_device)
    enable_pdl = device_supports_pdl(primary_device)

    anchors_path = Path(DEFAULT_NVFP4_AUTOTUNE_ANCHORS)
    output_path = Path(DEFAULT_NVFP4_AUTOTUNE_CACHE)

    if anchors_path.is_file():
        anchor_payload = json.loads(anchors_path.read_text(encoding="utf-8"))
        check_flashinfer_metadata(anchor_payload.get("_metadata"), current_meta, str(anchors_path))
    else:
        anchor_payload = {"_metadata": dict(current_meta)}

    all_anchor_points = [
        (anchor_m, in_features, out_features, has_bias)
        for anchor_m in anchor_token_counts
        for (in_features, out_features, has_bias) in shapes
    ]
    missing_points = _missing_anchor_points(
        all_anchor_points, anchor_payload, rank=rank, enable_pdl=enable_pdl
    )
    total_points = len(all_anchor_points)
    completed_count = total_points - len(missing_points)
    logger.info(
        f"Anchor status: {completed_count}/{total_points} already present in {anchors_path}, "
        f"{len(missing_points)} remaining."
    )

    failures = []
    unexpected_exits = []
    if missing_points:
        assignments = _assign_points_snake(missing_points, devices)
        ctx = multiprocessing.get_context("spawn")
        result_queue = ctx.Queue()
        processes = {}
        for dev_idx in devices:
            dev_points = assignments[dev_idx]
            if not dev_points:
                continue
            proc = ctx.Process(
                target=_tune_worker,
                args=(dev_idx, dev_points, rank, backend, result_queue),
                name=f"nvfp4-tune-gpu{dev_idx}",
            )
            proc.start()
            processes[dev_idx] = proc
            logger.info(f"Started tuning worker pid={proc.pid} on cuda:{dev_idx} ({len(dev_points)} points)")

        alive_workers = set(processes.keys())
        interrupted = False
        try:
            while alive_workers:
                try:
                    msg = result_queue.get(timeout=1.0)
                except queue.Empty:
                    for dev_idx in list(alive_workers):
                        proc = processes[dev_idx]
                        if not proc.is_alive():
                            unexpected_exits.append((dev_idx, proc.exitcode))
                            alive_workers.remove(dev_idx)
                    continue

                kind = msg.get("kind")
                if kind == "worker_done":
                    alive_workers.discard(msg["device"])
                elif kind == "point_done":
                    check_flashinfer_metadata(
                        msg["metadata"], current_meta, f"worker cuda:{msg['device']}"
                    )
                    anchor_payload.update(msg["entries"])
                    save_json_atomic(anchors_path, anchor_payload)
                    completed_count += 1
                    m, k, n, has_bias = msg["point"]
                    entry_val = next(iter(msg["entries"].values()))
                    runner_name = entry_val[0]
                    tactic = entry_val[1]
                    time_ms = (
                        entry_val[3].get("time_ms")
                        if len(entry_val) > 3 and isinstance(entry_val[3], dict)
                        else None
                    )
                    timing_note = f"{time_ms:.4f}ms" if isinstance(time_ms, (int, float)) else "tuned"
                    logger.info(
                        f"[{completed_count}/{total_points}] cuda:{msg['device']} "
                        f"M={m} K={k} N={n} bias={has_bias} -> {runner_name} tactic={tactic} "
                        f"({timing_note}) in {msg['elapsed']:.1f}s"
                    )
                elif kind == "point_failed":
                    failures.append((msg["device"], msg["point"], msg["error"]))
                    m, k, n, has_bias = msg["point"]
                    logger.error(
                        f"cuda:{msg['device']} failed M={m} K={k} N={n} bias={has_bias}: {msg['error']}"
                    )
        except KeyboardInterrupt:
            interrupted = True
            logger.warning(
                f"Interrupted by user; {completed_count}/{total_points} completed anchors are "
                f"preserved in {anchors_path}. Re-run the command to resume."
            )
            for proc in processes.values():
                if proc.is_alive():
                    proc.terminate()
        finally:
            for proc in processes.values():
                proc.join()

        if interrupted:
            return 130

    remaining_points = _missing_anchor_points(
        all_anchor_points, anchor_payload, rank=rank, enable_pdl=enable_pdl
    )
    if remaining_points or failures or unexpected_exits:
        if unexpected_exits:
            logger.error(f"Tuning workers exited unexpectedly: {unexpected_exits}")
        if failures:
            logger.error(f"{len(failures)} anchor point(s) failed during tuning.")
        if remaining_points:
            logger.error(
                f"{len(remaining_points)}/{total_points} anchor points are still missing "
                f"(first: {remaining_points[:5]})."
            )
        logger.error(
            f"Completed anchors remain saved in {anchors_path}; production cache {output_path} "
            "was not overwritten. Re-run `uv run python -m scripts.tune_nvfp4` to finish."
        )
        return 1

    expand_start = time.perf_counter()
    expanded = expand_nvfp4_autotune_anchors(
        anchor_payload,
        anchor_token_counts=anchor_token_counts,
        all_token_counts=all_token_counts,
        shapes=shapes,
        rank=rank,
        device=primary_device,
    )
    save_json_atomic(output_path, expanded)
    validation = load_and_validate_nvfp4_autotune_cache(
        output_path,
        required_shapes=shapes,
        required_token_counts=all_token_counts,
        rank=rank,
        backend=backend,
        device=primary_device,
    )
    size_kib = output_path.stat().st_size / 1024.0
    logger.info(
        f"Expanded and validated {validation['verified_pairs']} exact shape-token entries "
        f"({validation['unique_shapes']} shapes x {validation['unique_token_counts']} token counts) "
        f"from {len(anchor_token_counts)} anchors into {output_path} ({size_kib:.1f} KiB) in "
        f"{time.perf_counter() - expand_start:.2f}s."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import dataclasses
from pathlib import Path
import sys
import time
import torch

from src.config import (
    DEFAULT_NVFP4_CALIBRATION,
    ENGINE_ROOT,
    EngineConfig,
    PRECISION_BF16,
    PRECISION_NVFP4_SVDQUANT,
)
from src.device_memory import device_memory, release_device_memory
from src.logging_utils import configure_script_logging, get_logger
from src.model.attention_backend import verify_attention_backends
from src.model.common import default_float_dtype
from src.model.nvfp4 import resolve_nvfp4_backend
from src.model.nvfp4_calibration import (
    CALIBRATION_METADATA_KEYS,
    Nvfp4CalibrationCollector,
    calibration_metadata,
    check_calibration_metadata,
    load_nvfp4_calibration,
)
from src.model.weights import load_model_configs
from src.parallelism.plan import plan_full_stack
from src.parallelism.weights import load_data_replica

logger = get_logger(__name__)

# `image` names the reference photograph an image-to-video prompt starts from; text-to-video
# prompts leave it None.
CALIBRATION_SPECS = (
    {
        "label": "calib_01_t2v_3s_night_market",
        "duration_seconds": 3.0,
        "image": None,
        "prompt": (
            "A slow dolly shot glides through a rain-soaked night market, neon signs smeared into "
            "long reflections across the wet street. Steam curls up from a food stall as a vendor "
            "lifts a lid from a bubbling pot, and rain drums steadily on the canvas awning overhead."
        ),
    },
    {
        "label": "calib_02_i2v_5s_portrait_speaks",
        "duration_seconds": 5.0,
        "image": "portrait.jpg",
        "prompt": (
            "The woman in the reference portrait looks straight into the camera and speaks a short "
            "sentence in clear English: 'Good morning, it is a beautiful day.' Her lips, jaw and "
            "cheeks move naturally with the words while her head stays still, keeping her hairline, "
            "freckles, skin texture and the plain white backdrop unchanged under soft studio light."
        ),
    },
    {
        "label": "calib_03_t2v_5s_snow_fox",
        "duration_seconds": 5.0,
        "image": None,
        "prompt": (
            "A cinematic wide shot frames a red fox walking through a snowy forest at dawn, "
            "captured from a side angle as the camera tracks smoothly alongside it. A shaft of "
            "golden sunlight filters through tall pines while snow crunches underfoot."
        ),
    },
    {
        "label": "calib_04_t2v_7s_ocean_storm",
        "duration_seconds": 7.0,
        "image": None,
        "prompt": (
            "High-contrast aerial shot tracking dark ocean swells crashing against jagged basalt "
            "sea cliffs at twilight. Sea spray erupts in bright mist against slate-blue water while "
            "thunder rumbles in the distance and seabirds wheel overhead."
        ),
    },
    {
        "label": "calib_05_t2v_10s_studio_dialogue",
        "duration_seconds": 10.0,
        "image": None,
        "prompt": (
            "A woman in her early thirties with dark hair tied back wears a navy linen blazer "
            "beside an oak drafting table inside a sunlit modern architecture studio. She looks "
            "into the camera and speaks clearly: 'Every space begins with how natural light moves "
            "across the room from morning until dusk.' Close-microphone voice with subtle room tone."
        ),
    },
    {
        "label": "calib_06_i2v_12s_liftoff",
        "duration_seconds": 12.0,
        "image": "butterfly.jpg",
        "prompt": (
            "Animate the monarch-patterned butterfly from the reference frame as it flexes its "
            "legs, beats its orange-and-black wings with deliberate liftoff motion, and ascends "
            "gracefully above the wildflower cluster into the clear cerulean sky while flower stems "
            "sway gently below. Soft wingbeats, rustling petals, and warm summer air."
        ),
    },
    {
        "label": "calib_07_i2v_8s_beach_surf",
        "duration_seconds": 8.0,
        "image": "beach.jpg",
        "prompt": (
            "The ocean in the reference frame rolls in and out over the sand in a steady rhythm, "
            "foam spreading up the shore and drawing back to leave a thin sheen on the wet beach. "
            "Waves break in the middle distance beneath a pastel dusk sky with pink-lit clouds, "
            "seagulls call faintly, and the camera holds a calm, steady framing."
        ),
    },
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m scripts.calibrate_nvfp4",
        description=(
            "Collect BF16 SmoothQuant activation calibration statistics across Stage 1 and Stage 2 "
            "for NVFP4 SVDQuant deployment."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Local checkpoint folder instead of downloading from Hugging Face.",
    )
    return parser.parse_args(argv)


def _required_calibration_paths(num_blocks, layers, exclude_blocks=()):
    excluded = set(exclude_blocks)
    return [
        f"transformer_blocks.{block_idx}.{layer_name}"
        for block_idx in range(num_blocks)
        if block_idx not in excluded
        for layer_name in layers
    ]


def _check_existing_calibration(output_path, samples_path, expected_meta, required_paths, total_prompts):
    if not output_path.is_file():
        return None, 0
    existing_calib, file_meta = load_nvfp4_calibration(
        output_path,
        expected_metadata=None,
        return_metadata=True,
    )
    check_calibration_metadata(
        file_meta,
        expected_meta,
        output_path,
        keys=CALIBRATION_METADATA_KEYS + ("total_prompts",),
    )
    status = file_meta.get("status")
    if status == "complete":
        missing = sorted(set(required_paths) - set(existing_calib))
        if missing:
            raise RuntimeError(
                f"NVFP4 calibration file {output_path} is missing {len(missing)} required layer entries "
                f"(first: {missing[:5]}). Delete it and re-run `uv run python -m scripts.calibrate_nvfp4`."
            )
        return existing_calib, total_prompts
    if status == "partial":
        completed = int(file_meta.get("completed_prompts", "0"))
        saved_total = int(file_meta.get("total_prompts", str(total_prompts)))
        if saved_total != total_prompts or not 0 <= completed < total_prompts:
            raise RuntimeError(
                f"Partial calibration file {output_path} has incompatible prompt counts "
                f"({completed}/{saved_total} vs expected {total_prompts}). Delete it to restart."
            )
        if not samples_path.is_file():
            raise RuntimeError(
                f"Partial calibration file {output_path} is missing its sample reservoir "
                f"{samples_path}. Delete {output_path} to restart calibration cleanly."
            )
        return existing_calib, completed
    raise RuntimeError(
        f"Existing calibration file {output_path} has unrecognized status {status!r}. "
        "Delete it to regenerate calibration."
    )


def main(argv=None):
    configure_script_logging()
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("NVFP4 calibration requires a CUDA Blackwell GPU, but CUDA is unavailable.")

    nvfp4_config = EngineConfig()
    nvfp4_config.checkpoint_dir = args.checkpoint_dir
    nvfp4_config.precision = PRECISION_NVFP4_SVDQUANT

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    backend = resolve_nvfp4_backend(
        device, nvfp4_config.nvfp4_backend, rank=nvfp4_config.nvfp4_svd_rank
    )
    logger.info(
        f"Calibration target device: {device} ({torch.cuda.get_device_name(device)}, "
        f"resolved NVFP4 backend={backend!r})"
    )

    reference_images = {}
    for spec in CALIBRATION_SPECS:
        name = spec["image"]
        if name is None or name in reference_images:
            continue
        path = ENGINE_ROOT / "reference_images" / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Reference image for I2V calibration prompt {spec['label']!r} is missing: {path}"
            )
        reference_images[name] = str(path)
    logger.info(
        "Using reference images for I2V calibration prompts: "
        + ", ".join(sorted(reference_images.values()))
    )

    # Separate BF16 execution config used to sample unquantized activations from NVFP4 metadata config.
    bf16_config = EngineConfig()
    bf16_config.checkpoint_dir = args.checkpoint_dir
    bf16_config.precision = PRECISION_BF16
    bf16_config.compile_blocks = False
    # Keep attention projections unfused during BF16 forward passes so each projection records its own stats.
    bf16_config.fuse_qkv = False
    # Sample every Stage-1 denoising step across all 48 blocks without residual-cache skipping.
    bf16_config.cache.warmup_steps = bf16_config.generation.num_inference_steps

    model_config, checkpoint_dir = load_model_configs(
        engine_config=bf16_config,
        checkpoint_dir=args.checkpoint_dir or None,
    )
    total_prompts = len(CALIBRATION_SPECS)
    expected_complete_meta = calibration_metadata(
        model_config,
        nvfp4_config,
        status="complete",
        completed_prompts=total_prompts,
        total_prompts=total_prompts,
    )
    required_paths = _required_calibration_paths(
        model_config.transformer.num_layers,
        nvfp4_config.nvfp4_layers,
        exclude_blocks=nvfp4_config.nvfp4_fp8_boundary_blocks,
    )
    output_path = Path(DEFAULT_NVFP4_CALIBRATION)
    samples_path = output_path.with_suffix(".samples.safetensors")

    prior_calibration, start_index = _check_existing_calibration(
        output_path, samples_path, expected_complete_meta, required_paths, total_prompts
    )
    if start_index == total_prompts:
        logger.info(
            f"Complete, validated NVFP4 calibration already exists at {output_path} "
            f"({len(required_paths)} layers)."
        )
        return 0
    if prior_calibration is not None:
        logger.info(
            f"Resuming partial calibration from {output_path} at prompt "
            f"{start_index + 1}/{total_prompts}."
        )

    verification = verify_attention_backends(device)
    logger.info(
        f"Attention check on {device}: {verification['kernel']} {verification['version']}"
    )

    plan = plan_full_stack(
        model_config.transformer.num_layers, bf16_config.generation, bf16_config.cache
    )
    replica = None
    collector = None
    started_all = time.perf_counter()
    try:
        with default_float_dtype(torch.bfloat16):
            replica = load_data_replica(
                model_config,
                checkpoint_dir,
                bf16_config,
                plan,
                device,
                torch.bfloat16,
                keep_text_encoder_on_gpu=False,
            )
        collector = Nvfp4CalibrationCollector(
            replica.transformer,
            nvfp4_config.nvfp4_layers,
            exclude_blocks=nvfp4_config.nvfp4_fp8_boundary_blocks,
        )
        if prior_calibration is not None:
            collector.seed(prior_calibration)
            collector.load_samples(samples_path)

        for idx in range(start_index, total_prompts):
            spec = CALIBRATION_SPECS[idx]
            settings = dataclasses.replace(
                bf16_config.generation,
                prompt=spec["prompt"],
                duration_seconds=float(spec["duration_seconds"]),
                image_path=reference_images.get(spec["image"], ""),
                seed=idx,
            )
            prompt_start = time.perf_counter()
            logger.info(
                f"[{idx + 1}/{total_prompts}] Calibrating {spec['label']} "
                f"({settings.duration_seconds:.1f}s, {'I2V' if settings.image_path else 'T2V'})..."
            )
            state = None
            with torch.no_grad():
                collector.set_stage("stage1")
                state = replica.prepare(idx + 1, settings)
                done = False
                while not done:
                    done = replica.run_step(state)
                replica.begin_refinement(state)
                collector.set_stage("stage2")
                done = False
                while not done:
                    done = replica.run_step(state)
            del state
            release_device_memory(device)

            completed = idx + 1
            status = "complete" if completed == total_prompts else "partial"
            meta = calibration_metadata(
                model_config,
                nvfp4_config,
                status=status,
                completed_prompts=completed,
                total_prompts=total_prompts,
            )
            if completed < total_prompts:
                collector.save(output_path, metadata=meta)
                collector.save_samples(samples_path)
            else:
                search_start = time.perf_counter()
                collector.finalize_optimal_parameters(
                    replica.transformer,
                    stage2_lora_strength=nvfp4_config.generation.stage2_lora_strength,
                    rank=nvfp4_config.nvfp4_svd_rank,
                    fuse_qkv=nvfp4_config.fuse_qkv,
                )
                logger.info(
                    f"Searched MSE-optimal SmoothQuant alphas and activation clip ratios in "
                    f"{time.perf_counter() - search_start:.1f}s."
                )
                collector.save(output_path, metadata=meta)
                samples_path.unlink(missing_ok=True)
            mem = device_memory(device)
            logger.info(
                f"[{completed}/{total_prompts}] Saved {status} calibration to {output_path} "
                f"in {time.perf_counter() - prompt_start:.1f}s "
                f"(GPU free {mem.get('free_gb')} GB)"
            )
    finally:
        if collector is not None:
            collector.close()
        if replica is not None and replica.text_encoder_stager is not None:
            replica.text_encoder_stager.close()

    verified, verified_meta = load_nvfp4_calibration(
        output_path,
        expected_metadata=expected_complete_meta,
        required_paths=required_paths,
        return_metadata=True,
    )
    s1_max_amax = max(stages["stage1"][1] for stages in verified.values())
    s2_max_amax = max(stages["stage2"][1] for stages in verified.values())
    s1_ratios = sorted(stages["stage1"][2] for stages in verified.values())
    s2_ratios = sorted(stages["stage2"][2] for stages in verified.values())
    s1_alphas = sorted(stages["stage1"][3] for stages in verified.values())
    s2_alphas = sorted(stages["stage2"][3] for stages in verified.values())
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(
        f"Calibration complete in {time.perf_counter() - started_all:.1f}s: {output_path} "
        f"({size_mb:.2f} MiB, {len(verified)} layers, status={verified_meta.get('status')}, "
        f"stage1 max amax={s1_max_amax:.2f}, stage2 max amax={s2_max_amax:.2f}, "
        f"clip ratios s1=[{s1_ratios[0]:.2f}, med={s1_ratios[len(s1_ratios) // 2]:.2f}, {s1_ratios[-1]:.2f}], "
        f"s2=[{s2_ratios[0]:.2f}, med={s2_ratios[len(s2_ratios) // 2]:.2f}, {s2_ratios[-1]:.2f}], "
        f"smooth alpha s1=[{s1_alphas[0]:.2f}, med={s1_alphas[len(s1_alphas) // 2]:.2f}, {s1_alphas[-1]:.2f}], "
        f"s2=[{s2_alphas[0]:.2f}, med={s2_alphas[len(s2_alphas) // 2]:.2f}, {s2_alphas[-1]:.2f}])."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

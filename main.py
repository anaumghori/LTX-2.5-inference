"""Command-line entry point for the engine.

Usage: python -m main [arguments]

Request (describing a request replaces the built-in demo pair; --prompt and
--duration-seconds must be passed together):
  --prompt TEXT             What to generate.
  --duration-seconds FLOAT  Length of each generated clip, in seconds.
  --image-path PATH         Optional reference image for image-to-video.
  --repeat INT              Counted runs of the described request (default: 1).
  --warmup INT              Uncached runs before the counted ones (default: 0).

Engine (defaults come from EngineConfig):
  --parallelism {data,pipeline}  Replicas vs. transformer split across two GPUs (default: data).
  --devices IDS             Comma-separated GPU indices, e.g. '0,1'.
  --height INT              Frame height in pixels.
  --width INT               Frame width in pixels.
  --steps INT               Coarse-stage denoising steps.
  --lane-count INT          Requests an in-flight pipeline-parallel run holds.
  --front-device INT        Pipeline mode only: GPU running the leading blocks.
  --back-device INT         Pipeline mode only: GPU running the trailing blocks.
  --precision {nvfp4_svdquant,fp8,bf16}  Transformer linear precision (default: nvfp4_svdquant).
  --checkpoint-dir PATH     Local checkpoint folder instead of downloading it.
  --results-dir PATH        Output folder for clips; empty uses the engine default.

-h, --help                  Show this help and exit.
"""

import argparse
import math

from src.config import (
    EngineConfig,
    PARALLELISM_DATA,
    PARALLELISM_MODES,
    PARALLELISM_PIPELINE,
    PRECISION_MODES,
)
from src.engine import Engine, GenerationRequest
from src.logging_utils import get_logger

DEMO_REQUESTS = (
    GenerationRequest(
        prompt=(
            "A cinematic wide shot frames a red fox walking through a snowy forest at dawn, "
            "captured from a side angle as the camera tracks smoothly alongside it. Initially the fox "
            "steps into a shaft of pale golden light filtering through tall pines, its breath visible "
            "in the cold air and snow crunching underfoot with each deliberate step. A moment later a "
            "gust stirs loose snow from the branches, sparkling as it falls, while distant crows call "
            "and wind moves softly through the needles. Simultaneously the fox pauses, ears turning "
            "toward a faint rustling, then continues forward with fluid motion. Warm cinematic lighting, "
            "richly saturated film-grade color, crisp high-resolution detail in fur and snow texture."
        ),
        duration_seconds=5.0,
    ),
    GenerationRequest(
        prompt=(
            "A slow dolly shot glides through a rain-soaked night market, neon signs smeared into long "
            "reflections across the wet street. Steam curls up from a food stall as a vendor lifts a lid "
            "from a bubbling pot, and rain drums steadily on the canvas awning overhead. A bicycle rolls "
            "past with a soft bell ringing, distant traffic hums, and the camera settles on a bowl set "
            "down on the counter. Shallow depth of field, saturated neon color, crisp detail in the rain."
        ),
        duration_seconds=3.0,
    ),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m main",
        description=(
            "Generate clips with the engine. Data parallelism is the default; pass "
            "--parallelism pipeline to split the transformer across two GPUs instead. "
            "With no request flags this runs the built-in demo pair; describing a request runs "
            "that one instead, repeated, all at the same shape."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    described = parser.add_argument_group(
        "request", "Describing a request replaces the demo pair."
    )
    described.add_argument("--prompt", default=None, help="What to generate.")
    described.add_argument(
        "--duration-seconds", type=float, default=None, help="Length of each generated clip."
    )
    described.add_argument(
        "--image-path", default="", help="Optional reference image path for image-to-video generation."
    )
    described.add_argument(
        "--repeat", type=int, default=1, help="Runs of that request to count as output."
    )
    described.add_argument(
        "--warmup",
        type=int,
        default=0,
        help=(
            "Runs of the same request before the counted ones. They build the compiled graphs and "
            "the allocator's blocks, which is what keeps compilation out of a timed repeat."
        ),
    )
    engine = parser.add_argument_group("engine", "Override the engine's settings for this run.")
    engine.add_argument(
        "--parallelism",
        choices=PARALLELISM_MODES,
        default=PARALLELISM_DATA,
        help="Execution mode: 'data' (default) runs independent replicas, 'pipeline' splits blocks across two GPUs.",
    )
    engine.add_argument(
        "--devices",
        default=None,
        help="Comma-separated CUDA device indices (e.g. '0,1').",
    )
    engine.add_argument("--height", type=int, default=None, help="Frame height in pixels.")
    engine.add_argument("--width", type=int, default=None, help="Frame width in pixels.")
    engine.add_argument(
        "--steps", type=int, default=None, help="Coarse-stage denoising steps."
    )
    engine.add_argument(
        "--lane-count", type=int, default=None, help="Requests a pipeline-parallel run holds at once."
    )
    engine.add_argument(
        "--front-device", type=int, default=None, help="Pipeline mode only: GPU running the leading blocks."
    )
    engine.add_argument(
        "--back-device", type=int, default=None, help="Pipeline mode only: GPU running the trailing blocks."
    )
    engine.add_argument(
        "--precision",
        choices=PRECISION_MODES,
        default=None,
        help="Transformer linear precision ('nvfp4_svdquant' default, 'fp8', or 'bf16').",
    )
    engine.add_argument(
        "--checkpoint-dir", default="", help="Local checkpoint folder instead of downloading it."
    )
    engine.add_argument(
        "--results-dir", default="", help="Where the clips are written; empty means the engine's default."
    )
    args = parser.parse_args(argv)
    _check_args(parser, args)
    return args


def _check_args(parser, args):
    """Reject flag combinations that would otherwise run something other than what was asked."""
    has_prompt = args.prompt is not None
    has_duration = args.duration_seconds is not None
    if has_prompt != has_duration:
        parser.error("--prompt and --duration-seconds go together: a clip needs both.")
    if has_duration:
        defaults = EngineConfig()
        if not math.isfinite(args.duration_seconds) or not (
            defaults.min_seconds <= args.duration_seconds <= defaults.max_seconds
        ):
            parser.error(
                f"--duration-seconds must be within [{defaults.min_seconds:g}, {defaults.max_seconds:g}], "
                f"got {args.duration_seconds!r}."
            )
    if args.image_path and not has_prompt:
        parser.error("--image-path requires --prompt and --duration-seconds.")
    if not has_prompt and (args.repeat != 1 or args.warmup != 0):
        parser.error(
            "--repeat and --warmup count runs of a described request, so they need --prompt and "
            "--duration-seconds; the demo pair is fixed at two runs."
        )
    if args.repeat < 1:
        parser.error("--repeat has to be at least 1, or the run produces nothing.")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative.")
    parsed_devices = None
    if args.devices is not None:
        parts = [part.strip() for part in args.devices.split(",") if part.strip()]
        if not parts:
            parser.error("--devices cannot be empty.")
        try:
            parsed_devices = tuple(int(part) for part in parts)
        except ValueError:
            parser.error(f"--devices must be comma-separated integers, got {args.devices!r}.")
        if any(device < 0 for device in parsed_devices) or len(set(parsed_devices)) != len(parsed_devices):
            parser.error(f"--devices must list unique non-negative GPU indices, got {parsed_devices}.")
        if args.parallelism == PARALLELISM_PIPELINE and len(parsed_devices) != 2:
            parser.error(f"--parallelism pipeline requires 2 devices, got {parsed_devices}.")
    args.parsed_devices = parsed_devices
    if args.parallelism == PARALLELISM_DATA and (
        args.front_device is not None or args.back_device is not None or args.lane_count is not None
    ):
        parser.error("--front-device, --back-device, and --lane-count apply only to --parallelism pipeline.")
    if parsed_devices is not None and (args.front_device is not None or args.back_device is not None):
        parser.error("--devices cannot be combined with --front-device or --back-device.")


def build_requests(args):
    """The requests to run, in order: the warmup repeats, then the counted ones."""
    if args.prompt is None:
        return DEMO_REQUESTS
    request = GenerationRequest(
        prompt=args.prompt,
        duration_seconds=args.duration_seconds,
        image_path=args.image_path,
    )
    return tuple(request for _ in range(args.warmup + args.repeat))


def build_config(args):
    """The engine settings for this run, with defaults preserved where no flag was given."""
    config = EngineConfig()
    config.parallelism_mode = args.parallelism
    if args.parsed_devices is not None:
        config.devices = args.parsed_devices
    if args.height is not None:
        config.generation.height = args.height
    if args.width is not None:
        config.generation.width = args.width
    if args.steps is not None:
        config.generation.num_inference_steps = args.steps
    if args.front_device is not None:
        config.front_device = args.front_device
    if args.back_device is not None:
        config.back_device = args.back_device
    if args.lane_count is not None:
        config.lane_count = args.lane_count
    if args.precision is not None:
        config.precision = args.precision
    config.checkpoint_dir = args.checkpoint_dir
    config.results_dir = args.results_dir
    return config


def main(argv=None):
    args = parse_args(argv)
    requests = build_requests(args)
    warmup = requests[:args.warmup]
    measured = requests[args.warmup:]
    engine = Engine(build_config(args))
    if engine.parallelism_mode == PARALLELISM_DATA and 0 < args.warmup < len(engine.device_plan.devices):
        get_logger("src").warning(
            f"--warmup {args.warmup} is smaller than {len(engine.device_plan.devices)} data replicas, "
            "so some replicas will still compile graphs during the measured run."
        )
    try:
        results = []
        if warmup:
            results.extend(engine.generate(warmup))
        if measured:
            results.extend(engine.generate(measured))
    finally:
        engine.close()
    for result in results:
        print(f"request {result.request_id}: {result.video_path}")


if __name__ == "__main__":
    main()

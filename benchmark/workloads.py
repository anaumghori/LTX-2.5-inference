"""Canonical workload definitions and configuration matrix for engine benchmarks."""

import dataclasses
from pathlib import Path
from typing import Optional

from src.config import (
    ENGINE_ROOT,
    PARALLELISM_DATA,
    PARALLELISM_PIPELINE,
    PRECISION_BF16,
    PRECISION_FP8,
    PRECISION_NVFP4_SVDQUANT,
)
from src.engine.request import GenerationRequest

FIXED_DURATION_SECONDS = 12.0
FIXED_HEIGHT = 512
FIXED_WIDTH = 768
FIXED_STEPS = 30
FIXED_SEED = 0

DEFAULT_WARMUP_REQUESTS = 2
DEFAULT_LATENCY_REQUESTS = 2
DEFAULT_THROUGHPUT_REQUESTS = 6

MODE_T2V = "text_to_video"
MODE_I2V = "image_to_video"

REFERENCE_IMAGE_DIR = ENGINE_ROOT / "reference_images"
IMAGE_BALLERINA = str(REFERENCE_IMAGE_DIR / "ballerina.jpg")
IMAGE_CAT = str(REFERENCE_IMAGE_DIR / "cat.jpg")
IMAGE_DOG_ROBOT = str(REFERENCE_IMAGE_DIR / "dog_robot.jpg")
IMAGE_TRAIN = str(REFERENCE_IMAGE_DIR / "train.jpg")

PROMPTS = {
    "train_station": (
        "A slow dolly shot moves through an empty glass-roofed train station at dawn. Long shafts "
        "of pale morning light fall across the polished stone floor while paper cups and a suitcase "
        "sit on a wooden bench. Behind the departure board, a distant announcement echoes softly. "
        "Ambient station room tone, faint footsteps in the far concourse, and a quiet electrical hum."
    ),
    "ballerina": (
        "Make the ballerina gracefully spin around in a beautiful, fluid ballet movement while "
        "maintaining her elegant posture. Add soft, classical ballet music playing in the background "
        "to create a graceful and artistic atmosphere."
    ),
    "ballerina_warmup": (
        "Make the ballerina rise gracefully onto pointe and hold a slow, poised arabesque on stage "
        "as soft spotlight beams catch her tutu. Gentle solo piano rehearsal music plays softly in "
        "the background."
    ),
    "chef_pancake": (
        "A chef standing in a professional kitchen flips a pancake in a hot frying pan, catching it perfectly. "
        "As the pancake lands back in the pan, he looks toward the camera and confidently says, "
        "'And that's how you flip a pancake!' Realistic cooking sounds, sizzling butter, the pancake "
        "briefly whooshing through the air, and clear natural male dialogue."
    ),
    "dog_robot": (
        "Make this robotic dog walk forward naturally, moving all four legs in a realistic "
        "synchronized motion. Keep its original appearance and the surrounding environment "
        "unchanged. Add mechanical motor sounds and footsteps."
    ),
    "red_fox": (
        "A cinematic wide shot frames a red fox walking through a snowy forest at dawn, captured "
        "from a side angle as the camera tracks smoothly alongside it. Pale golden light filters "
        "through tall pines, its breath visible in the cold air with snow crunching underfoot "
        "and soft wind moving through the pine needles."
    ),
    "train": (
        "In this image, make the high-speed train move forward along the railway tracks and gradually "
        "accelerate as it departs from the station. Audio: Realistic train engine rumbling, wheels "
        "rolling over the tracks, and subtle railway station ambience."
    ),
    "architecture_studio": (
        "A woman in her early thirties with dark hair tied back wears a navy linen blazer beside "
        "an oak drafting table inside a sunlit modern architecture studio. Soft morning sunlight "
        "streams through tall industrial windows onto rolled blueprints and warm concrete walls. "
        "She looks into the camera and speaks calmly in English with natural lip movement: "
        "'Every space begins with how natural light moves across the room from morning until dusk.' "
        "Close-microphone female voice with subtle wooden studio room tone."
    ),
    "cat": (
        "In this image, make the cat look directly at the camera, open its mouth, and meow twice with "
        "natural facial and mouth movements. Audio: Realistic synchronized cat meows with soft birds "
        "chirping and gentle outdoor ambience."
    ),
    "night_market": (
        "A slow tracking shot glides through a rain-soaked night market, neon signs reflected across "
        "wet pavement. Steam rises from a street food stall as a cook lifts a heavy metal lid from "
        "a simmering pot while rain drums steadily on the canvas awning overhead. A bicycle rolls "
        "past with a soft bell ringing and distant city traffic murmurs."
    ),
}


@dataclasses.dataclass(frozen=True)
class WorkloadItem:
    label: str
    mode: str
    requested_duration_seconds: Optional[float]
    prompt: str
    image_path: str = ""

    def to_request(self):
        return GenerationRequest(
            prompt=self.prompt,
            duration_seconds=self.requested_duration_seconds,
            image_path=self.image_path,
        )


@dataclasses.dataclass(frozen=True)
class BenchmarkConfigSpec:
    suite_name: str
    parallelism: str
    precision: str
    devices: tuple
    lane_count: Optional[int]


WARMUP_WORKLOADS = (
    WorkloadItem("warmup_t2v_12s", MODE_T2V, FIXED_DURATION_SECONDS, PROMPTS["train_station"]),
    WorkloadItem(
        "warmup_i2v_12s", MODE_I2V, FIXED_DURATION_SECONDS, PROMPTS["ballerina_warmup"], IMAGE_BALLERINA
    ),
)

LATENCY_WORKLOADS = (
    WorkloadItem("latency_t2v_12s", MODE_T2V, FIXED_DURATION_SECONDS, PROMPTS["architecture_studio"]),
    WorkloadItem(
        "latency_i2v_12s", MODE_I2V, FIXED_DURATION_SECONDS, PROMPTS["dog_robot"], IMAGE_DOG_ROBOT
    ),
)

THROUGHPUT_WORKLOADS = (
    WorkloadItem("mixed_i2v_15s", MODE_I2V, 15.0, PROMPTS["cat"], IMAGE_CAT),
    WorkloadItem("mixed_t2v_10s", MODE_T2V, 10.0, PROMPTS["night_market"]),
    WorkloadItem("mixed_i2v_8s", MODE_I2V, 8.0, PROMPTS["train"], IMAGE_TRAIN),
    WorkloadItem("mixed_t2v_auto", MODE_T2V, None, PROMPTS["chef_pancake"]),
    WorkloadItem("mixed_i2v_6s", MODE_I2V, 6.0, PROMPTS["ballerina"], IMAGE_BALLERINA),
    WorkloadItem("mixed_t2v_3s", MODE_T2V, 3.0, PROMPTS["red_fox"]),
)

REFERENCE_IMAGES = tuple(
    dict.fromkeys(
        item.image_path
        for item in (*WARMUP_WORKLOADS, *LATENCY_WORKLOADS, *THROUGHPUT_WORKLOADS)
        if item.image_path
    )
)


def require_reference_images():
    missing = [path for path in REFERENCE_IMAGES if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required benchmark reference image(s): " + ", ".join(missing)
        )


def _build_from_catalog(catalog, count):
    items = []
    for index in range(count):
        template = catalog[index % len(catalog)]
        if index < len(catalog):
            items.append(template)
        else:
            items.append(dataclasses.replace(template, label=f"{template.label}_{index + 1}"))
    return items


def build_warmup_requests(count):
    return _build_from_catalog(WARMUP_WORKLOADS, count)


def build_latency_requests(count):
    return _build_from_catalog(LATENCY_WORKLOADS, count)


def build_throughput_requests(count):
    return _build_from_catalog(THROUGHPUT_WORKLOADS, count)


def resolve_suite_name(parallelism, devices):
    if parallelism == PARALLELISM_PIPELINE:
        return "pipeline_parallel"
    if len(devices) == 1:
        return "single_gpu"
    return "data_parallel"


def canonical_matrix_configs(available_devices):
    if len(available_devices) < 2:
        raise RuntimeError(
            f"Default benchmark mode requires at least 2 CUDA devices, found {len(available_devices)}. "
            "Run single-GPU BF16 individually with `--parallelism data --precision bf16 --devices 0`."
        )
    pair = tuple(available_devices[:2])
    first = (pair[0],)
    return (
        BenchmarkConfigSpec("single_gpu", PARALLELISM_DATA, PRECISION_BF16, first, None),
        BenchmarkConfigSpec("data_parallel", PARALLELISM_DATA, PRECISION_BF16, pair, None),
        BenchmarkConfigSpec("data_parallel", PARALLELISM_DATA, PRECISION_FP8, pair, None),
        BenchmarkConfigSpec(
            "data_parallel", PARALLELISM_DATA, PRECISION_NVFP4_SVDQUANT, pair, None
        ),
        BenchmarkConfigSpec("pipeline_parallel", PARALLELISM_PIPELINE, PRECISION_BF16, pair, 2),
        BenchmarkConfigSpec("pipeline_parallel", PARALLELISM_PIPELINE, PRECISION_FP8, pair, 2),
        BenchmarkConfigSpec(
            "pipeline_parallel", PARALLELISM_PIPELINE, PRECISION_NVFP4_SVDQUANT, pair, 2
        ),
    )

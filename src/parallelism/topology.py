import dataclasses
from typing import Optional
import torch

from src.config import (
    PARALLELISM_DATA,
    PARALLELISM_PIPELINE,
    validate_parallelism_mode,
)
from src.model.pipeline import LatentGeometry

# What the pipeline-only settings default to when the caller leaves them unset. They are unset in
# the config rather than pre-filled so data-parallel configs can tell "not applicable" from "set".
DEFAULT_FRONT_DEVICE = 0
DEFAULT_BACK_DEVICE = 1
DEFAULT_LANE_COUNT = 2


@dataclasses.dataclass(frozen=True)
class DevicePlan:
    mode: str
    devices: tuple
    worker_roles: tuple
    lane_count: Optional[int] = None

    def describe(self):
        mapping = ", ".join(f"{role}->cuda:{dev}" for role, dev in zip(self.worker_roles, self.devices))
        return f"{self.mode} ({mapping})"


def _reject_pipeline_only_settings(engine_config):
    """Refuse settings that describe a pipeline split in a mode that has no pipeline."""
    problems = []
    halves = [
        f"{name}={value}"
        for name, value in (
            ("front_device", engine_config.front_device),
            ("back_device", engine_config.back_device),
        )
        if value is not None
    ]
    if halves:
        problems.append(
            f"front_device and back_device ({', '.join(halves)}) name the two halves of a pipeline "
            "split, but data parallelism runs a whole replica per device and has no halves"
        )
    if engine_config.lane_count is not None:
        problems.append(
            f"lane_count={engine_config.lane_count} counts requests in flight inside a pipeline, "
            "but data parallelism runs one request per replica, so its concurrency is the number "
            "of devices"
        )
    if problems:
        raise ValueError(
            "Data parallelism does not accept these settings: "
            + "; ".join(problems)
            + ". Choose the replicas with `devices` (for example devices=(0, 1)) and leave "
            "front_device, back_device and lane_count unset."
        )


def plan_devices(engine_config):
    mode = validate_parallelism_mode(engine_config.parallelism_mode)
    available = torch.cuda.device_count()
    if mode == PARALLELISM_PIPELINE:
        if engine_config.devices is not None:
            if engine_config.front_device is not None or engine_config.back_device is not None:
                raise ValueError("devices cannot be combined with front_device or back_device.")
            devices = tuple(int(device) for device in engine_config.devices)
            if len(devices) != 2 or devices[0] == devices[1]:
                raise ValueError(
                    f"Pipeline parallelism requires exactly 2 distinct CUDA devices, got {devices}."
                )
        else:
            devices = (
                DEFAULT_FRONT_DEVICE
                if engine_config.front_device is None
                else int(engine_config.front_device),
                DEFAULT_BACK_DEVICE
                if engine_config.back_device is None
                else int(engine_config.back_device),
            )
            if devices[0] == devices[1]:
                raise ValueError(
                    f"The two halves need different devices but both were set to {devices[0]}; "
                    "set front_device and back_device in the engine configuration."
                )
        lane_count = (
            DEFAULT_LANE_COUNT if engine_config.lane_count is None else int(engine_config.lane_count)
        )
        if lane_count < 1:
            raise ValueError(f"lane_count must be positive, got {lane_count}.")
        if available < 2:
            raise RuntimeError(
                f"Pipeline parallelism needs two CUDA devices but this machine reports {available}."
            )
        for index in devices:
            if not 0 <= index < available:
                raise RuntimeError(
                    f"Device {index} was requested but only {available} CUDA devices are visible."
                )
        return DevicePlan(
            mode=mode,
            devices=devices,
            worker_roles=("front", "back"),
            lane_count=lane_count,
        )

    _reject_pipeline_only_settings(engine_config)
    if available < 1:
        raise RuntimeError(
            "Data parallelism needs at least one CUDA device, but this machine reports 0."
        )
    if engine_config.devices is not None:
        devices = tuple(int(device) for device in engine_config.devices)
        if not devices or len(set(devices)) != len(devices):
            raise ValueError(
                f"Data parallelism requires at least one unique CUDA device index, got {devices}."
            )
        for index in devices:
            if not 0 <= index < available:
                raise RuntimeError(
                    f"Device {index} was requested but only {available} CUDA devices are visible."
                )
    else:
        devices = tuple(range(available))
    return DevicePlan(
        mode=mode,
        devices=devices,
        worker_roles=tuple(f"replica-{index}" for index in range(len(devices))),
    )


def request_allowance_bytes(model_config, engine_config):
    geometry = LatentGeometry.from_configs(model_config, engine_config)
    grid = geometry.video_grid_for(
        geometry.resolve_frames(engine_config.max_seconds),
        engine_config.generation.height,
        engine_config.generation.width,
    ).refined()
    width = (
        model_config.transformer.num_attention_heads
        * model_config.transformer.attention_head_dim
    )
    # Rough per-request activation allowance: refined video tokens * hidden width * 4 bytes (fp32/grad headroom) * 2 streams.
    return int(grid.tokens * width * 4 * 2 * engine_config.lane_memory_multiple)

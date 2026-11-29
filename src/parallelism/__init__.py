"""GPU topology, partitioning, offloading, and strategy runtimes for pipeline and data parallelism."""

from src.parallelism.data_replica import DataReplica, ReplicaState
from src.parallelism.offload import PinnedModuleStager, SharedModuleSlabs
from src.parallelism.pipeline_back import BackHalf, BackLane
from src.parallelism.pipeline_front import FrontHalf, FrontLane
from src.parallelism.plan import (
    FullStackPlan,
    PassPlan,
    PipelineSplit,
    plan_full_stack,
    plan_split,
    stage2_settings,
    step_passes,
    stg_pass_after_decision,
    uses_text_guidance,
)
from src.parallelism.runtime import DecodePayload, ExecutionRuntime, ExecutionState, PreparedPrompts
from src.parallelism.topology import DevicePlan, plan_devices, request_allowance_bytes
from src.parallelism.weights import (
    load_back_half,
    load_data_replica,
    load_front_half,
    load_shared_text_encoder_slabs,
)

__all__ = [
    "BackHalf",
    "BackLane",
    "DataReplica",
    "DecodePayload",
    "DevicePlan",
    "ExecutionRuntime",
    "ExecutionState",
    "FrontHalf",
    "FrontLane",
    "FullStackPlan",
    "PassPlan",
    "PinnedModuleStager",
    "PipelineSplit",
    "PreparedPrompts",
    "ReplicaState",
    "SharedModuleSlabs",
    "load_back_half",
    "load_data_replica",
    "load_front_half",
    "load_shared_text_encoder_slabs",
    "plan_devices",
    "plan_full_stack",
    "plan_split",
    "request_allowance_bytes",
    "stage2_settings",
    "step_passes",
    "stg_pass_after_decision",
    "uses_text_guidance",
]

import copy
from pathlib import Path

from src.config import PARALLELISM_PIPELINE
from src.engine.coordinator import DataCoordinator, PipelineCoordinator
from src.logging_utils import get_logger
from src.model.weights import load_model_configs
from src.parallelism.topology import plan_devices

logger = get_logger(__name__)


class Engine:
    """User-facing inference engine supporting explicit pipeline or data parallelism."""

    def __init__(self, engine_config):
        if engine_config is None:
            raise ValueError(
                "Engine requires an EngineConfig with parallelism_mode explicitly set to 'pipeline' or 'data'."
            )
        self.engine_config = copy.deepcopy(engine_config)
        self.device_plan = plan_devices(self.engine_config)
        self.parallelism_mode = self.device_plan.mode
        if self.parallelism_mode == PARALLELISM_PIPELINE:
            # The plan resolves an unset lane count; every worker reads it from the engine config.
            self.engine_config.lane_count = self.device_plan.lane_count
        self.results_dir = Path(
            self.engine_config.results_dir or Path(__file__).resolve().parents[2] / "results"
        )
        self.model_config, self.checkpoint_dir = load_model_configs(
            engine_config=self.engine_config,
            checkpoint_dir=self.engine_config.checkpoint_dir or None,
        )
        logger.info(f"Checkpoint: {self.checkpoint_dir}")
        logger.info(f"Parallelism strategy: {self.device_plan.describe()}")
        coordinator_cls = (
            PipelineCoordinator
            if self.parallelism_mode == PARALLELISM_PIPELINE
            else DataCoordinator
        )
        self._coordinator = coordinator_cls(
            self.engine_config,
            self.model_config,
            self.checkpoint_dir,
            self.results_dir,
            self.device_plan,
        )

    def submit(self, request):
        return self._coordinator.submit(request)

    def generate(self, requests):
        return self._coordinator.generate(requests)

    def close(self):
        self._coordinator.close()

    def memory_reports(self):
        return self._coordinator.memory_reports()

    def request_metrics(self, request_id=None):
        if request_id is None:
            return self._coordinator.all_request_metrics()
        return self._coordinator.request_metrics(request_id)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

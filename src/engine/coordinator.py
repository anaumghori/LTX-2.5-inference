import collections
from concurrent.futures import Future, InvalidStateError
from dataclasses import asdict, dataclass, field, replace
import multiprocessing
import multiprocessing.connection
import os
from pathlib import Path
import socket
import threading
import time
import uuid
import torch

from src.config import RESIDENT_TEXT_ENCODER_MIN_VRAM_GB
from src.device_memory import BYTES_PER_GB
from src.engine.data_worker import DataWorkerConfig, data_worker_main
from src.engine.pipeline_worker import PipelineWorkerConfig, pipeline_worker_main
from src.engine.request import GenerationRequest, GenerationResult
from src.engine.worker_utils import WakeSignal
from src.logging_utils import get_logger
from src.parallelism.plan import plan_full_stack, plan_split
from src.parallelism.topology import request_allowance_bytes
from src.parallelism.weights import load_shared_text_encoder_slabs
from src.profiling import ENABLED as PROFILING_ENABLED

logger = get_logger(__name__)

TERMINATE_JOIN_SECONDS = 10.0
KILL_JOIN_SECONDS = 5.0
DURATION_AGING_WINDOW_SECONDS = 15.0


@dataclass
class _RequestRecord:
    """Everything the coordinator tracks for one admitted request."""
    request_id: int
    future: Future
    started: float
    submitted: float = 0.0
    timings: dict = field(default_factory=dict)


class _PipelineLane:
    """One request's slot in pipeline parallelism, from the coordinator's side."""
    def __init__(self, index):
        self.index = index
        self.record = None
        self.request_id = 0
        self.duration_seconds = None
        self.front_released = True
        self.back_released = True
        self.error = None
        self.cancel_requested = False

    def free(self):
        return self.record is None and self.front_released and self.back_released


class _ReplicaSlot:
    """One GPU replica's execution state in data parallelism, from the coordinator's side."""
    def __init__(self, index, role, device_index):
        self.index = index
        self.role = role
        self.device_index = device_index
        self.healthy = True
        self.busy = False
        self.record = None
        self.request_id = 0
        self.cancel_requested = False


class _BaseCoordinator:
    """Shared request queue, submission/cancellation handling, and worker lifecycle."""
    def __init__(self, engine_config, model_config, checkpoint_dir, results_dir, device_plan):
        self.engine_config = engine_config
        self.model_config = model_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.results_dir = Path(results_dir)
        self.device_plan = device_plan
        self._submissions = collections.deque()
        self._submission_cond = threading.Condition()
        self._wake = WakeSignal()
        self._next_request_id = 1
        self._output_namespace = uuid.uuid4().hex
        self._completed = 0
        self._closed = threading.Event()
        self._connections = {}
        self._processes = {}
        self._memory_reports = {}
        self._worker_runtime_env = {}
        self._control = None

    @staticmethod
    def _configure_worker_env(threads_divisor=4):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        worker_threads = str(max(1, (os.cpu_count() or 4) // threads_divisor))
        os.environ.setdefault("OMP_NUM_THREADS", worker_threads)
        os.environ.setdefault("MKL_NUM_THREADS", worker_threads)

    def _start_control_loop(self):
        self._control = threading.Thread(target=self._control_loop, name="engine-control", daemon=True)
        self._control.start()

    def _receive_startup(self, role, timeout):
        connection = self._connections[role]
        process = self._processes[role]
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"The {role} worker did not report ready within {timeout:.0f}s; "
                    "loading the checkpoint is the slowest step of startup."
                )
            multiprocessing.connection.wait([connection, process.sentinel], timeout=min(0.5, remaining))
            if connection.poll():
                try:
                    return connection.recv()
                except EOFError as error:
                    process.join(timeout=2.0)
                    raise RuntimeError(
                        f"The {role} worker exited with code {process.exitcode} before it "
                        "reported ready; see its traceback in the process log."
                    ) from error
            if not process.is_alive():
                process.join(timeout=2.0)
                raise RuntimeError(
                    f"The {role} worker exited with code {process.exitcode} while the engine was "
                    "waiting for it; see its traceback in the process log."
                )

    def _prune_cancelled_submissions_locked(self):
        if not self._submissions:
            return
        kept = collections.deque(item for item in self._submissions if not item[1].cancelled())
        if len(kept) != len(self._submissions):
            self._submissions = kept
            self._submission_cond.notify_all()

    def _has_submissions(self):
        with self._submission_cond:
            self._prune_cancelled_submissions_locked()
            return bool(self._submissions)

    def _pop_submission_locked(self, priority_key):
        """Remove and return the highest-priority submission while aging older entries."""
        if len(self._submissions) == 1:
            return self._submissions.popleft()
        now = time.monotonic()
        default_duration = float(self.engine_config.generation.duration_seconds or self.engine_config.max_seconds)
        oldest_submitted_at = min(item[2] for item in self._submissions)
        if now - oldest_submitted_at >= DURATION_AGING_WINDOW_SECONDS:
            selected_index = min(range(len(self._submissions)), key=lambda i: self._submissions[i][2])
        else:
            selected_index = min(
                range(len(self._submissions)),
                key=lambda i: priority_key(
                    default_duration
                    if self._submissions[i][0].duration_seconds is None
                    else float(self._submissions[i][0].duration_seconds),
                    self._submissions[i][2],
                ),
            )
        selected = self._submissions[selected_index]
        del self._submissions[selected_index]
        return selected

    def submit(self, request):
        """Queue one request and return the Future its result arrives on."""
        if not isinstance(request, GenerationRequest):
            raise TypeError(f"request must be a GenerationRequest, got {type(request).__name__}.")
        future = Future()
        with self._submission_cond:
            self._prune_cancelled_submissions_locked()
            while len(self._submissions) >= self.engine_config.queue_capacity and not self._closed.is_set():
                self._submission_cond.wait()
                self._prune_cancelled_submissions_locked()
            if self._closed.is_set():
                raise RuntimeError("The engine is closed and cannot accept requests.")
            self._submissions.append((request, future, time.monotonic()))
        future.add_done_callback(lambda _: self._wake.set())
        self._wake.set()
        return future

    def generate(self, requests):
        """Run one request or several and wait for their results."""
        requests = [requests] if isinstance(requests, GenerationRequest) else list(requests)
        futures = [self.submit(request) for request in requests]
        results = []
        first_error = None
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        return results

    def close(self):
        """Let active requests finish, then stop all workers."""
        with self._submission_cond:
            first_close = not self._closed.is_set()
            self._closed.set()
            self._submission_cond.notify_all()
        self._wake.set()
        if self._control is not None:
            self._control.join()
        self._abandon_waiting()
        self._wake.close()
        if first_close:
            logger.info(f"Engine closed after {self._completed} completed request(s)")

    def _build_settings(self, request_id, request):
        return replace(
            self.engine_config.generation,
            prompt=request.prompt,
            duration_seconds=request.duration_seconds,
            image_path=request.image_path,
            output_name=f"result_{self._output_namespace}_{request_id}.mp4",
        )

    @staticmethod
    def _unlink_video_file(video_path):
        if video_path:
            Path(video_path).unlink(missing_ok=True)

    def _check_memory_budgets(self, budgets, *, error_header, error_footer):
        """Log free vs. required VRAM for each worker and fail if any falls short."""
        shortfall = []
        for role_label, report, required_bytes, detail in budgets:
            free_gb = report.get("free_gb")
            if free_gb is None:
                continue
            required_gb = round(required_bytes / BYTES_PER_GB, 3)
            device = report.get("device")
            total_gb = report.get("total_gb")
            logger.info(
                f"{role_label} on {device} left {free_gb} GB of {total_gb} GB free "
                f"against a {required_gb} GB budget{detail}"
            )
            if free_gb * BYTES_PER_GB < required_bytes:
                shortfall.append(f"{role_label} on {device} has {free_gb} GB free and needs {required_gb} GB")
        if shortfall:
            raise RuntimeError(f"{error_header}: " + "; ".join(shortfall) + f". {error_footer}")

    def _publish_result(self, record, event):
        finished = time.monotonic()
        event_timings = event.get("timings")
        if event_timings:
            record.timings.update(event_timings)
        if record.submitted > 0.0:
            record.timings["submitted_monotonic_s"] = record.submitted
            record.timings["queue_wait_s"] = round(max(0.0, record.started - record.submitted), 4)
        else:
            record.timings["queue_wait_s"] = 0.0
        record.timings["started_monotonic_s"] = record.started
        record.timings["finished_monotonic_s"] = finished
        record.timings["execution_s"] = round(max(0.0, finished - record.started), 4)
        result = GenerationResult(
            request_id=record.request_id,
            video_path=Path(event["video"]),
            frames=int(event["frames"]),
            duration_seconds=float(event["duration_seconds"]),
            timings=dict(record.timings) if record.timings else None,
        )
        if record.future.cancelled():
            self._unlink_video_file(result.video_path)
            logger.info(f"Request {record.request_id} cancelled as its result became available")
            return
        try:
            record.future.set_result(result)
        except InvalidStateError:
            if not record.future.cancelled():
                raise
            self._unlink_video_file(result.video_path)
            logger.info(f"Request {record.request_id} cancelled as its result became available")
        else:
            self._completed += 1
            logger.info(
                f"Request {record.request_id} finished in "
                f"{finished - record.started:.1f}s: {result.video_path.name} "
                f"({result.frames} frames, {result.duration_seconds:.2f}s)"
            )

    def _stop_workers(self, grace):
        """Ask all workers to stop, escalating to terminate then kill if they outlive grace."""
        for role, connection in self._connections.items():
            try:
                connection.send({"kind": "shutdown"})
            except Exception as error:
                logger.warning(f"The {role} worker could not be told to stop: {error}")
        for role, process in self._processes.items():
            process.join(timeout=grace)
            if process.is_alive():
                logger.warning(f"The {role} worker did not stop within {grace:.0f}s; terminating it")
                process.terminate()
                process.join(timeout=TERMINATE_JOIN_SECONDS)
            if process.is_alive():
                logger.error(
                    f"The {role} worker ignored SIGTERM for {TERMINATE_JOIN_SECONDS:.0f}s; killing it"
                )
                process.kill()
                process.join(timeout=KILL_JOIN_SECONDS)
            connection = self._connections.get(role)
            if connection is not None:
                connection.close()

    def _abandon_waiting(self, error=None):
        """Fail every submission that was never admitted."""
        if error is None:
            error = RuntimeError("The engine was closed before this request was admitted.")
        with self._submission_cond:
            pending = list(self._submissions)
            self._submissions.clear()
            self._submission_cond.notify_all()
        for _, future, _ in pending:
            self._fail_future(future, error)

    @staticmethod
    def _fail_future(future, error):
        if future.done():
            return
        try:
            future.set_exception(error)
        except InvalidStateError:
            if not future.cancelled():
                raise

    def _send(self, role, message):
        self._connections[role].send(message)

    def _control_loop(self):
        raise NotImplementedError


class PipelineCoordinator(_BaseCoordinator):
    """Coordinates two pipeline-parallel GPU halves (front and back) across bounded lanes."""

    def __init__(self, engine_config, model_config, checkpoint_dir, results_dir, device_plan):
        super().__init__(engine_config, model_config, checkpoint_dir, results_dir, device_plan)
        self.lane_count = self.engine_config.lane_count
        self.split = plan_split(
            self.model_config.transformer.num_layers,
            self.engine_config.generation,
            self.engine_config.cache,
        )
        logger.info(f"Pipeline split: {self.split.describe()}")
        self._lanes = [_PipelineLane(index) for index in range(self.lane_count)]
        self._decoding = {}
        self._early_decode_events = {}
        self._staged_peak_bytes = {}
        self._transfer_stats = {}
        self._start_workers()
        try:
            self._handshake()
        except BaseException:
            self._stop_workers(self.engine_config.failure_shutdown_grace_seconds)
            self._wake.close()
            raise
        self._start_control_loop()
        logger.info(
            f"Engine ready in pipeline mode ({device_plan.describe()}) with {self.lane_count} lane(s) "
            f"and room for {self.engine_config.queue_capacity} waiting requests"
        )

    def _check_lane_budget(self):
        single_lane = request_allowance_bytes(self.model_config, self.engine_config)
        lane_required = single_lane * self.lane_count
        budgets = [
            (
                f"The {role} half",
                self._memory_reports.get(role) or {},
                max(lane_required, single_lane * max(0, self.lane_count - 1) + self._staged_peak_bytes.get(role, 0)),
                f" for {self.lane_count} lane(s)",
            )
            for role in ("front", "back")
        ]
        self._check_memory_budgets(
            budgets,
            error_header=f"Not enough device memory for {self.lane_count} request lane(s)",
            error_footer=(
                "Lower lane_count, free the device, or lower lane_memory_multiple when the "
                "requests this engine serves are smaller than its configured maximum."
            ),
        )

    def _start_workers(self):
        self._configure_worker_env(threads_divisor=4)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        rendezvous = f"tcp://127.0.0.1:{port}"
        context = multiprocessing.get_context("spawn")
        front_peer, back_peer = context.Pipe()
        front_device, back_device = self.device_plan.devices
        for role, rank, device_index, peer_connection in (
            ("front", 0, front_device, front_peer),
            ("back", 1, back_device, back_peer),
        ):
            parent_connection, child_connection = context.Pipe()
            config = PipelineWorkerConfig(
                role=role,
                rank=rank,
                device_index=device_index,
                checkpoint_dir=str(self.checkpoint_dir),
                results_dir=str(self.results_dir),
                rendezvous=rendezvous,
                engine_config=self.engine_config,
                split=self.split,
            )
            process = context.Process(
                target=pipeline_worker_main,
                args=(child_connection, peer_connection, config),
                name=f"ltx-{role}",
                daemon=True,
            )
            process.start()
            child_connection.close()
            peer_connection.close()
            self._connections[role] = parent_connection
            self._processes[role] = process
            logger.info(f"Started the {role} worker as pid {process.pid} on device {device_index}")

    def _handshake(self):
        startup_timeout = self.engine_config.startup_timeout_seconds
        split = asdict(self.split)
        for role in ("front", "back"):
            message = self._receive_startup(role, startup_timeout)
            if message.get("kind") == "crashed":
                raise RuntimeError(f"The {role} half failed during startup: {message.get('error')}")
            if message.get("kind") != "ready":
                raise RuntimeError(
                    f"The {role} half sent {message.get('kind')!r} where its readiness report was expected."
                )
            if message.get("split") != split:
                raise RuntimeError(
                    "The two halves were built from different partitions: "
                    f"{self.split.describe()} was configured but the {role} half reports {message.get('split')}."
                )
            if message.get("memory") is not None:
                self._memory_reports[role] = message["memory"]
            if message.get("runtime_env") is not None:
                self._worker_runtime_env[role] = message["runtime_env"]
            self._staged_peak_bytes[role] = int(message.get("staged_peak_bytes") or 0)
        self._check_lane_budget()
        for role in ("front", "back"):
            self._connections[role].send({"kind": "start", "split": split})

    def _control_loop(self):
        try:
            self._run_control_loop()
        except Exception as error:
            logger.exception("Pipeline control loop failed; stopping both workers and failing outstanding requests")
            with self._submission_cond:
                self._closed.set()
                self._submission_cond.notify_all()
            for lane in self._lanes:
                if lane.record is not None:
                    self._fail_future(lane.record.future, error)
                    self._release(lane)
            for record in self._decoding.values():
                self._fail_future(record.future, error)
            self._decoding.clear()
            for early in self._early_decode_events.values():
                self._unlink_video_file(early.get("video"))
            self._early_decode_events.clear()
            self._abandon_waiting(error)
            self._stop_workers(self.engine_config.failure_shutdown_grace_seconds)

    def _run_control_loop(self):
        wait_handles = [
            self._wake.read_fd,
            *(self._connections[role] for role in ("front", "back")),
            *(self._processes[role].sentinel for role in ("front", "back")),
        ]
        while True:
            self._wake.clear()
            self._poll_events()
            self._admit()
            for lane in self._lanes:
                if (
                    lane.record is not None
                    and lane.record.future.cancelled()
                    and not lane.cancel_requested
                ):
                    self._request_cancel(lane)
            active = any(not lane.free() for lane in self._lanes) or bool(self._decoding)
            if self._closed.is_set() and not active:
                self._stop_workers(self.engine_config.shutdown_grace_seconds)
                return
            has_admittable = (
                not self._closed.is_set()
                and any(lane.free() for lane in self._lanes)
                and self._has_submissions()
            )
            if not has_admittable and not any(self._connections[role].poll() for role in ("front", "back")):
                multiprocessing.connection.wait(wait_handles, timeout=1.0)

    def _poll_events(self):
        for role in ("front", "back"):
            connection = self._connections[role]
            while connection.poll():
                try:
                    event = connection.recv()
                except EOFError as error:
                    process = self._processes[role]
                    process.join(timeout=2.0)
                    raise RuntimeError(
                        f"The {role} worker exited with code {process.exitcode} without reporting "
                        "what happened; see its traceback in the process log."
                    ) from error
                self._handle_event(role, event)
        for role in ("front", "back"):
            process = self._processes[role]
            if not process.is_alive():
                process.join(timeout=2.0)
                raise RuntimeError(
                    f"The {role} worker exited unexpectedly with code {process.exitcode}; "
                    "see its traceback in the process log."
                )

    def _handle_event(self, role, event):
        kind = event.get("kind")
        if kind == "crashed":
            raise RuntimeError(f"The {role} worker failed: {event.get('error')}")
        if kind == "completed":
            self._resolve_decoded(event)
            return
        if kind == "decode_failed":
            self._fail_decoded(event)
            return
        lane = self._lanes[event["lane"]]
        if event.get("request_id") != lane.request_id:
            logger.debug(
                f"Ignoring stale {kind!r} event from {role} for request {event.get('request_id')} "
                f"while lane {lane.index} holds request {lane.request_id}"
            )
            return
        if kind == "prepared":
            if role == "front":
                if lane.record is not None:
                    if "prepare_s" in event:
                        lane.record.timings["front_prepare_s"] = event["prepare_s"]
                        lane.record.timings["prepare_s"] = event["prepare_s"]
                    for key in (
                        "stage1_steps",
                        "positive_prompt_cache_hit",
                        "negative_prompt_cache_hit",
                    ):
                        if key in event:
                            lane.record.timings[key] = event[key]
                if event.get("duration_seconds") is not None:
                    lane.duration_seconds = float(event["duration_seconds"])
                self._send("back", {
                    "kind": "frames",
                    "request_id": event["request_id"],
                    "lane": lane.index,
                    "num_frames": event["num_frames"],
                })
            else:
                if lane.record is not None and "prepare_s" in event:
                    back_prepare_s = event["prepare_s"]
                    lane.record.timings["back_prepare_s"] = back_prepare_s
                    lane.record.timings["prepare_s"] = round(
                        lane.record.timings.get("front_prepare_s", 0.0) + back_prepare_s, 4
                    )
                self._send("front", {
                    "kind": "begin",
                    "request_id": event["request_id"],
                    "lane": lane.index,
                })
            return
        if kind == "denoised":
            decoder = event.get("decoder", "back")
            if event.get("transfer_stats") is not None:
                self._transfer_stats["back"] = event["transfer_stats"]
            early = self._early_decode_events.pop(event["request_id"], None)
            if lane.cancel_requested:
                if early is not None:
                    self._discard_decode_event(early)
                lane.back_released = True
                if decoder != "front":
                    self._finish_front(lane, decoding=False)
                self._maybe_resolve(lane)
                return
            record = lane.record
            if record is not None:
                if event.get("timings"):
                    record.timings.update(event["timings"])
                record.timings["decoder"] = decoder
                self._decoding[record.request_id] = record
                lane.record = None
            lane.back_released = True
            if decoder != "front":
                self._finish_front(lane, decoding=True)
            if lane.front_released and lane.back_released:
                self._release(lane)
            if early is not None:
                if early.get("kind") == "completed":
                    self._resolve_decoded(early)
                else:
                    self._fail_decoded(early)
            return
        if kind == "released":
            if role == "front":
                if event.get("transfer_stats") is not None:
                    self._transfer_stats["front"] = event["transfer_stats"]
                if event.get("residual_cache_reused_steps") is not None:
                    target_record = lane.record or self._decoding.get(event.get("request_id"))
                    if target_record is not None:
                        target_record.timings["residual_cache_reused_steps"] = event[
                            "residual_cache_reused_steps"
                        ]
                lane.front_released = True
            else:
                lane.back_released = True
            if lane.record is None:
                if lane.front_released and lane.back_released:
                    self._release(lane)
            else:
                self._maybe_resolve(lane)
            return
        if kind == "failed":
            if lane.error is None:
                lane.error = RuntimeError(event["error"])
            other = "back" if role == "front" else "front"
            self._cancel_half(other, lane)
            return
        logger.warning(f"The {role} worker sent an event the engine does not handle: {kind!r}")

    def _pop_next_submission(self):
        """Pair queued clip lengths with the active lane when possible, while aging older ones."""
        active_durations = [
            lane.duration_seconds
            for lane in self._lanes
            if not lane.free() and lane.duration_seconds is not None
        ]
        target = sum(active_durations) / len(active_durations) if active_durations else None
        return self._pop_submission_locked(
            lambda dur, ts: (abs(dur - target), dur, ts) if target is not None else (dur, ts)
        )

    def _admit(self):
        if self._closed.is_set():
            return
        while True:
            lane = next((candidate for candidate in self._lanes if candidate.free()), None)
            if lane is None:
                return
            with self._submission_cond:
                self._prune_cancelled_submissions_locked()
                if not self._submissions:
                    return
                request, future, submitted = self._pop_next_submission()
                self._submission_cond.notify()
            if future.cancelled():
                continue
            request_id = self._next_request_id
            self._next_request_id += 1
            settings = self._build_settings(request_id, request)
            lane.record = _RequestRecord(
                request_id=request_id,
                future=future,
                started=time.monotonic(),
                submitted=submitted,
                timings={"lane_index": lane.index},
            )
            lane.request_id = request_id
            lane.duration_seconds = (
                float(request.duration_seconds) if request.duration_seconds is not None else None
            )
            lane.front_released = False
            lane.back_released = False
            lane.error = None
            lane.cancel_requested = False
            message = {
                "kind": "admit",
                "request_id": request_id,
                "lane": lane.index,
                "settings": settings,
            }
            for role in ("front", "back"):
                self._send(role, message)
            logger.debug(
                f"Request {request_id} admitted into lane {lane.index}: {settings.duration_seconds}s, "
                f"reference image {settings.image_path or 'none'}, {len(settings.prompt)} char prompt"
            )

    def _request_cancel(self, lane):
        lane.cancel_requested = True
        logger.info(f"Request {lane.request_id} cancelled by its caller")
        self._cancel_half("front", lane)
        self._cancel_half("back", lane)
        self._maybe_resolve(lane)

    def _cancel_half(self, role, lane):
        released = lane.front_released if role == "front" else lane.back_released
        if released:
            return
        self._send(role, {
            "kind": "cancel",
            "request_id": lane.request_id,
            "lane": lane.index,
            "reason": "cancelled",
        })

    def _finish_front(self, lane, *, decoding=False):
        if lane.front_released:
            return
        self._send("front", {
            "kind": "finish",
            "request_id": lane.request_id,
            "lane": lane.index,
            "decoding": decoding,
        })

    def _discard_decode_event(self, event):
        request_id = event["request_id"]
        self._send("front", {"kind": "request_finished", "request_id": request_id})
        self._unlink_video_file(event.get("video"))

    def _has_active_request(self, request_id):
        return any(
            lane.request_id == request_id and lane.record is not None
            for lane in self._lanes
        )

    def _resolve_decoded(self, event):
        request_id = event["request_id"]
        record = self._decoding.pop(request_id, None)
        if record is None:
            if self._has_active_request(request_id):
                # Front decoding can finish on GPU 0 before back's `denoised` IPC arrives.
                self._early_decode_events[request_id] = event
                return
            self._discard_decode_event(event)
            return
        self._send("front", {"kind": "request_finished", "request_id": request_id})
        self._publish_result(record, event)

    def _fail_decoded(self, event):
        request_id = event["request_id"]
        record = self._decoding.pop(request_id, None)
        if record is None:
            if self._has_active_request(request_id):
                self._early_decode_events[request_id] = event
                return
            self._send("front", {"kind": "request_finished", "request_id": request_id})
            return
        self._send("front", {"kind": "request_finished", "request_id": request_id})
        if record.future.cancelled():
            return
        self._fail_future(record.future, RuntimeError(event["error"]))

    def _maybe_resolve(self, lane):
        if not (lane.front_released and lane.back_released):
            return
        record = lane.record
        if record is None:
            return
        if lane.error is not None and not record.future.cancelled():
            self._fail_future(record.future, lane.error)
        else:
            if not record.future.done():
                record.future.cancel()
            logger.info(f"Request {record.request_id} cancelled before it produced a result")
        self._release(lane)

    def _release(self, lane):
        logger.debug(f"Releasing lane {lane.index}")
        if lane.request_id:
            early = self._early_decode_events.pop(lane.request_id, None)
            if early is not None:
                self._discard_decode_event(early)
        lane.record = None
        lane.request_id = 0
        lane.duration_seconds = None
        lane.front_released = True
        lane.back_released = True
        lane.error = None
        lane.cancel_requested = False


class DataCoordinator(_BaseCoordinator):
    """Coordinates independent full-model GPU replicas with pull-based work-stealing dispatch."""
    def __init__(self, engine_config, model_config, checkpoint_dir, results_dir, device_plan):
        super().__init__(engine_config, model_config, checkpoint_dir, results_dir, device_plan)
        self.plan = plan_full_stack(
            self.model_config.transformer.num_layers,
            self.engine_config.generation,
            self.engine_config.cache,
        )
        logger.info(f"Data-parallel plan: {self.plan.describe()}")
        self._slots = [
            _ReplicaSlot(index, role, device_index)
            for index, (role, device_index) in enumerate(zip(device_plan.worker_roles, device_plan.devices))
        ]
        self._writing = {}
        self._staged_peak_bytes = {}
        self._next_replica = 0
        self._profile_pipe = None
        self._shared_text_encoder = None
        self._keep_text_encoder_on_gpu = self._should_keep_text_encoder_on_gpu(device_plan)
        if self._keep_text_encoder_on_gpu:
            if self.engine_config.keep_text_encoder_on_gpu is True:
                logger.info(
                    "Data-parallel text encoder residency: kept permanently on GPU (host staging disabled)"
                )
            else:
                logger.info(
                    f"Data-parallel text encoder residency: >= {RESIDENT_TEXT_ENCODER_MIN_VRAM_GB} GB "
                    "VRAM detected; skipping shared host slabs so replicas stay GPU-resident while headroom allows"
                )
        elif len(self._slots) > 1:
            self._shared_text_encoder = load_shared_text_encoder_slabs(self.checkpoint_dir, torch.bfloat16)
        try:
            self._start_workers()
            self._handshake()
        except BaseException:
            self._close_shared_text_encoder()
            self._stop_workers(self.engine_config.failure_shutdown_grace_seconds)
            self._close_profile_pipe()
            self._wake.close()
            raise
        self._close_shared_text_encoder()
        self._start_control_loop()
        logger.info(
            f"Engine ready in data mode ({device_plan.describe()}) with {len(self._slots)} replica(s) "
            f"and room for {self.engine_config.queue_capacity} waiting requests"
        )

    def _should_keep_text_encoder_on_gpu(self, device_plan):
        """Decide whether data replicas may keep the text encoder on GPU instead of staging slabs."""
        if self.engine_config.keep_text_encoder_on_gpu is not None:
            return bool(self.engine_config.keep_text_encoder_on_gpu)
        min_bytes = int(RESIDENT_TEXT_ENCODER_MIN_VRAM_GB * BYTES_PER_GB)
        return all(
            torch.cuda.get_device_properties(device_index).total_memory >= min_bytes
            for device_index in device_plan.devices
        )

    def _close_shared_text_encoder(self):
        if self._shared_text_encoder is not None:
            self._shared_text_encoder.close()
            self._shared_text_encoder = None

    def _close_profile_pipe(self):
        if self._profile_pipe is not None:
            self._profile_pipe.close()
            self._profile_pipe = None

    def _send_profile_event(self, payload):
        if self._profile_pipe is not None and self._slots[0].healthy:
            self._profile_pipe.send(payload)

    def _start_workers(self):
        num_replicas = len(self._slots)
        self._configure_worker_env(threads_divisor=max(2, num_replicas * 2))
        context = multiprocessing.get_context("spawn")
        for slot in self._slots:
            parent_connection, child_connection = context.Pipe()
            prof_child = None
            if PROFILING_ENABLED and slot.index == 0:
                self._profile_pipe, prof_child = context.Pipe()
            config = DataWorkerConfig(
                role=slot.role,
                device_index=slot.device_index,
                checkpoint_dir=str(self.checkpoint_dir),
                results_dir=str(self.results_dir),
                engine_config=self.engine_config,
                plan=self.plan,
                is_capture_owner=(slot.index == 0),
                num_replicas=num_replicas,
                use_shared_text_encoder=self._shared_text_encoder is not None,
                keep_text_encoder_on_gpu=(
                    self.engine_config.keep_text_encoder_on_gpu
                    if self._keep_text_encoder_on_gpu
                    else False
                ),
            )
            process = context.Process(
                target=data_worker_main,
                args=(child_connection, prof_child, config),
                name=f"ltx-{slot.role}",
                daemon=True,
            )
            process.start()
            child_connection.close()
            if prof_child is not None:
                prof_child.close()
            self._connections[slot.role] = parent_connection
            self._processes[slot.role] = process
            logger.info(f"Started the {slot.role} worker as pid {process.pid} on device {slot.device_index}")
        if self._shared_text_encoder is not None:
            for slot in self._slots:
                self._connections[slot.role].send({
                    "kind": "shared_text_encoder",
                    "manifest": self._shared_text_encoder.manifest,
                    "fds": self._shared_text_encoder.dup_fds(),
                })

    def _check_replica_budgets(self):
        activation_required = request_allowance_bytes(self.model_config, self.engine_config)
        activation_gb = round(activation_required / BYTES_PER_GB, 3)
        budgets = []
        for slot in self._slots:
            staged_required = self._staged_peak_bytes.get(slot.role, 0)
            staged_gb = round(staged_required / BYTES_PER_GB, 3)
            budgets.append((
                f"Replica {slot.role}",
                self._memory_reports.get(slot.role) or {},
                max(activation_required, staged_required),
                f" (activation allowance {activation_gb} GB, staged module peak {staged_gb} GB)",
            ))
        self._check_memory_budgets(
            budgets,
            error_header="Not enough device memory for data-parallel serving",
            error_footer="Lower lane_memory_multiple when serving shorter clips.",
        )

    def _handshake(self):
        startup_timeout = self.engine_config.startup_timeout_seconds
        for slot in self._slots:
            message = self._receive_startup(slot.role, startup_timeout)
            if message.get("kind") == "crashed":
                raise RuntimeError(f"Replica {slot.role} failed during startup: {message.get('error')}")
            if message.get("kind") != "ready":
                raise RuntimeError(
                    f"Replica {slot.role} sent {message.get('kind')!r} where its readiness report was expected."
                )
            if message.get("memory") is not None:
                self._memory_reports[slot.role] = message["memory"]
            if message.get("runtime_env") is not None:
                self._worker_runtime_env[slot.role] = message["runtime_env"]
            self._staged_peak_bytes[slot.role] = int(message.get("staged_peak_bytes", 0))
        self._check_replica_budgets()
        for slot in self._slots:
            self._connections[slot.role].send({"kind": "start"})

    def _control_loop(self):
        try:
            self._run_control_loop()
        except Exception as error:
            logger.exception("Data-parallel control loop failed; stopping replicas and failing outstanding requests")
            with self._submission_cond:
                self._closed.set()
                self._submission_cond.notify_all()
            for slot in self._slots:
                if slot.record is not None:
                    self._fail_future(slot.record.future, error)
                    slot.record = None
                    slot.busy = False
            for _, record in self._writing.values():
                self._fail_future(record.future, error)
            self._writing.clear()
            self._abandon_waiting(error)
            self._stop_workers(self.engine_config.failure_shutdown_grace_seconds)
            self._close_profile_pipe()

    def _run_control_loop(self):
        while True:
            self._wake.clear()
            self._poll_events()
            self._admit()
            for slot in self._slots:
                if (
                    slot.healthy
                    and slot.record is not None
                    and slot.record.future.cancelled()
                    and not slot.cancel_requested
                ):
                    slot.cancel_requested = True
                    self._send(slot.role, {"kind": "cancel", "request_id": slot.request_id})
            active = any(slot.healthy and slot.busy for slot in self._slots) or bool(self._writing)
            if self._closed.is_set() and not active:
                self._stop_workers(self.engine_config.shutdown_grace_seconds)
                self._close_profile_pipe()
                return
            has_admittable = (
                not self._closed.is_set()
                and any(slot.healthy and not slot.busy for slot in self._slots)
                and self._has_submissions()
            )
            healthy_conns = [self._connections[slot.role] for slot in self._slots if slot.healthy]
            if not has_admittable and not any(conn.poll() for conn in healthy_conns):
                wait_handles = [
                    self._wake.read_fd,
                    *healthy_conns,
                    *(self._processes[slot.role].sentinel for slot in self._slots if slot.healthy),
                ]
                multiprocessing.connection.wait(wait_handles, timeout=1.0)

    def _poll_events(self):
        for slot in self._slots:
            if not slot.healthy:
                continue
            connection = self._connections[slot.role]
            process = self._processes[slot.role]
            while connection.poll():
                try:
                    event = connection.recv()
                except EOFError as error:
                    process.join(timeout=2.0)
                    self._handle_replica_death(
                        slot,
                        RuntimeError(
                            f"Replica {slot.role} exited with code {process.exitcode} without reporting "
                            "what happened; see its traceback in the process log."
                        ),
                        cause=error,
                    )
                    break
                self._handle_event(slot, event)
                if not slot.healthy:
                    break
            if slot.healthy and not process.is_alive():
                process.join(timeout=2.0)
                self._handle_replica_death(
                    slot,
                    RuntimeError(
                        f"Replica {slot.role} exited unexpectedly with code {process.exitcode}; "
                        "see its traceback in the process log."
                    ),
                )
        if not any(slot.healthy for slot in self._slots):
            raise RuntimeError("All data-parallel worker replicas have failed.")

    def _handle_replica_death(self, slot, error, *, cause=None):
        if cause is not None:
            logger.error(f"Replica {slot.role} died: {error} (from {cause})")
        else:
            logger.error(f"Replica {slot.role} died: {error}")
        slot.healthy = False
        if slot.record is not None:
            record = slot.record
            if not record.future.cancelled():
                self._fail_future(record.future, error)
            if PROFILING_ENABLED and slot.index != 0:
                self._send_profile_event({"op": "finish", "request_id": record.request_id})
        slot.record = None
        slot.request_id = 0
        slot.busy = False
        slot.cancel_requested = False
        for req_id in [rid for rid, (owner, _) in self._writing.items() if owner == slot.role]:
            _, record = self._writing.pop(req_id)
            if not record.future.cancelled():
                self._fail_future(record.future, error)
            if PROFILING_ENABLED and slot.index != 0:
                self._send_profile_event({"op": "finish", "request_id": req_id})
        if slot.index == 0:
            self._close_profile_pipe()
        conn = self._connections.pop(slot.role, None)
        if conn is not None:
            conn.close()

    def _handle_event(self, slot, event):
        kind = event.get("kind")
        if kind == "crashed":
            self._handle_replica_death(
                slot, RuntimeError(f"Replica {slot.role} failed: {event.get('error')}")
            )
            return
        if kind == "profile_event":
            self._send_profile_event({
                "op": event["op"],
                "request_id": event["request_id"],
                "stage": event.get("stage"),
                "step": event.get("step"),
            })
            return
        if kind == "gpu_free":
            if event.get("request_id") == slot.request_id:
                logger.debug(
                    f"Replica {slot.role} (cuda:{slot.device_index}) finished GPU work for "
                    f"request {slot.request_id} and is ready to pull next queued request"
                )
                self._writing[slot.request_id] = (slot.role, slot.record)
                slot.record = None
                slot.request_id = 0
                slot.busy = False
                slot.cancel_requested = False
            return
        if kind == "completed":
            req_id = event["request_id"]
            _, record = self._writing.pop(req_id, (None, None))
            if PROFILING_ENABLED:
                self._send_profile_event({"op": "finish", "request_id": req_id})
            if record is not None:
                self._publish_result(record, event)
            return
        if kind == "write_failed":
            req_id = event["request_id"]
            _, record = self._writing.pop(req_id, (None, None))
            if PROFILING_ENABLED:
                self._send_profile_event({"op": "finish", "request_id": req_id})
            if record is not None and not record.future.cancelled():
                self._fail_future(record.future, RuntimeError(event["error"]))
            return
        if kind == "cancelled":
            if event.get("request_id") == slot.request_id:
                record = slot.record
                slot.record = None
                slot.request_id = 0
                slot.busy = False
                slot.cancel_requested = False
                if record is not None and not record.future.done():
                    record.future.cancel()
            return
        if kind == "failed":
            if event.get("request_id") == slot.request_id:
                record = slot.record
                slot.record = None
                slot.request_id = 0
                slot.busy = False
                slot.cancel_requested = False
                if record is not None and not record.future.cancelled():
                    self._fail_future(record.future, RuntimeError(event["error"]))
            return
        logger.warning(f"Replica {slot.role} sent an event the engine does not handle: {kind!r}")

    def _pop_next_submission(self):
        """Prefer shorter queued clips to avoid head-of-line blocking, while aging older ones."""
        return self._pop_submission_locked(lambda dur, ts: (dur, ts))

    def _admit(self):
        if self._closed.is_set():
            return
        n = len(self._slots)
        while True:
            slot = None
            for offset in range(n):
                candidate = self._slots[(self._next_replica + offset) % n]
                if candidate.healthy and not candidate.busy:
                    slot = candidate
                    break
            if slot is None:
                return
            with self._submission_cond:
                self._prune_cancelled_submissions_locked()
                if not self._submissions:
                    return
                request, future, submitted = self._pop_next_submission()
                self._submission_cond.notify()
            if future.cancelled():
                continue
            self._next_replica = (slot.index + 1) % n
            request_id = self._next_request_id
            self._next_request_id += 1
            settings = self._build_settings(request_id, request)
            slot.record = _RequestRecord(
                request_id=request_id,
                future=future,
                started=time.monotonic(),
                submitted=submitted,
            )
            slot.request_id = request_id
            slot.busy = True
            slot.cancel_requested = False
            self._send(slot.role, {
                "kind": "admit",
                "request_id": request_id,
                "settings": settings,
            })
            logger.debug(
                f"Request {request_id} dispatched to {slot.role} (cuda:{slot.device_index}): "
                f"{settings.duration_seconds}s, reference image {settings.image_path or 'none'}, "
                f"{len(settings.prompt)} char prompt"
            )

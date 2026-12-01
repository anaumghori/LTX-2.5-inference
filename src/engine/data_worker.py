import dataclasses
import faulthandler
import multiprocessing.connection
import os
import queue
import threading
import time
import torch

from src.config import EngineConfig
from src.device_memory import BYTES_PER_GB, device_memory, release_device_memory
from src.engine.media import PINNED_POOL_LIMIT, PinnedOutputPool, WriteJob, copy_decoded_to_host, write_media_files
from src.engine.protocol import WakeSignal
from src.logging_utils import get_logger
from src.model.attention_backend import verify_attention_backends
from src.model.common import default_float_dtype
from src.model.weights import load_model_configs
from src.parallelism.plan import FullStackPlan
from src.parallelism.weights import load_data_replica
from src.profiling import (
    ENABLED as PROFILING_ENABLED,
    begin_image_encoding,
    end_image_encoding,
    record_remote_begin,
    record_remote_end,
    record_remote_finish,
    record_remote_image_begin,
    record_remote_image_end,
    release_lane,
    set_role,
    should_forward_begin,
    should_forward_end,
    should_forward_image_encoding,
    span,
)
from src.telemetry import begin_request, configure_worker, end_request, record_snapshot, trace_span

logger = get_logger(__name__)

IDLE_SLEEP_SECONDS = 0.05
STALL_CHECK_SECONDS = 5.0
STALL_EXIT_CODE = 4


class _RequestCancelled(Exception):
    """Raised inside the worker between steps when the engine cancels the in-flight request."""


@dataclasses.dataclass
class _CopyJob:
    """One finished request's decoded tensors queued for the pinned host copy."""
    request: int
    output_name: str
    video: object
    audio: object
    ready_event: object = None


@dataclasses.dataclass
class DataWorkerConfig:
    """Everything a data-parallel replica worker needs, handed over at spawn time."""
    role: str
    replica_index: int
    device_index: int
    checkpoint_dir: str
    results_dir: str
    engine_config: EngineConfig
    plan: FullStackPlan
    is_capture_owner: bool
    num_replicas: int
    use_shared_text_encoder: bool = False


def data_worker_main(connection, profile_connection, config):
    """Entry point of one independent data-parallel GPU replica process."""
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(2, config.num_replicas * 2)))
    try:
        set_role(config.role, capture_owner=config.is_capture_owner)
        worker = DataWorker(connection, profile_connection, config)
        worker.run()
    except BaseException as error:
        logger.exception(f"Worker {config.role} failed")
        try:
            connection.send({"kind": "crashed", "role": config.role, "error": f"{type(error).__name__}: {error}"})
        except Exception as report_error:
            logger.error(f"Worker {config.role} could not report its failure to the engine: {report_error}")
        raise
    finally:
        connection.close()
        if profile_connection is not None:
            profile_connection.close()


class DataWorker:
    """Runs complete end-to-end generation requests independently on one GPU replica."""

    def __init__(self, connection, profile_connection, config):
        self.connection = connection
        self.profile_connection = profile_connection
        self.config = config
        self.role = config.role
        self.device = torch.device("cuda", config.device_index)
        self.dtype = torch.bfloat16
        self.replica = None
        self.d2h_stream = None
        self.copy_queue = queue.SimpleQueue()
        self.write_queue = queue.SimpleQueue()
        self.completed_jobs = queue.SimpleQueue()
        self._pinned_pool = PinnedOutputPool()
        self._main_wake = WakeSignal()
        self._copy_idle = threading.Event()
        self._copy_idle.set()
        self._profile_stop = WakeSignal()
        self._profile_stop_flag = threading.Event()
        self._profile_thread = None
        self._copy_thread = None
        self._write_thread = None
        self._inflight_writes = 0
        self._busy = False
        self._active_request_id = 0
        self._cancel_requested = False
        self.running = True
        self.last_progress = time.monotonic()

    def run(self):
        faulthandler.enable()
        try:
            self._load()
            self._handshake()
            if not self.running:
                return
            self._start_background()
            threading.Thread(
                target=self._watch_stall, name=f"{self.role}-stall", daemon=True
            ).start()
            self._loop()
        finally:
            self._stop_background()
            self._main_wake.close()
            self._profile_stop.close()

    def _load(self):
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            # Data replicas decode one clip sequentially per worker, so fixed-tile conv autotuning
            # stays thread-safe and pays off across every temporal and spatial tile.
            torch.backends.cudnn.benchmark = True
        configure_worker(self.role, self.device)
        verification = verify_attention_backends(self.device)
        if verification["verified"]:
            logger.info(
                f"Attention: {verification['kernel']} {verification['version']} for stage-2 video "
                f"self-attention on {verification['device']}, SDPA on every other path"
            )
        else:
            logger.info(f"Attention: {verification['reason']}, SDPA on every path")
        shared_text_encoder = None
        if self.config.use_shared_text_encoder:
            message = self._receive_control(self.config.engine_config.startup_timeout_seconds)
            if message.get("kind") != "shared_text_encoder":
                raise RuntimeError(
                    f"{self.role} expected shared text encoder manifest, got {message.get('kind')!r}."
                )
            shared_text_encoder = (message["manifest"], message["fds"])
        model_config, _ = load_model_configs(self.config.engine_config, self.config.checkpoint_dir)
        with default_float_dtype(self.dtype):
            self.replica = load_data_replica(
                model_config,
                self.config.checkpoint_dir,
                self.config.engine_config,
                self.config.plan,
                self.device,
                self.dtype,
                shared_text_encoder=shared_text_encoder,
            )
        self.replica.warmup_compiled_blocks()
        release_device_memory(self.device)
        snapshot = device_memory(self.device)
        logger.debug(
            f"Replica {self.role} loaded on {self.device}: "
            f"{snapshot.get('allocated_gb')} GB in use, {snapshot.get('free_gb')} GB free"
        )

    def _handshake(self):
        staged_peak_bytes = (
            self.replica.text_encoder_stager.total_bytes
            if self.replica.text_encoder_stager is not None
            else 0
        )
        self.connection.send({
            "kind": "ready",
            "role": self.role,
            "device": str(self.device),
            "memory": device_memory(self.device),
            "staged_peak_bytes": staged_peak_bytes,
        })
        message = self._receive_control(self.config.engine_config.startup_timeout_seconds)
        kind = message.get("kind")
        if kind == "shutdown":
            logger.info(f"The engine stopped {self.role} before it was started")
            self.running = False
            return
        if kind != "start":
            raise RuntimeError(f"{self.role} expected the engine's start message, got {kind!r}.")
        logger.info(f"Replica {self.role} is ready on {self.device}.")

    def _receive_control(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if self.connection.poll(0.05):
                return self.connection.recv()
            if time.monotonic() > deadline:
                raise RuntimeError(f"The engine did not answer {self.role} within {timeout:.0f}s.")

    def _start_background(self):
        if self.device.type == "cuda":
            self.d2h_stream = torch.cuda.Stream(device=self.device, priority=0)
        self._copy_thread = threading.Thread(
            target=self._copy_loop, name=f"{self.role}-copy", daemon=True
        )
        self._copy_thread.start()
        self._write_thread = threading.Thread(
            target=self._write_loop, name=f"{self.role}-write", daemon=True
        )
        self._write_thread.start()
        if PROFILING_ENABLED and self.config.is_capture_owner and self.profile_connection is not None:
            self._profile_thread = threading.Thread(
                target=self._profile_loop, name=f"{self.role}-profile", daemon=True
            )
            self._profile_thread.start()

    def _stop_background(self):
        self._profile_stop_flag.set()
        self._profile_stop.set()
        if self._profile_thread is not None:
            self._profile_thread.join(timeout=5.0)
            self._profile_thread = None
        self.copy_queue.put(None)
        if self._copy_thread is not None:
            self._copy_thread.join(timeout=self.config.engine_config.decode_shutdown_seconds)
            self._copy_thread = None
        self.write_queue.put(None)
        if self._write_thread is not None:
            self._write_thread.join(timeout=self.config.engine_config.decode_shutdown_seconds)
            self._write_thread = None
        self._drain_writes()
        self._pinned_pool.clear()
        if self.replica is not None and self.replica.text_encoder_stager is not None:
            self.replica.text_encoder_stager.close()

    def _profile_loop(self):
        """Process capture boundary notifications from sibling replicas with minimal latency."""
        while not self._profile_stop_flag.is_set():
            multiprocessing.connection.wait([self.profile_connection, self._profile_stop.read_fd])
            if self._profile_stop_flag.is_set():
                return
            while self.profile_connection.poll() and not self._profile_stop_flag.is_set():
                try:
                    event = self.profile_connection.recv()
                except EOFError:
                    return
                op = event.get("op")
                if op == "begin":
                    record_remote_begin(event["request_id"], event["stage"], event["step"])
                elif op == "end":
                    record_remote_end(event["request_id"], event["stage"], event["step"])
                elif op == "finish":
                    record_remote_finish(event["request_id"])
                elif op == "image_begin":
                    record_remote_image_begin(event["request_id"])
                elif op == "image_end":
                    record_remote_image_end(event["request_id"])

    def _copy_loop(self):
        """Move decoded tensors into pinned host memory beside the request path.
        The replica hands this thread the decode output as soon as the GPU work is queued, so it
        can admit the next request while the PCIe copy runs instead of waiting it out.
        """
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        while True:
            job = self.copy_queue.get()
            if job is None:
                return
            try:
                copy_started = time.monotonic()
                with span("d2h copy"), trace_span(
                    "stage", "d2h_copy", device=self.device, sync=False, request_id=job.request
                ):
                    video_frames, audio_samples, video_buf, audio_buf = copy_decoded_to_host(
                        job.video,
                        job.audio,
                        self.d2h_stream,
                        self._pinned_pool,
                        ready_event=job.ready_event,
                    )
                copy_seconds = round(time.monotonic() - copy_started, 4)
            except BaseException as error:
                logger.exception(f"Request {job.request} failed while copying its output to host memory")
                self.completed_jobs.put({
                    "kind": "write_failed",
                    "role": self.role,
                    "request_id": job.request,
                    "error": f"{type(error).__name__}: {error}",
                })
                self._main_wake.set()
            else:
                self.write_queue.put(WriteJob(
                    request=job.request,
                    output_name=job.output_name,
                    video_frames=video_frames,
                    audio_samples=audio_samples,
                    started=time.monotonic(),
                    video_buffer=video_buf,
                    audio_buffer=audio_buf,
                    copy_seconds=copy_seconds,
                ))
            finally:
                completed_request_id = job.request
                job.video = None
                job.audio = None
                job.ready_event = None
                if self.copy_queue.empty():
                    self._copy_idle.set()
                record_snapshot(
                    "lifecycle",
                    "post_d2h_release",
                    device=self.device,
                    sync=False,
                    request_id=completed_request_id,
                )

    def _write_loop(self):
        while True:
            job = self.write_queue.get()
            if job is None:
                return
            try:
                with span("write"), trace_span(
                    "stage", "write_media", device=None, sync=False, request_id=job.request
                ):
                    files = write_media_files(
                        self.config.results_dir,
                        job.request,
                        job.output_name,
                        job.video_frames,
                        job.audio_samples,
                        self.config.engine_config.frame_rate,
                        self.replica.vocoder.config.output_sampling_rate,
                    )
            except BaseException as error:
                logger.exception(f"Request {job.request} failed while writing output files")
                self.completed_jobs.put({
                    "kind": "write_failed",
                    "role": self.role,
                    "request_id": job.request,
                    "error": f"{type(error).__name__}: {error}",
                })
                self._main_wake.set()
            else:
                elapsed = time.monotonic() - job.started
                logger.debug(f"Request {job.request} decoded and wrote in {elapsed:.2f}s")
                self.completed_jobs.put({
                    "kind": "completed",
                    "role": self.role,
                    "request_id": job.request,
                    "write_seconds": round(elapsed, 4),
                    "d2h_copy_seconds": job.copy_seconds,
                    **files,
                })
                self._main_wake.set()
            finally:
                job.video_frames = None
                job.audio_samples = None
                self._pinned_pool.release_video(job.video_buffer)
                self._pinned_pool.release_audio(job.audio_buffer)

    def _watch_stall(self):
        while self.running:
            time.sleep(STALL_CHECK_SECONDS)
            if not self.running:
                return
            if not self._busy and self._inflight_writes == 0:
                continue
            stalled = time.monotonic() - self.last_progress
            stall_timeout = self.config.engine_config.stall_timeout_seconds
            if stalled < stall_timeout:
                continue
            logger.error(
                f"Replica {self.role} made no progress for {stalled:.0f}s "
                f"(timeout {stall_timeout:.0f}s) on request {self._active_request_id}; "
                f"dumping every thread's stack and exiting with code {STALL_EXIT_CODE}"
            )
            faulthandler.dump_traceback()
            os._exit(STALL_EXIT_CODE)

    def _drain_writes(self):
        drained = False
        while True:
            try:
                event = self.completed_jobs.get_nowait()
            except queue.Empty:
                return drained
            self._inflight_writes -= 1
            self.last_progress = time.monotonic()
            self.connection.send(event)
            drained = True

    def _poll_control_idle(self):
        while self.connection.poll():
            message = self.connection.recv()
            kind = message.get("kind")
            if kind == "shutdown":
                self.running = False
                return None
            if kind == "cancel":
                continue
            if kind == "admit":
                return message
            raise RuntimeError(f"Replica {self.role} received unexpected control message {kind!r} while idle.")
        return None

    def _check_cancelled(self):
        while self.connection.poll():
            message = self.connection.recv()
            kind = message.get("kind")
            if kind == "shutdown":
                self.running = False
                self._cancel_requested = True
            elif kind == "cancel":
                if message.get("request_id") == self._active_request_id:
                    self._cancel_requested = True
            elif kind == "admit":
                raise RuntimeError(
                    f"Replica {self.role} received admit for request {message.get('request_id')} "
                    f"while still running request {self._active_request_id}."
                )
        if self._cancel_requested:
            raise _RequestCancelled()

    def _loop(self):
        while self.running:
            self._main_wake.clear()
            self._drain_writes()
            admit = self._poll_control_idle()
            if not self.running:
                break
            if admit is not None:
                self._execute_request(admit["request_id"], admit["settings"])
                continue
            multiprocessing.connection.wait(
                [self.connection, self._main_wake.read_fd], timeout=IDLE_SLEEP_SECONDS
            )

    def _execute_request(self, request_id, settings):
        self._busy = True
        self._active_request_id = request_id
        self._cancel_requested = False
        self.last_progress = time.monotonic()
        state = None
        payload = None
        try:
            worker_started = time.monotonic()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            begin_request(request_id, self.device)
            self._check_cancelled()
            if not self._copy_idle.is_set():
                logger.debug(
                    f"Request {request_id} on {self.role} waiting for prior D2H output copy to release GPU memory"
                )
                self._copy_idle.wait()
            prepare_started = time.monotonic()
            remote_image_capture = settings.image_path and should_forward_image_encoding(request_id)
            if settings.image_path:
                if remote_image_capture:
                    self.connection.send({
                        "kind": "profile_event",
                        "op": "image_begin",
                        "request_id": request_id,
                    })
                else:
                    begin_image_encoding(request_id)
            try:
                with span("prepare"), trace_span("stage", "prepare", device=self.device, sync=True, reset_peak=True) as meta:
                    state = self.replica.prepare(request_id, settings)
                    meta["num_frames"] = state.video_grid.num_frames
                    meta["latent_frames"] = state.video_grid.latent_frames
                    meta["video_tokens"] = state.video_grid.tokens
                    meta["audio_tokens"] = state.audio_grid.tokens
                    meta["resolved_duration_seconds"] = round(state.settings.duration_seconds, 4)
                    meta["actual_frame_duration_seconds"] = round(
                        state.video_grid.num_frames / self.config.engine_config.frame_rate, 4
                    )
                    meta["requested_duration_seconds"] = settings.duration_seconds
                    meta["has_image"] = bool(settings.image_path)
            finally:
                if settings.image_path:
                    if remote_image_capture:
                        self.connection.send({
                            "kind": "profile_event",
                            "op": "image_end",
                            "request_id": request_id,
                        })
                    else:
                        end_image_encoding(request_id)
            prepare_seconds = time.monotonic() - prepare_started
            self.last_progress = time.monotonic()

            stage1_started = time.monotonic()
            stage1_step_seconds = []
            stage1_reused_steps = 0
            done = False
            with trace_span("stage", "stage1_denoise", device=self.device, sync=True, reset_peak=True) as meta:
                meta["video_tokens"] = state.video_grid.tokens
                meta["audio_tokens"] = state.audio_grid.tokens
                while not done:
                    self._check_cancelled()
                    self._drain_writes()
                    step = state.step_index
                    if should_forward_begin(request_id, state.stage, step):
                        self.connection.send({
                            "kind": "profile_event",
                            "op": "begin",
                            "request_id": request_id,
                            "stage": state.stage,
                            "step": step,
                        })
                    step_started = time.monotonic()
                    done = self.replica.run_step(state)
                    stage1_step_seconds.append(time.monotonic() - step_started)
                    if state.step_reuse:
                        stage1_reused_steps += 1
                    if should_forward_end(request_id, state.stage, step):
                        self.connection.send({
                            "kind": "profile_event",
                            "op": "end",
                            "request_id": request_id,
                            "stage": state.stage,
                            "step": step,
                        })
                    self.last_progress = time.monotonic()
                meta["steps"] = len(stage1_step_seconds)
                meta["reused_steps"] = stage1_reused_steps
            stage1_total_seconds = time.monotonic() - stage1_started

            refinement_setup_seconds = 0.0
            stage2_step_seconds = []
            stage2_total_seconds = 0.0
            if settings.higher_resolution:
                self._check_cancelled()
                self._drain_writes()
                refine_setup_started = time.monotonic()
                with span("refine/upsample"), trace_span(
                    "stage", "refinement_setup", device=self.device, sync=True, reset_peak=True
                ) as meta:
                    self.replica.begin_refinement(state)
                    meta["refined_video_tokens"] = state.video_grid.tokens
                refinement_setup_seconds = time.monotonic() - refine_setup_started
                self.last_progress = time.monotonic()
                stage2_started = time.monotonic()
                done = False
                with trace_span("stage", "stage2_denoise", device=self.device, sync=True, reset_peak=True) as meta:
                    meta["video_tokens"] = state.video_grid.tokens
                    while not done:
                        self._check_cancelled()
                        self._drain_writes()
                        step_started = time.monotonic()
                        done = self.replica.run_step(state)
                        stage2_step_seconds.append(time.monotonic() - step_started)
                        self.last_progress = time.monotonic()
                    meta["steps"] = len(stage2_step_seconds)
                stage2_total_seconds = time.monotonic() - stage2_started

            self._check_cancelled()
            decode_started = time.monotonic()
            payload = self.replica.decode_payload(state)
            del state
            state = None

            with span("decode"), trace_span("stage", "decode", device=self.device, sync=True, reset_peak=True) as meta:
                video, audio = self.replica.decode(payload)
                meta["video_shape"] = list(video.shape)
                meta["audio_shape"] = list(audio.shape)
            del payload
            payload = None
            decode_seconds = time.monotonic() - decode_started

            telemetry_peak = end_request(self.device)
            ready_event = None
            if self.device.type == "cuda" and self.d2h_stream is not None:
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(self.device))
                video.record_stream(self.d2h_stream)
                audio.record_stream(self.d2h_stream)
            gpu_free_monotonic = time.monotonic()
            gpu_execution_seconds = round(gpu_free_monotonic - worker_started, 4)
            peak_allocated_gb = (
                round(torch.cuda.max_memory_allocated(self.device) / BYTES_PER_GB, 3)
                if self.device.type == "cuda"
                else None
            )
            peak_reserved_gb = (
                round(torch.cuda.max_memory_reserved(self.device) / BYTES_PER_GB, 3)
                if self.device.type == "cuda"
                else None
            )
            if telemetry_peak:
                if peak_allocated_gb is not None and telemetry_peak.get("peak_allocated_gb") is not None:
                    peak_allocated_gb = max(peak_allocated_gb, telemetry_peak["peak_allocated_gb"])
                if peak_reserved_gb is not None and telemetry_peak.get("peak_reserved_gb") is not None:
                    peak_reserved_gb = max(peak_reserved_gb, telemetry_peak["peak_reserved_gb"])
            self.last_progress = time.monotonic()

            while self._inflight_writes >= PINNED_POOL_LIMIT:
                self._drain_writes()
                if self._inflight_writes < PINNED_POOL_LIMIT:
                    break
                multiprocessing.connection.wait([self._main_wake.read_fd], timeout=IDLE_SLEEP_SECONDS)
                self._main_wake.clear()

            self._inflight_writes += 1
            self._copy_idle.clear()
            self.copy_queue.put(_CopyJob(
                request=request_id,
                output_name=settings.output_name,
                video=video,
                audio=audio,
                ready_event=ready_event,
            ))
            del video, audio
            release_lane(0, request_id, close_capture=False)
            self._busy = False
            self._active_request_id = 0
            self.connection.send({
                "kind": "gpu_free",
                "role": self.role,
                "request_id": request_id,
                "metrics": {
                    "role": self.role,
                    "device": str(self.device),
                    "worker_started_monotonic": worker_started,
                    "gpu_free_monotonic": gpu_free_monotonic,
                    "prepare_seconds": round(prepare_seconds, 4),
                    "stage1_total_seconds": round(stage1_total_seconds, 4),
                    "stage1_step_seconds": [round(t, 4) for t in stage1_step_seconds],
                    "stage1_reused_steps": stage1_reused_steps,
                    "refinement_setup_seconds": round(refinement_setup_seconds, 4),
                    "stage2_total_seconds": round(stage2_total_seconds, 4),
                    "stage2_step_seconds": [round(t, 4) for t in stage2_step_seconds],
                    "decode_seconds": round(decode_seconds, 4),
                    "gpu_execution_seconds": gpu_execution_seconds,
                    "peak_allocated_gb": peak_allocated_gb,
                    "peak_reserved_gb": peak_reserved_gb,
                    "peak_stage": telemetry_peak.get("peak_stage"),
                },
            })
        except _RequestCancelled:
            logger.info(f"Request {request_id} cancelled on {self.role}")
            state = None
            payload = None
            end_request(self.device)
            release_lane(0, request_id, close_capture=True)
            if PROFILING_ENABLED and not self.config.is_capture_owner:
                self.connection.send({"kind": "profile_event", "op": "finish", "request_id": request_id})
            release_device_memory(self.device)
            self._busy = False
            self._active_request_id = 0
            self.connection.send({
                "kind": "cancelled",
                "role": self.role,
                "request_id": request_id,
            })
        except Exception as error:
            logger.exception(f"Request {request_id} failed on {self.role}: {type(error).__name__}: {error}")
            error.__traceback__ = None
            state = None
            payload = None
            end_request(self.device)
            release_lane(0, request_id, close_capture=True)
            if PROFILING_ENABLED and not self.config.is_capture_owner:
                self.connection.send({"kind": "profile_event", "op": "finish", "request_id": request_id})
            release_device_memory(self.device)
            self._busy = False
            self._active_request_id = 0
            self.connection.send({
                "kind": "failed",
                "role": self.role,
                "request_id": request_id,
                "error": f"{type(error).__name__}: {error}",
            })

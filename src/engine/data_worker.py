import dataclasses
import faulthandler
import multiprocessing.connection
import os
import queue
import threading
import time
from typing import Optional
import torch

from src.config import EngineConfig
from src.device_memory import device_memory, release_device_memory
from src.engine.media import PINNED_POOL_LIMIT, PinnedOutputPool, WriteJob, copy_decoded_to_host, write_video_file
from src.engine.worker_utils import (
    IDLE_SLEEP_SECONDS,
    STALL_CHECK_SECONDS,
    STALL_EXIT_CODE,
    WakeSignal,
    configure_worker_threads,
    receive_control,
    verify_and_log_attention,
    worker_runtime_env,
)
from src.logging_utils import get_logger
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

logger = get_logger(__name__)


class _RequestCancelled(Exception):
    """Raised inside the worker between steps when the engine cancels the in-flight request."""


@dataclasses.dataclass
class _CopyJob:
    """One finished request's decoded tensors queued for the pinned host copy."""
    request_id: int
    output_name: str
    video: object
    audio: object
    ready_event: object = None
    timings: object = None
    decode_started: float = 0.0


@dataclasses.dataclass
class DataWorkerConfig:
    """Everything a data-parallel replica worker needs, handed over at spawn time."""
    role: str
    device_index: int
    checkpoint_dir: str
    results_dir: str
    engine_config: EngineConfig
    plan: FullStackPlan
    is_capture_owner: bool
    num_replicas: int
    use_shared_text_encoder: bool = False
    keep_text_encoder_on_gpu: Optional[bool] = False


def data_worker_main(connection, profile_connection, config):
    """Entry point of one independent data-parallel GPU replica process."""
    configure_worker_threads(max(2, config.num_replicas * 2))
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
        torch.cuda.set_device(self.device)
        # Data replicas decode one clip sequentially per worker, so fixed-tile conv autotuning
        # stays thread-safe and pays off across every temporal and spatial tile.
        torch.backends.cudnn.benchmark = True
        verify_and_log_attention(self.device)
        shared_text_encoder = None
        if self.config.use_shared_text_encoder:
            message = receive_control(
                self.connection, self.role, self.config.engine_config.startup_timeout_seconds
            )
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
                keep_text_encoder_on_gpu=self.config.keep_text_encoder_on_gpu,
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
            "runtime_env": worker_runtime_env(),
        })
        message = receive_control(
            self.connection, self.role, self.config.engine_config.startup_timeout_seconds
        )
        kind = message.get("kind")
        if kind == "shutdown":
            logger.info(f"The engine stopped {self.role} before it was started")
            self.running = False
            return
        if kind != "start":
            raise RuntimeError(f"{self.role} expected the engine's start message, got {kind!r}.")
        logger.debug(f"Replica {self.role} is ready on {self.device}.")

    def _start_background(self):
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
        try:
            self._drain_writes()
        except (BrokenPipeError, EOFError):
            pass
        self._pinned_pool.clear()
        if self.replica is not None and self.replica.text_encoder_stager is not None:
            self.replica.text_encoder_stager.close()

    def _profile_loop(self):
        """Process capture boundary notifications from sibling replicas with minimal latency."""
        torch.cuda.set_device(self.device)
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
        can admit the next request.
        """
        torch.cuda.set_device(self.device)
        while True:
            job = self.copy_queue.get()
            if job is None:
                return
            try:
                with span("d2h copy"):
                    t_copy_start = time.monotonic()
                    video_frames, audio_samples, video_buf, audio_buf = copy_decoded_to_host(
                        job.video,
                        job.audio,
                        self.d2h_stream,
                        self._pinned_pool,
                        ready_event=job.ready_event,
                    )
                    t_copy_end = time.monotonic()
            except BaseException as error:
                logger.exception(f"Request {job.request_id} failed while copying its output to host memory")
                self.completed_jobs.put({
                    "kind": "write_failed",
                    "role": self.role,
                    "request_id": job.request_id,
                    "error": f"{type(error).__name__}: {error}",
                })
                self._main_wake.set()
            else:
                if job.timings is not None:
                    job.timings["d2h_copy_s"] = round(t_copy_end - t_copy_start, 4)
                    job.timings["decode_plus_d2h_s"] = round(t_copy_end - job.decode_started, 4)
                self.write_queue.put(WriteJob(
                    request_id=job.request_id,
                    output_name=job.output_name,
                    video_frames=video_frames,
                    audio_samples=audio_samples,
                    started=time.monotonic(),
                    video_buffer=video_buf,
                    audio_buffer=audio_buf,
                    timings=job.timings,
                ))
            finally:
                job.video = None
                job.audio = None
                job.ready_event = None
                if self.copy_queue.empty():
                    self._copy_idle.set()

    def _write_loop(self):
        while True:
            job = self.write_queue.get()
            if job is None:
                return
            try:
                with span("write"):
                    t_write_start = time.monotonic()
                    output = write_video_file(
                        self.config.results_dir,
                        job.request_id,
                        job.output_name,
                        job.video_frames,
                        job.audio_samples,
                        self.config.engine_config.frame_rate,
                        self.replica.vocoder.config.output_sampling_rate,
                    )
                    t_write_end = time.monotonic()
            except BaseException as error:
                logger.exception(f"Request {job.request_id} failed while writing output video")
                self.completed_jobs.put({
                    "kind": "write_failed",
                    "role": self.role,
                    "request_id": job.request_id,
                    "error": f"{type(error).__name__}: {error}",
                })
                self._main_wake.set()
            else:
                elapsed = t_write_end - job.started
                if job.timings is not None:
                    job.timings["mux_write_s"] = round(t_write_end - t_write_start, 4)
                logger.debug(f"Request {job.request_id} wrote output video in {elapsed:.2f}s")
                self.completed_jobs.put({
                    "kind": "completed",
                    "role": self.role,
                    "request_id": job.request_id,
                    "timings": job.timings,
                    **output,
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
            activity = (
                f"on request {self._active_request_id}"
                if self._active_request_id
                else f"while draining {self._inflight_writes} background write(s)"
            )
            logger.error(
                f"Replica {self.role} made no progress for {stalled:.0f}s "
                f"(timeout {stall_timeout:.0f}s) {activity}; "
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
            self._check_cancelled()
            if not self._copy_idle.is_set():
                logger.debug(
                    f"Request {request_id} on {self.role} waiting for prior D2H output copy to release GPU memory"
                )
                self._copy_idle.wait()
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
                t_prepare_start = time.monotonic()
                with span("prepare"):
                    state = self.replica.prepare(request_id, settings)
                prepare_s = round(time.monotonic() - t_prepare_start, 4)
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
            self.last_progress = time.monotonic()

            t_s1_start = time.monotonic()
            done = False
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
                done = self.replica.run_step(state)
                if should_forward_end(request_id, state.stage, step):
                    self.connection.send({
                        "kind": "profile_event",
                        "op": "end",
                        "request_id": request_id,
                        "stage": state.stage,
                        "step": step,
                    })
                self.last_progress = time.monotonic()
            stage1_denoise_s = round(time.monotonic() - t_s1_start, 4)

            self._check_cancelled()
            self._drain_writes()
            t_s2_start = time.monotonic()
            with span("refine/upsample"):
                self.replica.begin_refinement(state)
            self.last_progress = time.monotonic()
            done = False
            while not done:
                self._check_cancelled()
                self._drain_writes()
                done = self.replica.run_step(state)
                self.last_progress = time.monotonic()
            stage2_refine_s = round(time.monotonic() - t_s2_start, 4)

            timings = {
                "worker_role": self.role,
                "device": str(self.device),
                "prepare_s": prepare_s,
                "stage1_denoise_s": stage1_denoise_s,
                "stage2_refine_s": stage2_refine_s,
                "denoise_total_s": round(stage1_denoise_s + stage2_refine_s, 4),
                "stage1_steps": state.stage1_total_steps,
                "residual_cache_reused_steps": state.stage1_reused_steps,
                "positive_prompt_cache_hit": state.positive_prompt_cache_hit,
                "negative_prompt_cache_hit": state.negative_prompt_cache_hit,
            }

            self._check_cancelled()
            payload = self.replica.decode_payload(state)
            del state
            state = None

            t_decode_start = time.monotonic()
            video, audio = self.replica.decode(payload)
            timings["decode_submit_s"] = round(time.monotonic() - t_decode_start, 4)
            del payload
            payload = None

            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(self.device))
            video.record_stream(self.d2h_stream)
            audio.record_stream(self.d2h_stream)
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
                request_id=request_id,
                output_name=settings.output_name,
                video=video,
                audio=audio,
                ready_event=ready_event,
                timings=timings,
                decode_started=t_decode_start,
            ))
            del video, audio
            release_lane(0, request_id, close_capture=False)
            self._busy = False
            self._active_request_id = 0
            self.connection.send({
                "kind": "gpu_free",
                "role": self.role,
                "request_id": request_id,
            })
        except _RequestCancelled:
            logger.info(f"Request {request_id} cancelled on {self.role}")
            state = None
            payload = None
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
            state = None
            payload = None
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

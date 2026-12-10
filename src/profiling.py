import contextlib
import os
import threading
import torch

from src.logging_utils import get_logger

logger = get_logger(__name__)

# The capture the driver asked for: the requests to measure, and which of their steps to collect.
ENV_REQUEST = "LTX_ENGINE_PROFILE_REQUEST"
ENV_LAST_REQUEST = "LTX_ENGINE_PROFILE_LAST_REQUEST"
ENV_STEPS = "LTX_ENGINE_PROFILE_STEPS"
_ENV_NAMES = (ENV_REQUEST, ENV_LAST_REQUEST, ENV_STEPS)


def parse_windows(spec):
    """Turn `8-12,24-` into the stage-0 step ranges to collect."""
    windows = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if part.endswith("-"):
                start, end = int(part[:-1]), None
            else:
                start, _, end = part.partition("-")
                start, end = int(start), int(end)
        except ValueError:
            raise ValueError(f"Capture window {part!r} is not `start-end` or `start-`.") from None
        if start < 0 or (end is not None and end < start):
            raise ValueError(f"Capture window {part!r} is not a step range; use `start-end` or `start-`.")
        if windows:
            previous_start, previous_end = windows[-1]
            if previous_end is None:
                raise ValueError(
                    f"Capture window {previous_start}- runs to the end of the request, so {part!r} "
                    "can never open."
                )
            if start <= previous_end:
                raise ValueError(
                    f"Capture windows {previous_start}-{previous_end} and {part} overlap or run "
                    "out of order, so the second would never open on its own first step."
                )
            if start == previous_end + 1:
                raise ValueError(
                    f"Capture windows {previous_start}-{previous_end} and {part} are adjacent with "
                    "no skipped steps between them; combine them into one window."
                )
        windows.append((start, end))
    if not windows:
        raise ValueError(f"No capture window in {spec!r}.")
    return tuple(windows)


def _requested_capture():
    present = [name for name in _ENV_NAMES if name in os.environ]
    if not present:
        return None
    if len(present) != len(_ENV_NAMES):
        raise ValueError(
            f"A profiling capture needs {', '.join(_ENV_NAMES[:-1])} and {_ENV_NAMES[-1]} set "
            f"together, but only {', '.join(present)} was set."
        )
    first = int(os.environ[ENV_REQUEST])
    last = int(os.environ[ENV_LAST_REQUEST])
    if first < 1:
        raise ValueError(f"{ENV_REQUEST} counts requests from 1, got {first}.")
    if last < first:
        raise ValueError(f"{ENV_LAST_REQUEST} is {last}, which is before the first request {first}.")
    return first, last, parse_windows(os.environ[ENV_STEPS])


_role = None
_capture_owner = False


def set_role(role, *, capture_owner=None):
    global _role, _capture_owner
    _role = role
    _capture_owner = (role == "front") if capture_owner is None else bool(capture_owner)


class _Capture:
    """The capture ranges coordinated across workers and concurrent measured requests."""

    def __init__(self, first, last, windows):
        self.first = first
        self.last = last
        self.windows = windows
        self._lock = threading.Condition()
        self._open = None
        self._count = 0
        self._captured = set()
        self._image_capture_open = False
        self._image_range_id = None
        self._start_to_index = {start: idx for idx, (start, _) in enumerate(windows)}
        self._end_to_index = {end: idx for idx, (_, end) in enumerate(windows) if end is not None}

    def begin(self, request, stage, step):
        """Open a capture range on the capture-owner worker, paired with its stop calls."""
        if _role is None:
            raise RuntimeError(
                "The engine is being profiled but this process never reported its role, so no "
                "worker can tell whether it owns the end of a capture range."
            )
        if not _capture_owner:
            return
        self._begin_unlocked(request, stage, step)

    def begin_image_encoding(self, request):
        if _role is None:
            raise RuntimeError(
                "The engine is being profiled but this process never reported its role, so no "
                "worker can tell whether it owns the end of a capture range."
            )
        if not _capture_owner or request != self.first:
            return
        with self._lock:
            if self._open is not None or self._image_capture_open:
                raise RuntimeError("Image-encoding capture overlapped another profiling range.")
            self._count += 1
            self._image_capture_open = True
            torch.cuda.profiler.start()
            self._image_range_id = torch.cuda.nvtx.range_start("image/reference_preparation")
            logger.info(
                f"Profiling capture range {self._count} (image preparation) opened at request {request}"
            )

    def end_image_encoding(self, request):
        if not _capture_owner or request != self.first:
            return
        with self._lock:
            if not self._image_capture_open:
                return
            if self._image_range_id is not None:
                torch.cuda.nvtx.range_end(self._image_range_id)
                self._image_range_id = None
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            self._image_capture_open = False
            self._lock.notify_all()
            logger.info(
                f"Profiling image-encoding capture range closed after request {request}"
            )

    def _begin_unlocked(self, request, stage, step):
        if stage != 0 or not self.first <= request <= self.last:
            return
        idx = self._start_to_index.get(step)
        if idx is None:
            return
        with self._lock:
            while self._image_capture_open:
                self._lock.wait()
            if self._open is not None:
                if self._open["window"] == idx:
                    self._open["participants"].add(request)
                    self._captured.add(request)
                    return
                raise RuntimeError(
                    f"Cannot open profiling capture window {idx + 1}/{len(self.windows)} at step "
                    f"{step} of request {request}: window {self._open['window'] + 1} is still "
                    "collecting, so the two ranges would overlap; increase the gap between "
                    "capture windows."
                )
            self._open = {
                "range": self._count + 1,
                "window": idx,
                "participants": {request},
                "ended": set(),
            }
            self._count += 1
            self._captured.add(request)
            # Collection opens before the step's range is opened, so that range is recorded whole
            # instead of from its first kernel.
            torch.cuda.profiler.start()
            logger.info(
                f"Profiling capture range {self._count} (window {idx + 1}/{len(self.windows)})"
                f" opened at stage {stage + 1} step {step} of request {request}"
            )

    def end(self, request, stage, step):
        """Record one request completing a window's end step and close once every participant has."""
        if not _capture_owner:
            return
        self._end_unlocked(request, stage, step)

    def _end_unlocked(self, request, stage, step):
        if stage != 0 or not self.first <= request <= self.last:
            return
        idx = self._end_to_index.get(step)
        if idx is None:
            return
        with self._lock:
            if self._open is None or self._open["window"] != idx:
                return
            self._open["ended"].add(request)
            self._maybe_close(self._open, f"stage {stage + 1} step {step} of request {request}")

    def _maybe_close(self, current, reason):
        if self.windows[current["window"]][1] is None:
            return
        if current["participants"] <= current["ended"]:
            self._close(current, reason)

    def _close(self, current, reason):
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        self._open = None
        logger.info(
            f"Profiling capture range {current['range']} (window {current['window'] + 1}/"
            f"{len(self.windows)}) closed after {reason}"
        )

    def finish(self, request):
        if not _capture_owner or not self.first <= request <= self.last:
            return
        with self._lock:
            current = self._open
            if current is not None and request in current["participants"]:
                current["participants"].discard(request)
                if not current["participants"]:
                    self._close(current, f"request {request} finished")
                else:
                    self._maybe_close(current, f"request {request} finished")
            if request not in self._captured:
                logger.error(
                    f"Measured request {request} finished without entering a profiling capture "
                    "range: none of its captured steps was reached, so the trace holds none of "
                    "its work."
                )


_requested = _requested_capture()
ENABLED = _requested is not None
_capture = _Capture(*_requested) if _requested is not None else None
_step_ranges = {}
_step_owners = {}
_NOTHING = contextlib.nullcontext()


def should_forward_begin(request, stage, step):
    return (
        ENABLED
        and not _capture_owner
        and stage == 0
        and _capture.first <= request <= _capture.last
        and step in _capture._start_to_index
    )


def should_forward_end(request, stage, step):
    return (
        ENABLED
        and not _capture_owner
        and stage == 0
        and _capture.first <= request <= _capture.last
        and step in _capture._end_to_index
    )


def record_remote_begin(request, stage, step):
    if ENABLED and _capture_owner:
        _capture._begin_unlocked(request, stage, step)


def record_remote_end(request, stage, step):
    if ENABLED and _capture_owner:
        _capture._end_unlocked(request, stage, step)


def record_remote_finish(request):
    if ENABLED and _capture_owner:
        _capture.finish(request)


def should_forward_image_encoding(request):
    return ENABLED and not _capture_owner and request == _capture.first


def record_remote_image_begin(request):
    if ENABLED and _capture_owner:
        _capture.begin_image_encoding(request)


def record_remote_image_end(request):
    if ENABLED and _capture_owner:
        _capture.end_image_encoding(request)


def begin_image_encoding(request):
    if ENABLED:
        _capture.begin_image_encoding(request)


def end_image_encoding(request):
    if ENABLED:
        _capture.end_image_encoding(request)


def span(name):
    if not ENABLED:
        return _NOTHING
    label = f"{_role}/{name}" if _role else name
    return torch.cuda.nvtx.range(label)


def mark(text):
    if ENABLED:
        torch.cuda.nvtx.mark(text)


def begin_step(lane, request, stage, step):
    if not ENABLED:
        return
    _capture.begin(request, stage, step)
    _step_owners[lane] = (request, stage, step)
    prefix = f"{_role}/l{lane}" if _role else f"l{lane}"
    _step_ranges[lane] = torch.cuda.nvtx.range_start(f"{prefix}/s{stage + 1}/step{step}")


def end_step(lane):
    if not ENABLED or lane not in _step_ranges:
        return
    torch.cuda.nvtx.range_end(_step_ranges.pop(lane))
    request, stage, step = _step_owners.pop(lane)
    _capture.end(request, stage, step)


def release_lane(lane, request, close_capture=True):
    if not ENABLED:
        return
    end_step(lane)
    if close_capture:
        finish_request(request)


def finish_request(request):
    if not ENABLED:
        return
    _capture.finish(request)

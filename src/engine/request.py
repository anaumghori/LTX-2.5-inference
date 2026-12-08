from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class GenerationRequest:
    """A generation request as a caller supplies it."""
    prompt: str
    duration_seconds: Optional[float] = None
    image_path: str = ""


@dataclass(frozen=True)
class GenerationResult:
    """The files one completed request produced."""
    request_id: int
    video_path: Path
    audio_path: Path
    frames: int
    duration_seconds: float

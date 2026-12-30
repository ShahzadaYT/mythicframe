"""Backend interface shared across iGPU, Vulkan/GGUF, and native CUDA engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


BESIDE_CHAT_MIB = 12000  # a render shares the card with a chat model only when this much is still free: a big card


def card_is_busy(card: dict, needed_mib: int) -> bool:
    """Whether a render has to wait. No reading: let the render decide."""
    free = card.get("vram_free_mib")
    return free is not None and (free < needed_mib or (bool(card.get("chat_model")) and free < BESIDE_CHAT_MIB))


class GpuBusy(RuntimeError):
    """Another program fills the graphics card right now. The render has not started and can be tried again."""

    def __init__(self, free_mib: int, needed_mib: int, chat: bool = False):
        self.needed_mib = needed_mib
        super().__init__(self.text(free_mib, needed_mib, chat))

    @staticmethod
    def text(free_mib: int, needed_mib: int, chat: bool = False) -> str:
        if chat:
            return "A chat model is on the graphics card. Starts by itself when that model is unloaded."
        return f"{free_mib / 1024:.1f} GB of the graphics card is free, {needed_mib / 1024:.0f} GB needed. Starts by itself when other programs let go."


@dataclass(frozen=True)
class GenerationRequest:
    """Typed generation input passed to any backend."""

    job_id: str
    task: str  # "t2v", "i2v", "t2i"
    prompt: str
    negative_prompt: str = ""
    width: int = 640
    height: int = 360
    duration_sec: float = 2.0
    fps: int = 24
    steps: int = 12
    seed: int = 42
    model_path: str | None = None
    architecture: str | None = None
    vae_path: str | None = None
    text_encoders: dict[str, str] | None = None
    lora_paths: list[str] | None = None
    start_image: str | None = None
    end_image: str | None = None
    reference_images: list[str] | None = None
    reference_model_path: str | None = None
    source_video: str | None = None  # a clip whose person is replaced by reference_images[0]
    source_start: float = 0.0
    context_video: str | None = None
    character_sheet: str | None = None
    audio_vae_path: str | None = None
    audio_encoder_path: str | None = None
    vision_encoder_path: str | None = None
    vocoder_path: str | None = None
    accel_profile: str = "balanced"
    inference_preset: dict | None = None
    hires_fix: bool = False
    finish_size: tuple[int, int] | None = None  # a clip is drawn at the size of its quality and enlarged to this while it is saved
    detail_files: tuple[str, str] | None = None  # RelayVSR's model and decoder: enlarge the clip with them, for more fine detail
    face_finder: str | None = None  # face_yolov8*.pt: small faces in a finished clip are drawn again in close-up
    title: str = ""


@dataclass(frozen=True)
class GenerationResult:
    """Output artifact produced by a backend."""

    backend: str
    media_path: Path
    contact_sheet_path: Path | None
    duration_sec: float
    render_ms: int
    provenance: dict = field(default_factory=dict)


class EngineBackend(ABC):
    """Abstract base class for pluggable generation backends."""

    name: str
    kind: str  # "cpu", "vulkan", "cuda"
    license: str
    required_vram_mib: int = 0

    @abstractmethod
    def probe(self) -> dict:
        """Report whether this backend is runnable on the current host."""

    @abstractmethod
    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> GenerationResult:
        """Execute a generation request and return the produced media path."""

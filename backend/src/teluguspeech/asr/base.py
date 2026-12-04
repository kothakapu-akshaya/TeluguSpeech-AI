"""Architecture-neutral ASR backend contract.

Only the information every supported architecture can produce lives here.
Family-specific details (Whisper generated-token diagnostics, CTC frame counts,
blank-token behaviour) travel in ``TranscriptionResult.diagnostics``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from teluguspeech.config import BackendConfig, InferenceConfig, ModelConfig


class ASRError(RuntimeError):
    """Raised when a research backend cannot load or transcribe."""


# Versioned timing boundaries. Legacy runs keep the historical boundary, which
# excludes final text decoding. New controlled runs use the end-to-end boundary.
TIMING_METHOD_LEGACY = "legacy.v1-excludes-decode"
TIMING_METHOD_E2E = "e2e.v1-includes-decode"


@dataclass(frozen=True)
class TranscriptionResult:
    """Common transcription output returned by every research backend."""

    hypothesis: str
    inference_s: float
    audio_duration_s: float
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class ASRBackend(Protocol):
    """Minimal interface shared by research ASR backends."""

    family: str
    timing_method: str
    model_cfg: ModelConfig
    inference_cfg: InferenceConfig
    backend_cfg: BackendConfig

    processor_load_s: float
    model_load_s: float

    @property
    def input_window_s(self) -> float | None:
        """Architectural input window, or ``None`` when unbounded."""

    @property
    def required_sample_rate(self) -> int:
        """Sample rate the backend expects."""

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> TranscriptionResult:
        ...

    def metadata(self) -> dict[str, Any]:
        ...

    def diagnostics(self) -> dict[str, Any]:
        ...

    def close(self) -> None:
        ...

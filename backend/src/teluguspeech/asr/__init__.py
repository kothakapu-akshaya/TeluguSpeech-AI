"""Reusable, architecture-neutral ASR research backends.

The production Whisper path lives in :mod:`teluguspeech.inference` and remains
the default. Importing this package is cheap: heavy model dependencies are
imported lazily inside each backend's ``load`` method.
"""

from __future__ import annotations

from teluguspeech.asr.artifacts import (
    ArtifactError,
    VerifiedArtifact,
    resolve_snapshot_dir,
    verify_artifact,
)
from teluguspeech.asr.base import (
    TIMING_METHOD_E2E,
    TIMING_METHOD_LEGACY,
    ASRBackend,
    ASRError,
    TranscriptionResult,
)
from teluguspeech.asr.registry import (
    SUPPORTED_FAMILIES,
    build_backend,
    build_backend_for_config,
    input_window_s,
)

__all__ = [
    "ASRBackend",
    "ASRError",
    "ArtifactError",
    "SUPPORTED_FAMILIES",
    "TIMING_METHOD_E2E",
    "TIMING_METHOD_LEGACY",
    "TranscriptionResult",
    "VerifiedArtifact",
    "build_backend",
    "build_backend_for_config",
    "input_window_s",
    "resolve_snapshot_dir",
    "verify_artifact",
]

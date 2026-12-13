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
from teluguspeech.asr.hybrid import (
    HybridBackend,
    ReconciliationConfig,
    reconcile_hypotheses,
    script_profile,
)
from teluguspeech.asr.registry import (
    SUPPORTED_FAMILIES,
    build_backend,
    build_backend_for_config,
    input_window_s,
)
from teluguspeech.asr.threading import (
    ThreadSettingError,
    configure_thread_settings,
    read_thread_settings,
    require_thread_settings,
)
from teluguspeech.asr.trusted_identities import (
    TRUSTED_IDENTITIES,
    TrustedIdentity,
    lookup_trusted_identity,
)

__all__ = [
    "ASRBackend",
    "ASRError",
    "ArtifactError",
    "HybridBackend",
    "ReconciliationConfig",
    "SUPPORTED_FAMILIES",
    "TIMING_METHOD_E2E",
    "TIMING_METHOD_LEGACY",
    "TRUSTED_IDENTITIES",
    "ThreadSettingError",
    "TranscriptionResult",
    "TrustedIdentity",
    "VerifiedArtifact",
    "build_backend",
    "build_backend_for_config",
    "configure_thread_settings",
    "input_window_s",
    "lookup_trusted_identity",
    "read_thread_settings",
    "reconcile_hypotheses",
    "require_thread_settings",
    "resolve_snapshot_dir",
    "script_profile",
    "verify_artifact",
]

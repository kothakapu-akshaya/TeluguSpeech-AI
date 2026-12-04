"""Explicit registry for opt-in research ASR backends.

Backend selection is always explicit through the configuration's ``backend``
block. There is no model-name sniffing, plugin discovery or dynamic import.
"""

from __future__ import annotations

from teluguspeech.asr.base import ASRBackend, ASRError, TranscriptionResult
from teluguspeech.config import BackendConfig, InferenceConfig, ModelConfig, RunConfig

SUPPORTED_FAMILIES = ("whisper", "wav2vec2_ctc")

# Architectural input windows. Whisper processes 30 s windows; Wav2Vec2 CTC
# has no equivalent fixed window.
_INPUT_WINDOWS: dict[str, float | None] = {
    "whisper": 30.0,
    "wav2vec2_ctc": None,
}


def input_window_s(backend_cfg: BackendConfig) -> float | None:
    try:
        return _INPUT_WINDOWS[backend_cfg.family]
    except KeyError as exc:  # pragma: no cover - guarded by config validation
        raise ASRError(f"unsupported backend family: {backend_cfg.family!r}") from exc


def build_backend(
    model_cfg: ModelConfig,
    inference_cfg: InferenceConfig,
    backend_cfg: BackendConfig,
    *,
    cache_dir: str | None = None,
) -> ASRBackend:
    """Construct the explicitly requested research backend."""
    family = backend_cfg.family
    if family == "whisper":
        from teluguspeech.asr.whisper import WhisperResearchBackend

        return WhisperResearchBackend.load(
            model_cfg, inference_cfg, backend_cfg, cache_dir=cache_dir
        )
    if family == "wav2vec2_ctc":
        from teluguspeech.asr.wav2vec2_ctc import Wav2Vec2CTCBackend

        return Wav2Vec2CTCBackend.load(
            model_cfg, inference_cfg, backend_cfg, cache_dir=cache_dir
        )
    raise ASRError(f"unsupported backend family: {family!r}")


def build_backend_for_config(
    config: RunConfig, *, cache_dir: str | None = None
) -> ASRBackend:
    if config.backend is None:
        raise ASRError("configuration does not select a research backend")
    return build_backend(
        config.model, config.inference, config.backend, cache_dir=cache_dir
    )


__all__ = [
    "ASRBackend",
    "ASRError",
    "SUPPORTED_FAMILIES",
    "TranscriptionResult",
    "build_backend",
    "build_backend_for_config",
    "input_window_s",
]

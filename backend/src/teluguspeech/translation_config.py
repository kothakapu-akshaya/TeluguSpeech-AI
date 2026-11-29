"""Runtime configuration for the optional translation worker.

All paths default under the current user's home directory; no username or
absolute home path is embedded in source. Values can be overridden with the
documented environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True)
class TranslationConfig:
    python: Path
    worker: Path
    models_dir: Path
    queue_wait_s: float
    inference_timeout_s: float
    worker_timeout_s: float
    max_text_chars: int
    chunk_chars: int
    max_chunks: int
    request_timeout_s: float
    max_body_bytes: int

    @classmethod
    def from_env(cls) -> TranslationConfig:
        package_dir = Path(__file__).resolve().parent
        return cls(
            python=_env_path("TELUGUSPEECH_TRANSLATE_PYTHON",
                             Path.home() / ".venvs" / "ts-translate" / "bin" / "python"),
            worker=_env_path("TELUGUSPEECH_TRANSLATE_WORKER",
                             package_dir / "translation_worker.py"),
            models_dir=_env_path("TELUGUSPEECH_TRANSLATE_MODELS_DIR",
                                 Path.home() / ".cache" / "teluguspeech-ai" / "models" / "indictrans2"),
            queue_wait_s=_env_float("TELUGUSPEECH_TRANSLATE_QUEUE_WAIT_S", 5.0),
            inference_timeout_s=_env_float("TELUGUSPEECH_TRANSLATE_INFERENCE_TIMEOUT_S", 90.0),
            worker_timeout_s=_env_float("TELUGUSPEECH_TRANSLATE_WORKER_TIMEOUT_S", 60.0),
            max_text_chars=_env_int("TELUGUSPEECH_TRANSLATE_MAX_TEXT_CHARS", 8000),
            chunk_chars=_env_int("TELUGUSPEECH_TRANSLATE_CHUNK_CHARS", 1000),
            max_chunks=_env_int("TELUGUSPEECH_TRANSLATE_MAX_CHUNKS", 12),
            request_timeout_s=_env_float("TELUGUSPEECH_TRANSLATE_REQUEST_TIMEOUT_S", 300.0),
            max_body_bytes=_env_int("TELUGUSPEECH_TRANSLATE_MAX_BODY_BYTES", 64 * 1024),
        )

    def readiness(self) -> dict:
        """Metadata only — never loads a model or opens a worker."""
        from .translation_protocol import MODELS

        artifacts = {}
        for key, spec in MODELS.items():
            directory = self.models_dir / spec.directory_name
            weight = directory / "model.safetensors"
            present = directory.is_dir() and weight.is_file()
            artifacts[key] = {
                "model_id": spec.model_id,
                "revision": spec.revision,
                "available": present,
                "weight_bytes": weight.stat().st_size if present else 0,
            }
        return {
            "environment_available": self.python.is_file(),
            "worker_script_available": self.worker.is_file(),
            "artifacts": artifacts,
        }

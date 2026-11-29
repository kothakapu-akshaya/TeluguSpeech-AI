"""Typed run configuration for the baseline evaluation.

A configuration file is the single source of truth for model identity,
inference recipe, and text normalization. The SHA-256 fingerprint of the
canonical JSON is written into every prediction run so that a result can be
traced back to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a run configuration is missing or invalid."""


_DTYPES = {"float32", "float16", "bfloat16"}
_TASKS = {"transcribe", "translate"}
_ON_TRUNCATION = {"error", "mark"}
_UNICODE_FORMS = {"NFC", "NFD", "NFKC", "NFKD"}


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    revision: str
    device: str = "cpu"
    dtype: str = "float32"
    local_files_only: bool = True

    def __post_init__(self) -> None:
        if not self.model_id or "/" not in self.model_id:
            raise ConfigError(f"model_id must look like 'owner/name', got {self.model_id!r}")
        if not self.revision:
            raise ConfigError("revision must be pinned (empty value is not reproducible)")
        if self.revision in {"main", "master", "latest"}:
            raise ConfigError(
                f"revision {self.revision!r} is a moving ref; pin a commit SHA for reproducibility"
            )
        if self.dtype not in _DTYPES:
            raise ConfigError(f"dtype must be one of {sorted(_DTYPES)}, got {self.dtype!r}")
        if not (self.device == "cpu" or self.device.startswith("cuda")):
            raise ConfigError(f"unsupported device {self.device!r}")


@dataclass(frozen=True)
class InferenceConfig:
    language: str = "te"
    task: str = "transcribe"
    num_beams: int = 1
    max_new_tokens: int = 440
    use_cache: bool = True
    target_sample_rate: int = 16000
    on_truncation: str = "error"

    def __post_init__(self) -> None:
        if not (2 <= len(self.language) <= 3 and self.language.isalpha()):
            raise ConfigError(f"language must be a 2-3 letter code, got {self.language!r}")
        if self.task not in _TASKS:
            raise ConfigError(f"task must be one of {sorted(_TASKS)}, got {self.task!r}")
        if self.num_beams < 1:
            raise ConfigError(f"num_beams must be >= 1, got {self.num_beams}")
        if self.max_new_tokens < 1:
            raise ConfigError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.target_sample_rate <= 0:
            raise ConfigError(f"target_sample_rate must be > 0, got {self.target_sample_rate}")
        if self.on_truncation not in _ON_TRUNCATION:
            raise ConfigError(
                f"on_truncation must be one of {sorted(_ON_TRUNCATION)}, got {self.on_truncation!r}"
            )


@dataclass(frozen=True)
class NormalizationConfig:
    unicode_form: str = "NFC"
    remove_zero_width: bool = True
    lowercase_latin: bool = True
    strip_punctuation: bool = True
    collapse_whitespace: bool = True
    cer_keep_spaces: bool = False

    def __post_init__(self) -> None:
        if self.unicode_form not in _UNICODE_FORMS:
            raise ConfigError(
                f"unicode_form must be one of {sorted(_UNICODE_FORMS)}, got {self.unicode_form!r}"
            )


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    inference: InferenceConfig
    normalization: NormalizationConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        if not isinstance(data, dict):
            raise ConfigError("configuration root must be a JSON object")
        unknown = set(data) - {"model", "inference", "normalization"}
        if unknown:
            raise ConfigError(f"unknown top-level configuration keys: {sorted(unknown)}")
        try:
            model = _build(ModelConfig, data.get("model"), "model")
            inference = _build(InferenceConfig, data.get("inference"), "inference")
            normalization = _build(NormalizationConfig, data.get("normalization"), "normalization")
        except ConfigError:
            raise
        except Exception as exc:  # dataclass TypeError for unknown/missing keys
            raise ConfigError(f"invalid configuration: {exc}") from exc
        return cls(model=model, inference=inference, normalization=normalization)

    @classmethod
    def from_json_file(cls, path: str | Path) -> RunConfig:
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"configuration file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
        return cls.from_dict(data)


def _build(cls: type, data: Any, label: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"'{label}' section must be a JSON object")
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"unknown keys in '{label}': {sorted(unknown)}")
    return cls(**data)

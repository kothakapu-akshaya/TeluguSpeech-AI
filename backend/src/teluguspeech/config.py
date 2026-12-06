"""Typed run configuration for the baseline evaluation.

A configuration file is the single source of truth for model identity,
inference recipe, and text normalization. The SHA-256 fingerprint of the
canonical JSON is written into every prediction run so that a result can be
traced back to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a run configuration is missing or invalid."""


_DTYPES = {"float32", "float16", "bfloat16"}
_TASKS = {"transcribe", "translate"}
_ON_TRUNCATION = {"error", "mark"}
_UNICODE_FORMS = {"NFC", "NFD", "NFKC", "NFKD"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FAMILIES = {"whisper", "wav2vec2_ctc"}
_SERIALIZATION_FORMATS = {"safetensors", "pytorch"}
_WHISPER_SETTINGS = {"decoding", "prompt_style"}
_CTC_SETTINGS = {"decoding", "blank_token_id", "word_delimiter", "on_unmapped"}
_DECODING = {"greedy"}
_PROMPT_STYLES = {"forced_ids", "language_task"}
_ON_UNMAPPED = {"error", "unk"}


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
class ArtifactConfig:
    """Expected identity of a single model weight artifact.

    Research backends are opt-in and require an explicit artifact contract so
    that the file loaded by the model loader is the file that was verified.
    Only ``safetensors`` is accepted; pickle weights are intentionally not
    allowed for newly configured research backends.
    """

    filename: str
    sha256: str
    size: int | None = None
    format: str = "safetensors"

    def __post_init__(self) -> None:
        if not self.filename or "/" in self.filename or "\\" in self.filename:
            raise ConfigError(f"artifact filename must be a plain file name, got {self.filename!r}")
        if self.filename in {".", ".."} or ".." in Path(self.filename).parts:
            raise ConfigError(f"artifact filename must not traverse paths, got {self.filename!r}")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise ConfigError("artifact sha256 must be 64 lowercase hexadecimal characters")
        if self.size is not None and self.size <= 0:
            raise ConfigError(f"artifact size must be positive, got {self.size}")
        if self.format not in _SERIALIZATION_FORMATS:
            raise ConfigError(
                f"artifact format must be one of {sorted(_SERIALIZATION_FORMATS)}, "
                f"got {self.format!r}"
            )
        if self.format == "pytorch" and self.size is None:
            raise ConfigError(
                "pytorch artifacts require an explicit size; the pickle header "
                "is not validated like a safetensors header"
            )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"filename": self.filename, "sha256": self.sha256}
        if self.size is not None:
            data["size"] = self.size
        data["format"] = self.format
        return data


@dataclass(frozen=True)
class BackendConfig:
    """Explicit, opt-in research backend selection."""

    family: str
    artifact: ArtifactConfig
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in _FAMILIES:
            raise ConfigError(f"backend family must be one of {sorted(_FAMILIES)}, got {self.family!r}")
        if not isinstance(self.artifact, ArtifactConfig):
            raise ConfigError("backend artifact must be an ArtifactConfig")
        if self.family == "wav2vec2_ctc" and self.artifact.format != "safetensors":
            raise ConfigError("wav2vec2_ctc backends require a safetensors artifact")
        if not isinstance(self.settings, dict):
            raise ConfigError("backend settings must be a JSON object")
        allowed = _WHISPER_SETTINGS if self.family == "whisper" else _CTC_SETTINGS
        unknown = set(self.settings) - allowed
        if unknown:
            raise ConfigError(
                f"unknown settings for backend {self.family!r}: {sorted(unknown)}"
            )
        if "decoding" in self.settings and self.settings["decoding"] not in _DECODING:
            raise ConfigError(
                f"backend decoding must be one of {sorted(_DECODING)}, "
                f"got {self.settings['decoding']!r}"
            )
        if self.family == "whisper":
            style = self.settings.get("prompt_style", "forced_ids")
            if style not in _PROMPT_STYLES:
                raise ConfigError(
                    f"prompt_style must be one of {sorted(_PROMPT_STYLES)}, got {style!r}"
                )
        else:
            blank = self.settings.get("blank_token_id")
            if blank is not None and (not isinstance(blank, int) or isinstance(blank, bool) or blank < 0):
                raise ConfigError(f"blank_token_id must be a non-negative integer, got {blank!r}")
            delimiter = self.settings.get("word_delimiter")
            if delimiter is not None and (not isinstance(delimiter, str) or not delimiter):
                raise ConfigError(f"word_delimiter must be a non-empty string, got {delimiter!r}")
            on_unmapped = self.settings.get("on_unmapped", "error")
            if on_unmapped not in _ON_UNMAPPED:
                raise ConfigError(
                    f"on_unmapped must be one of {sorted(_ON_UNMAPPED)}, got {on_unmapped!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "artifact": self.artifact.to_dict(),
            "settings": dict(self.settings),
        }


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    inference: InferenceConfig
    normalization: NormalizationConfig
    backend: BackendConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        # ``backend`` is omitted entirely when absent so that the canonical
        # JSON of every legacy configuration is byte-identical to before this
        # field existed. This preserves the historical baseline fingerprint.
        data: dict[str, Any] = {
            "model": asdict(self.model),
            "inference": asdict(self.inference),
            "normalization": asdict(self.normalization),
        }
        if self.backend is not None:
            data["backend"] = self.backend.to_dict()
        return data

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        if not isinstance(data, dict):
            raise ConfigError("configuration root must be a JSON object")
        unknown = set(data) - {"model", "inference", "normalization", "backend"}
        if unknown:
            raise ConfigError(f"unknown top-level configuration keys: {sorted(unknown)}")
        try:
            model = _build(ModelConfig, data.get("model"), "model")
            inference = _build(InferenceConfig, data.get("inference"), "inference")
            normalization = _build(NormalizationConfig, data.get("normalization"), "normalization")
            backend = (
                _build_backend(data["backend"]) if "backend" in data else None
            )
        except ConfigError:
            raise
        except Exception as exc:  # dataclass TypeError for unknown/missing keys
            raise ConfigError(f"invalid configuration: {exc}") from exc
        return cls(
            model=model,
            inference=inference,
            normalization=normalization,
            backend=backend,
        )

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


def _build_backend(data: Any) -> BackendConfig:
    if not isinstance(data, dict):
        raise ConfigError("'backend' section must be a JSON object")
    unknown = set(data) - {"family", "artifact", "settings"}
    if unknown:
        raise ConfigError(f"unknown keys in 'backend': {sorted(unknown)}")
    missing = {"family", "artifact"} - set(data)
    if missing:
        raise ConfigError(f"missing keys in 'backend': {sorted(missing)}")
    artifact_data = data["artifact"]
    if not isinstance(artifact_data, dict):
        raise ConfigError("'backend.artifact' must be a JSON object")
    artifact_unknown = set(artifact_data) - {"filename", "sha256", "size", "format"}
    if artifact_unknown:
        raise ConfigError(
            f"unknown keys in 'backend.artifact': {sorted(artifact_unknown)}"
        )
    artifact = _build(ArtifactConfig, artifact_data, "backend.artifact")
    return BackendConfig(
        family=data["family"],
        artifact=artifact,
        settings=data.get("settings") or {},
    )

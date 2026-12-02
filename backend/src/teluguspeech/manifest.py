"""Manifest and reference validation.

Manifests contain audio metadata only. Reference transcripts live in a
separate ``*.references.jsonl`` file, so the prediction path can be given the
manifest without ever opening the references. Unknown fields are rejected on
purpose: a stray ``reference`` key in a manifest fails validation instead of
silently leaking supervision into inference.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from teluguspeech.io_utils import read_jsonl

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}

MANIFEST_REQUIRED = {
    "utt_id",
    "audio_path",
    "dataset",
    "config",
    "split",
    "license",
    "duration_s",
}
MANIFEST_OPTIONAL = {
    "speaker_id",
    "gender",
    "category",
    "dataset_revision",
    "selection_rank",
    "notes",
}
MANIFEST_FIELDS = MANIFEST_REQUIRED | MANIFEST_OPTIONAL

REFERENCE_REQUIRED = {"utt_id", "reference"}
REFERENCE_OPTIONAL = {"expected_english_tokens"}
REFERENCE_FIELDS = REFERENCE_REQUIRED | REFERENCE_OPTIONAL


class ManifestError(ValueError):
    """Raised when a manifest or reference file violates the schema."""


@dataclass(frozen=True)
class ManifestRecord:
    utt_id: str
    audio_path: str
    dataset: str
    config: str
    split: str
    license: str
    duration_s: float
    speaker_id: str | None = None
    gender: str | None = None
    category: str | None = None
    dataset_revision: str | None = None
    selection_rank: int | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def audio_file(self, data_root: str | Path) -> Path:
        return Path(data_root) / self.audio_path


def _require_non_empty_string(record: dict[str, Any], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{where}: '{key}' must be a non-empty string")
    return value


def _validate_audio_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{where}: 'audio_path' must be a non-empty string")
    if "\\" in value:
        raise ManifestError(f"{where}: 'audio_path' must use forward slashes")
    pure = PurePosixPath(value)
    if pure.is_absolute():
        raise ManifestError(f"{where}: 'audio_path' must be relative, got {value!r}")
    if ".." in pure.parts:
        raise ManifestError(f"{where}: 'audio_path' must not contain '..', got {value!r}")
    if pure.suffix.lower() not in AUDIO_SUFFIXES:
        raise ManifestError(
            f"{where}: 'audio_path' has unsupported suffix {pure.suffix!r}; "
            f"expected one of {sorted(AUDIO_SUFFIXES)}"
        )
    return str(pure)


def validate_manifest_records(records: list[dict[str, Any]]) -> list[ManifestRecord]:
    if not records:
        raise ManifestError("manifest is empty")

    validated: list[ManifestRecord] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"manifest row {index + 1}"
        unknown = set(record) - MANIFEST_FIELDS
        if unknown:
            raise ManifestError(
                f"{where}: unknown field(s) {sorted(unknown)}; "
                "references belong in a separate *.references.jsonl file"
            )
        missing = MANIFEST_REQUIRED - set(record)
        if missing:
            raise ManifestError(f"{where}: missing required field(s) {sorted(missing)}")

        utt_id = _require_non_empty_string(record, "utt_id", where)
        if any(ch.isspace() for ch in utt_id):
            raise ManifestError(f"{where}: 'utt_id' must not contain whitespace")
        if utt_id in seen:
            raise ManifestError(f"{where}: duplicate utt_id {utt_id!r}")
        seen.add(utt_id)

        duration = record.get("duration_s")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise ManifestError(f"{where}: 'duration_s' must be a number")
        if not math.isfinite(float(duration)) or float(duration) <= 0:
            raise ManifestError(f"{where}: 'duration_s' must be finite and > 0")

        for key in ("dataset", "config", "split", "license"):
            _require_non_empty_string(record, key, where)

        speaker_id = record.get("speaker_id")
        if speaker_id is not None and (
            not isinstance(speaker_id, str) or not speaker_id.strip()
        ):
            raise ManifestError(f"{where}: 'speaker_id' must be a non-empty string or null")
        gender = record.get("gender")
        if gender is not None and (not isinstance(gender, str) or not gender.strip()):
            raise ManifestError(f"{where}: 'gender' must be a non-empty string or null")
        category = record.get("category")
        if category is not None and (
            not isinstance(category, str) or not category.strip()
        ):
            raise ManifestError(f"{where}: 'category' must be a non-empty string or null")
        revision = record.get("dataset_revision")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ManifestError(
                f"{where}: 'dataset_revision' must be a non-empty string or null"
            )
        rank = record.get("selection_rank")
        if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 0):
            raise ManifestError(f"{where}: 'selection_rank' must be a non-negative integer or null")
        notes = record.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise ManifestError(f"{where}: 'notes' must be a string or null")

        validated.append(
            ManifestRecord(
                utt_id=utt_id,
                audio_path=_validate_audio_path(record.get("audio_path"), where),
                dataset=record["dataset"],
                config=record["config"],
                split=record["split"],
                license=record["license"],
                duration_s=float(duration),
                speaker_id=speaker_id,
                gender=gender,
                category=category,
                dataset_revision=revision,
                selection_rank=rank,
                notes=notes,
            )
        )
    return validated


def load_manifest(path: str | Path) -> list[ManifestRecord]:
    return validate_manifest_records(read_jsonl(path))


def _validate_expected_tokens(value: Any, where: str) -> None:
    if not isinstance(value, list):
        raise ManifestError(f"{where}: 'expected_english_tokens' must be a list of strings")
    for index, token in enumerate(value):
        if not isinstance(token, str) or not token.strip() or token != token.strip():
            raise ManifestError(
                f"{where}: 'expected_english_tokens[{index}]' must be a non-empty "
                "string without surrounding whitespace"
            )


def load_reference_records(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load references with optional annotations, validating the shared schema."""
    records = read_jsonl(path)
    references: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        where = f"references row {index + 1}"
        unknown = set(record) - REFERENCE_FIELDS
        if unknown:
            raise ManifestError(f"{where}: unknown field(s) {sorted(unknown)}")
        missing = REFERENCE_REQUIRED - set(record)
        if missing:
            raise ManifestError(f"{where}: missing required field(s) {sorted(missing)}")
        utt_id = _require_non_empty_string(record, "utt_id", where)
        reference = record.get("reference")
        if not isinstance(reference, str) or not reference.strip():
            raise ManifestError(f"{where}: 'reference' must be a non-empty string")
        if "expected_english_tokens" in record:
            _validate_expected_tokens(record["expected_english_tokens"], where)
        if utt_id in references:
            raise ManifestError(f"{where}: duplicate utt_id {utt_id!r}")
        references[utt_id] = record
    if not references:
        raise ManifestError("references file is empty")
    return references


def load_references(path: str | Path) -> dict[str, str]:
    return {
        utt_id: record["reference"]
        for utt_id, record in load_reference_records(path).items()
    }


def missing_audio(records: list[ManifestRecord], data_root: str | Path) -> list[str]:
    return [record.utt_id for record in records if not record.audio_file(data_root).is_file()]


def manifest_summary(records: list[ManifestRecord]) -> dict[str, Any]:
    durations = [record.duration_s for record in records]
    speakers = [record.speaker_id for record in records if record.speaker_id]
    return {
        "utterances": len(records),
        "total_audio_s": round(sum(durations), 3),
        "mean_audio_s": round(sum(durations) / len(durations), 3),
        "datasets": dict(Counter(record.dataset for record in records)),
        "configs": dict(Counter(record.config for record in records)),
        "splits": dict(Counter(record.split for record in records)),
        "categories": dict(
            Counter(record.category for record in records if record.category)
        ),
        "speakers_with_metadata": len(set(speakers)),
        "speakers_missing_metadata": sum(1 for record in records if not record.speaker_id),
    }

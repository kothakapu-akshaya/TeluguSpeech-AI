"""Prepare and validate external independent evaluation datasets.

The helper reads a private metadata JSONL file and a directory of recordings,
then writes a transcript-free manifest, a separate references file and a
deterministic SHA-256 integrity record. Audio, references and metadata stay
outside the repository; only this reusable code and its synthetic tests are
published.

Structural validation is not an ethical approval. Consent, provenance and
approval for evaluation are explicit owner attestations recorded when the
dataset is frozen.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from teluguspeech.audio import AudioError, load_audio
from teluguspeech.config import NormalizationConfig
from teluguspeech.io_utils import read_jsonl, sha256_file, write_json, write_jsonl
from teluguspeech.manifest import (
    AUDIO_SUFFIXES,
    ManifestError,
    load_manifest,
    load_reference_records,
)
from teluguspeech.textnorm import normalize_text

SCHEMA_VERSION = 1
SPLITS = ("dev", "heldout")
CATEGORIES = ("clean", "conversational", "mixed")

SOURCE_REQUIRED = {
    "utt_id",
    "audio_path",
    "speaker_id",
    "split",
    "category",
    "reference",
}
SOURCE_OPTIONAL = {"expected_english_tokens", "notes"}
SOURCE_FIELDS = SOURCE_REQUIRED | SOURCE_OPTIONAL

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LIMITATION = (
    "Exact audio-hash duplicate checks and exact normalised reference-overlap "
    "checks cannot establish the absence of semantic overlap or training-data "
    "contamination."
)


class DatasetError(ValueError):
    """Raised when source metadata or a prepared dataset is invalid."""


@dataclass(frozen=True)
class SourceRecord:
    utt_id: str
    audio_path: str
    speaker_id: str
    split: str
    category: str
    reference: str
    expected_english_tokens: tuple[str, ...] = ()
    notes: str | None = None


@dataclass(frozen=True)
class PreparedDataset:
    manifest_path: Path
    references_path: Path
    integrity_path: Path
    integrity: dict[str, Any]


def _require_string(record: dict[str, Any], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where}: '{key}' must be a non-empty string")
    return value


def _validate_identifier(value: str, key: str, where: str) -> None:
    if not _IDENTIFIER.fullmatch(value):
        raise DatasetError(
            f"{where}: '{key}' must match {_IDENTIFIER.pattern!r}, got {value!r}"
        )
    if len(value) > 128:
        raise DatasetError(f"{where}: '{key}' is longer than 128 characters")


def _validate_audio_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where}: 'audio_path' must be a non-empty string")
    if "\\" in value:
        raise DatasetError(f"{where}: 'audio_path' must use forward slashes")
    pure = PurePosixPath(value)
    if pure.is_absolute():
        raise DatasetError(f"{where}: 'audio_path' must be relative, got {value!r}")
    if any(part in {"", ".", ".."} for part in pure.parts):
        raise DatasetError(f"{where}: 'audio_path' must not contain '.' or '..' parts")
    if pure.suffix.lower() not in AUDIO_SUFFIXES:
        raise DatasetError(
            f"{where}: 'audio_path' has unsupported suffix {pure.suffix!r}; "
            f"expected one of {sorted(AUDIO_SUFFIXES)}"
        )
    return str(pure)


def _validate_expected_tokens(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DatasetError(
            f"{where}: 'expected_english_tokens' must be a list of strings"
        )
    tokens: list[str] = []
    for index, token in enumerate(value):
        if not isinstance(token, str) or not token.strip() or token != token.strip():
            raise DatasetError(
                f"{where}: 'expected_english_tokens[{index}]' must be a non-empty "
                "string without surrounding whitespace"
            )
        tokens.append(token)
    return tuple(tokens)


def load_source_metadata(path: str | Path) -> list[SourceRecord]:
    """Read and validate a private source metadata JSONL file."""
    path = Path(path)
    if path.is_symlink():
        raise DatasetError(f"source metadata must not be a symlink: {path}")
    if not path.is_file():
        raise DatasetError(f"source metadata file not found: {path}")

    try:
        rows = read_jsonl(path)
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc
    if not rows:
        raise DatasetError(f"source metadata is empty: {path}")

    records: list[SourceRecord] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        where = f"metadata row {index + 1}"
        unknown = set(row) - SOURCE_FIELDS
        if unknown:
            raise DatasetError(f"{where}: unknown field(s) {sorted(unknown)}")
        missing = SOURCE_REQUIRED - set(row)
        if missing:
            raise DatasetError(f"{where}: missing required field(s) {sorted(missing)}")

        utt_id = _require_string(row, "utt_id", where)
        _validate_identifier(utt_id, "utt_id", where)
        if utt_id in seen:
            raise DatasetError(f"{where}: duplicate utt_id {utt_id!r}")
        seen.add(utt_id)

        speaker_id = _require_string(row, "speaker_id", where)
        _validate_identifier(speaker_id, "speaker_id", where)

        split = _require_string(row, "split", where)
        if split not in SPLITS:
            raise DatasetError(
                f"{where}: 'split' must be one of {list(SPLITS)}, got {split!r}"
            )
        category = _require_string(row, "category", where)
        if category not in CATEGORIES:
            raise DatasetError(
                f"{where}: 'category' must be one of {list(CATEGORIES)}, got {category!r}"
            )

        reference = _require_string(row, "reference", where)
        if "\x00" in reference:
            raise DatasetError(f"{where}: 'reference' must not contain NUL characters")

        tokens: tuple[str, ...] = ()
        if "expected_english_tokens" in row:
            tokens = _validate_expected_tokens(
                row["expected_english_tokens"], where
            )

        notes = row.get("notes")
        if notes is not None and (not isinstance(notes, str) or not notes.strip()):
            raise DatasetError(f"{where}: 'notes' must be a non-empty string or omitted")

        records.append(
            SourceRecord(
                utt_id=utt_id,
                audio_path=_validate_audio_path(row.get("audio_path"), where),
                speaker_id=speaker_id,
                split=split,
                category=category,
                reference=reference,
                expected_english_tokens=tokens,
                notes=notes,
            )
        )
    return records


def _resolve_audio_root(audio_root: str | Path) -> Path:
    root = Path(audio_root)
    if not root.is_dir():
        raise DatasetError(f"audio root is not a directory: {root}")
    return root.resolve(strict=True)


def _safe_audio_file(root: Path, audio_path: str, where: str) -> Path:
    candidate = root.joinpath(PurePosixPath(audio_path))
    current = root
    for part in PurePosixPath(audio_path).parts:
        current = current / part
        if current.is_symlink():
            raise DatasetError(f"{where}: refusing symlinked audio path {audio_path!r}")
    if not candidate.is_file():
        raise DatasetError(f"{where}: audio file not found: {audio_path!r}")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise DatasetError(f"{where}: cannot resolve audio path {audio_path!r}: {exc}") from exc
    if not resolved.is_relative_to(root):
        raise DatasetError(f"{where}: audio path escapes the audio root: {audio_path!r}")
    return candidate


def _load_and_hash_audio(
    root: Path, record: SourceRecord, where: str
) -> tuple[float, str]:
    path = _safe_audio_file(root, record.audio_path, where)
    try:
        audio = load_audio(path, target_sr=16000)
    except AudioError as exc:
        raise DatasetError(f"{where}: unreadable or empty audio: {exc}") from exc
    if audio.duration_s <= 0:
        raise DatasetError(f"{where}: audio duration must be positive")
    return audio.duration_s, sha256_file(path)


def _build_manifest_rows(
    enriched: list[dict[str, Any]],
    *,
    dataset: str,
    config: str,
    license_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in enriched:
        record: SourceRecord = item["record"]
        row: dict[str, Any] = {
            "utt_id": record.utt_id,
            "audio_path": record.audio_path,
            "dataset": dataset,
            "config": config,
            "split": record.split,
            "license": license_id,
            "duration_s": round(item["duration_s"], 6),
            "speaker_id": record.speaker_id,
            "category": record.category,
        }
        if record.notes is not None:
            row["notes"] = record.notes
        rows.append(row)
    return rows


def _build_reference_rows(enriched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in enriched:
        record: SourceRecord = item["record"]
        row: dict[str, Any] = {"utt_id": record.utt_id, "reference": record.reference}
        if record.expected_english_tokens:
            row["expected_english_tokens"] = list(record.expected_english_tokens)
        rows.append(row)
    return rows


def _statistics(enriched: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [float(item["duration_s"]) for item in enriched]
    speakers = Counter(item["record"].speaker_id for item in enriched)
    categories = Counter(item["record"].category for item in enriched)
    splits = Counter(item["record"].split for item in enriched)

    category_by_split: dict[str, dict[str, int]] = {}
    speaker_by_split: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        items = [item for item in enriched if item["record"].split == split]
        category_by_split[split] = dict(
            sorted(Counter(item["record"].category for item in items).items())
        )
        speaker_by_split[split] = dict(
            sorted(Counter(item["record"].speaker_id for item in items).items())
        )

    return {
        "utterances": len(enriched),
        "speakers": len(speakers),
        "splits": dict(sorted(splits.items())),
        "categories": dict(sorted(categories.items())),
        "category_by_split": category_by_split,
        "speaker_by_split": speaker_by_split,
        "utterances_per_speaker": dict(sorted(speakers.items())),
        "duration_s": {
            "total": round(sum(durations), 6),
            "mean": round(sum(durations) / len(durations), 6),
            "min": round(min(durations), 6),
            "max": round(max(durations), 6),
        },
    }


def _validate_records(
    records: list[SourceRecord],
    audio_root: Path,
    *,
    normalization: NormalizationConfig,
    min_utterances: int,
    min_speakers: int,
    require_categories: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not records:
        raise DatasetError("dataset has no records")
    if len(records) < min_utterances:
        raise DatasetError(
            f"dataset has {len(records)} utterances; at least {min_utterances} required"
        )

    seen_ids: set[str] = set()
    by_audio_hash: dict[str, list[str]] = defaultdict(list)
    by_normalized: dict[str, list[tuple[str, str]]] = defaultdict(list)
    enriched: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        where = f"utterance {record.utt_id!r} (row {index + 1})"
        if record.utt_id in seen_ids:
            raise DatasetError(f"{where}: duplicate utt_id")
        seen_ids.add(record.utt_id)
        if record.split not in SPLITS:
            raise DatasetError(f"{where}: invalid split {record.split!r}")
        if record.category not in CATEGORIES:
            raise DatasetError(f"{where}: invalid category {record.category!r}")

        duration_s, audio_sha = _load_and_hash_audio(audio_root, record, where)
        normalized = normalize_text(record.reference, normalization)
        if not normalized:
            raise DatasetError(
                f"{where}: reference normalises to an empty string"
            )

        by_audio_hash[audio_sha].append(record.utt_id)
        by_normalized[normalized].append((record.utt_id, record.split))
        enriched.append(
            {
                "record": record,
                "duration_s": duration_s,
                "audio_sha256": audio_sha,
                "normalized_reference": normalized,
            }
        )

    duplicate_audio = {
        digest: ids for digest, ids in by_audio_hash.items() if len(ids) > 1
    }
    if duplicate_audio:
        groups = "; ".join(
            ", ".join(sorted(ids)) for ids in duplicate_audio.values()
        )
        raise DatasetError(f"exact duplicate audio detected for: {groups}")

    overlaps = {
        normalized: refs
        for normalized, refs in by_normalized.items()
        if len({split for _, split in refs}) > 1
    }
    if overlaps:
        groups = "; ".join(
            ", ".join(sorted(utt_id for utt_id, _ in refs))
            for refs in overlaps.values()
        )
        raise DatasetError(
            "normalised reference overlap between development and held-out: " + groups
        )

    splits = Counter(record.split for record in records)
    missing_splits = [split for split in SPLITS if splits.get(split, 0) == 0]
    if missing_splits:
        raise DatasetError(f"missing split(s): {missing_splits}")

    categories = Counter(record.category for record in records)
    missing_categories = [category for category in require_categories if not categories.get(category)]
    if missing_categories:
        raise DatasetError(f"missing required category/categories: {missing_categories}")

    enriched.sort(key=lambda item: item["record"].utt_id)
    stats = _statistics(enriched)
    if stats["speakers"] < min_speakers:
        raise DatasetError(
            f"dataset has {stats['speakers']} speakers; at least {min_speakers} required"
        )

    return enriched, stats


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    return payload.encode("utf-8")


def _validate_output_paths(
    outputs: dict[str, Path],
    *,
    metadata_path: Path,
    overwrite: bool,
) -> None:
    resolved = {label: path.resolve(strict=False) for label, path in outputs.items()}
    parents = {path.parent for path in resolved.values()}
    if len(parents) != 1:
        raise DatasetError(
            "manifest, references and integrity outputs must share one directory"
        )

    if len(set(resolved.values())) != len(resolved):
        raise DatasetError("output paths must be distinct")
    if metadata_path.resolve(strict=False) in resolved.values():
        raise DatasetError("an output path aliases the source metadata file")

    for label, path in outputs.items():
        if path.is_symlink():
            raise DatasetError(f"{label} output must not be a symlink: {path}")
        if path.exists() and path.is_dir():
            raise DatasetError(f"{label} output is a directory: {path}")

    integrity_path = outputs["integrity"]
    if integrity_path.exists():
        try:
            existing = json.loads(integrity_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(
                f"existing integrity file is unreadable; refusing to overwrite: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise DatasetError("existing integrity file is not a JSON object")
        if existing.get("frozen") is True:
            raise DatasetError(
                f"refusing to overwrite frozen dataset integrity: {integrity_path}"
            )

    if not overwrite:
        existing_outputs = [
            f"{label}={path}"
            for label, path in outputs.items()
            if path.exists()
        ]
        if existing_outputs:
            raise DatasetError(
                "output already exists (pass --overwrite only for non-frozen outputs): "
                + ", ".join(existing_outputs)
            )


def _ensure_no_audio_output_collision(
    enriched: list[dict[str, Any]], outputs: dict[str, Path]
) -> None:
    output_paths = {path.resolve(strict=False) for path in outputs.values()}
    for item in enriched:
        record: SourceRecord = item["record"]
        audio_path = Path(str(item["audio_file"])).resolve(strict=False)
        if audio_path in output_paths:
            raise DatasetError(
                f"output path aliases audio for utterance {record.utt_id!r}"
            )


def prepare_dataset(
    metadata_path: str | Path,
    audio_root: str | Path,
    *,
    manifest_path: str | Path,
    references_path: str | Path,
    integrity_path: str | Path,
    dataset: str,
    config: str,
    license_id: str,
    normalization: NormalizationConfig | None = None,
    overwrite: bool = False,
    min_utterances: int = 1,
    min_speakers: int = 1,
    require_categories: tuple[str, ...] = CATEGORIES,
) -> PreparedDataset:
    """Validate private inputs and write manifest, references and integrity files."""
    for label, value in (
        ("dataset", dataset),
        ("config", config),
        ("license", license_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise DatasetError(f"{label} must be a non-empty string")
    if min_utterances < 1 or min_speakers < 1:
        raise DatasetError("min_utterances and min_speakers must be positive")
    unknown_categories = set(require_categories) - set(CATEGORIES)
    if unknown_categories:
        raise DatasetError(f"unknown required categories: {sorted(unknown_categories)}")

    normalization = normalization or NormalizationConfig()
    metadata_path = Path(metadata_path)
    audio_root_path = _resolve_audio_root(audio_root)
    outputs = {
        "manifest": Path(manifest_path),
        "references": Path(references_path),
        "integrity": Path(integrity_path),
    }

    if not metadata_path.is_file():
        raise DatasetError(f"source metadata file not found: {metadata_path}")
    source_sha = sha256_file(metadata_path)
    records = load_source_metadata(metadata_path)
    _validate_output_paths(outputs, metadata_path=metadata_path, overwrite=overwrite)

    enriched, stats = _validate_records(
        records,
        audio_root_path,
        normalization=normalization,
        min_utterances=min_utterances,
        min_speakers=min_speakers,
        require_categories=tuple(require_categories),
    )
    for item in enriched:
        item["audio_file"] = audio_root_path / PurePosixPath(item["record"].audio_path)
    _ensure_no_audio_output_collision(enriched, outputs)

    manifest_rows = _build_manifest_rows(
        enriched, dataset=dataset, config=config, license_id=license_id
    )
    reference_rows = _build_reference_rows(enriched)

    manifest_bytes = _jsonl_bytes(manifest_rows)
    references_bytes = _jsonl_bytes(reference_rows)
    integrity: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "config": config,
        "license": license_id,
        "normalization": normalization.__dict__.copy(),
        "source": {"metadata_sha256": source_sha},
        "artifacts": {
            "manifest": {
                "file": outputs["manifest"].name,
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            },
            "references": {
                "file": outputs["references"].name,
                "sha256": hashlib.sha256(references_bytes).hexdigest(),
            },
        },
        "audio": [
            {
                "utt_id": item["record"].utt_id,
                "audio_path": item["record"].audio_path,
                "sha256": item["audio_sha256"],
                "duration_s": round(item["duration_s"], 6),
            }
            for item in enriched
        ],
        "statistics": stats,
        "structurally_valid": True,
        "attestation": {
            "consent_verified": False,
            "provenance_verified": False,
            "approved_for_evaluation": False,
        },
        "frozen": False,
        "limitations": [_LIMITATION],
    }

    write_jsonl(outputs["manifest"], manifest_rows)
    write_jsonl(outputs["references"], reference_rows)
    write_json(outputs["integrity"], integrity)
    return PreparedDataset(
        manifest_path=outputs["manifest"],
        references_path=outputs["references"],
        integrity_path=outputs["integrity"],
        integrity=integrity,
    )


def _read_integrity(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise DatasetError(f"integrity file must not be a symlink: {path}")
    if not path.is_file():
        raise DatasetError(f"integrity file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read integrity file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetError("integrity file must contain a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(
            f"unsupported integrity schema_version: {data.get('schema_version')!r}"
        )
    return data


def _artifact_path(integrity_path: Path, filename: Any, label: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise DatasetError(f"integrity {label} artifact has no file name")
    pure = PurePosixPath(filename)
    if pure.is_absolute() or len(pure.parts) != 1 or pure.parts[0] in {".", ".."}:
        raise DatasetError(f"integrity {label} artifact must be a plain file name")
    if "\\" in filename:
        raise DatasetError(f"integrity {label} artifact must use a plain file name")
    return integrity_path.parent / filename


def _normalization_from_integrity(integrity: dict[str, Any]) -> NormalizationConfig:
    data = integrity.get("normalization")
    if not isinstance(data, dict):
        raise DatasetError("integrity record has no normalization section")
    try:
        return NormalizationConfig(**data)
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"invalid normalization in integrity record: {exc}") from exc


def _records_from_prepared(
    manifest_path: Path,
    references_path: Path,
) -> tuple[list[SourceRecord], list[Any]]:
    try:
        manifest = load_manifest(manifest_path)
        references = load_reference_records(references_path)
    except (ManifestError, ValueError) as exc:
        raise DatasetError(str(exc)) from exc

    manifest_ids = {record.utt_id for record in manifest}
    reference_ids = set(references)
    if manifest_ids != reference_ids:
        missing_references = sorted(manifest_ids - reference_ids)
        extra_references = sorted(reference_ids - manifest_ids)
        raise DatasetError(
            "manifest/reference ID mismatch: "
            f"missing references={missing_references[:10]}, "
            f"references without manifest rows={extra_references[:10]}"
        )

    records: list[SourceRecord] = []
    for record in manifest:
        if not record.speaker_id:
            raise DatasetError(f"utterance {record.utt_id!r}: speaker_id is required")
        if not record.category:
            raise DatasetError(f"utterance {record.utt_id!r}: category is required")
        reference_row = references[record.utt_id]
        records.append(
            SourceRecord(
                utt_id=record.utt_id,
                audio_path=record.audio_path,
                speaker_id=record.speaker_id,
                split=record.split,
                category=record.category,
                reference=reference_row["reference"],
                expected_english_tokens=tuple(
                    reference_row.get("expected_english_tokens", [])
                ),
                notes=record.notes,
            )
        )
    return records, manifest


def validate_prepared_dataset(
    integrity_path: str | Path,
    audio_root: str | Path,
    *,
    metadata_path: str | Path | None = None,
    min_utterances: int = 1,
    min_speakers: int = 1,
    require_categories: tuple[str, ...] = CATEGORIES,
) -> dict[str, Any]:
    """Re-run structural checks and verify recorded SHA-256 integrity values."""
    integrity_path = Path(integrity_path)
    integrity = _read_integrity(integrity_path)
    normalization = _normalization_from_integrity(integrity)
    artifacts = integrity.get("artifacts")
    if not isinstance(artifacts, dict):
        raise DatasetError("integrity record has no artifacts section")
    manifest_section = artifacts.get("manifest")
    references_section = artifacts.get("references")
    if not isinstance(manifest_section, dict) or not isinstance(references_section, dict):
        raise DatasetError("integrity record has no manifest/references artifacts")

    manifest_path = _artifact_path(
        integrity_path, manifest_section.get("file"), "manifest"
    )
    references_path = _artifact_path(
        integrity_path, references_section.get("file"), "references"
    )
    for label, path, section in (
        ("manifest", manifest_path, manifest_section),
        ("references", references_path, references_section),
    ):
        if not path.is_file():
            raise DatasetError(f"{label} artifact not found: {path}")
        actual = sha256_file(path)
        if actual != section.get("sha256"):
            raise DatasetError(
                f"{label} artifact SHA-256 mismatch: recorded {section.get('sha256')}, "
                f"actual {actual}"
            )

    if metadata_path is not None:
        metadata_path = Path(metadata_path)
        if not metadata_path.is_file():
            raise DatasetError(f"source metadata file not found: {metadata_path}")
        actual_metadata = sha256_file(metadata_path)
        recorded_metadata = integrity.get("source", {}).get("metadata_sha256")
        if actual_metadata != recorded_metadata:
            raise DatasetError(
                "source metadata SHA-256 mismatch: "
                f"recorded {recorded_metadata}, actual {actual_metadata}"
            )

    records, manifest = _records_from_prepared(manifest_path, references_path)
    enriched, stats = _validate_records(
        records,
        _resolve_audio_root(audio_root),
        normalization=normalization,
        min_utterances=min_utterances,
        min_speakers=min_speakers,
        require_categories=tuple(require_categories),
    )

    recorded_audio = integrity.get("audio")
    if not isinstance(recorded_audio, list):
        raise DatasetError("integrity record has no audio section")
    recorded_by_id = {
        item.get("utt_id"): item for item in recorded_audio if isinstance(item, dict)
    }
    if set(recorded_by_id) != {item["record"].utt_id for item in enriched}:
        raise DatasetError("integrity audio section does not match the manifest IDs")

    manifest_by_id = {record.utt_id: record for record in manifest}
    for item in enriched:
        utt_id = item["record"].utt_id
        recorded = recorded_by_id[utt_id]
        if recorded.get("sha256") != item["audio_sha256"]:
            raise DatasetError(f"audio SHA-256 mismatch for utterance {utt_id!r}")
        if recorded.get("audio_path") != item["record"].audio_path:
            raise DatasetError(f"audio path mismatch for utterance {utt_id!r}")
        if recorded.get("duration_s") != round(item["duration_s"], 6):
            raise DatasetError(f"audio duration mismatch for utterance {utt_id!r}")
        manifest_record = manifest_by_id[utt_id]
        if abs(manifest_record.duration_s - item["duration_s"]) > 1e-6:
            raise DatasetError(
                f"manifest duration does not match actual audio for utterance {utt_id!r}"
            )

    recorded_stats = integrity.get("statistics")
    if recorded_stats != stats:
        raise DatasetError("recorded dataset statistics do not match recomputed values")

    attestation = integrity.get("attestation")
    if not isinstance(attestation, dict):
        attestation = {}
    consent = attestation.get("consent_verified") is True
    provenance = attestation.get("provenance_verified") is True
    approved = attestation.get("approved_for_evaluation") is True
    frozen = integrity.get("frozen") is True

    return {
        "ok": True,
        "dataset": integrity.get("dataset"),
        "config": integrity.get("config"),
        "integrity_path": str(integrity_path),
        "artifact_sha256": {
            "manifest": manifest_section.get("sha256"),
            "references": references_section.get("sha256"),
        },
        "audio_files_verified": len(enriched),
        "duplicate_audio": 0,
        "cross_split_reference_overlap": 0,
        "statistics": stats,
        "structurally_valid": True,
        "frozen": frozen,
        "consent_and_provenance_verified": consent and provenance,
        "approved_for_evaluation": approved,
        "evaluation_ready": bool(
            frozen and consent and provenance and approved
        ),
        "limitations": list(integrity.get("limitations") or [_LIMITATION]),
    }


def freeze_dataset(
    integrity_path: str | Path,
    audio_root: str | Path,
    *,
    consent_verified: bool,
    provenance_verified: bool,
    approve_for_evaluation: bool,
    metadata_path: str | Path | None = None,
    min_utterances: int = 1,
    min_speakers: int = 1,
    require_categories: tuple[str, ...] = CATEGORIES,
) -> dict[str, Any]:
    """Freeze a validated dataset after recording explicit owner attestations."""
    if approve_for_evaluation and not (consent_verified and provenance_verified):
        raise DatasetError(
            "cannot approve a dataset for evaluation unless consent and provenance "
            "are explicitly verified"
        )

    integrity_path = Path(integrity_path)
    report = validate_prepared_dataset(
        integrity_path,
        audio_root,
        metadata_path=metadata_path,
        min_utterances=min_utterances,
        min_speakers=min_speakers,
        require_categories=require_categories,
    )
    if report["frozen"]:
        raise DatasetError(f"dataset is already frozen: {integrity_path}")

    integrity = _read_integrity(integrity_path)
    integrity["attestation"] = {
        "consent_verified": bool(consent_verified),
        "provenance_verified": bool(provenance_verified),
        "approved_for_evaluation": bool(approve_for_evaluation),
    }
    integrity["frozen"] = True
    write_json(integrity_path, integrity)
    return {
        **report,
        "frozen": True,
        "consent_and_provenance_verified": bool(
            consent_verified and provenance_verified
        ),
        "approved_for_evaluation": bool(approve_for_evaluation),
        "evaluation_ready": bool(
            consent_verified and provenance_verified and approve_for_evaluation
        ),
    }

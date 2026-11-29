"""Conservative, formatting-only transcript correction.

Design constraints
------------------
* The raw ASR hypothesis is never mutated. Correction writes a separate
  ``corrected_hypothesis`` field into a derived prediction artifact.
* No reference transcript, evaluation label, or reference file is accepted
  here. Correction receives written predictions, the audio manifest, and run
  metadata only.
* No model call, remote service, transliteration, lexical substitution, or
  spelling guess is performed.
* The only rule collapses runs of Unicode whitespace and strips the ends. It
  cannot change names, numbers, negation, entities, or any non-whitespace
  character. Evaluation normalization remains a separate scoring operation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from teluguspeech.io_utils import (
    read_jsonl,
    sha256_file,
    utc_now_iso,
    write_json,
    write_jsonl,
)
from teluguspeech.manifest import load_manifest

CORRECTION_VERSION = "stage3-format-v1"
PREDICTION_SCHEMA_VERSION = 1
CORRECTION_SCHEMA_VERSION = 1


class CorrectionError(ValueError):
    """Raised when a correction run cannot proceed safely."""


@dataclass(frozen=True)
class CorrectionRule:
    name: str
    description: str


RULES = (
    CorrectionRule(
        name="collapse_whitespace",
        description=(
            "Replace runs of Unicode whitespace with one ASCII space and strip "
            "leading/trailing whitespace. No non-whitespace character is changed."
        ),
    ),
)
RULE_NAMES = frozenset(rule.name for rule in RULES)


def _fingerprint() -> str:
    payload = {
        "version": CORRECTION_VERSION,
        "rules": [
            {"name": rule.name, "description": rule.description} for rule in RULES
        ],
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


CORRECTION_FINGERPRINT = _fingerprint()


def correct_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Return ``(corrected_text, edits)`` without changing lexical content.

    ``edits`` is an audit list of rule names and application counts. The rule
    count is 1 for each utterance whose text it modifies.
    """
    if not isinstance(text, str):
        raise CorrectionError(f"hypothesis must be str, got {type(text).__name__}")

    corrected = " ".join(text.split())
    if corrected == text:
        return corrected, []

    return corrected, [{"rule": "collapse_whitespace", "count": 1}]


def correct_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a new prediction record with raw and corrected text separated."""
    _validate_raw_record(record, where="prediction record")
    corrected, edits = correct_text(record["hypothesis"])

    result = dict(record)
    result["corrected_hypothesis"] = corrected
    result["correction"] = {
        "version": CORRECTION_VERSION,
        "fingerprint": CORRECTION_FINGERPRINT,
        "changed": bool(edits),
        "edits": edits,
    }
    return result


def run_correct(
    predictions_path: str | Path,
    manifest_path: str | Path,
    run_meta_path: str | Path,
    out_path: str | Path,
    *,
    meta_out: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate provenance, then write a corrected copy of raw predictions.

    The source prediction file is never modified. ``run_meta_path`` must match
    the source predictions' manifest SHA-256, config fingerprint, model
    identity, and status. The manifest and predictions must have exactly the
    same ``utt_id`` set.
    """
    predictions_path = Path(predictions_path)
    manifest_path = Path(manifest_path)
    run_meta_path = Path(run_meta_path)
    out_path = Path(out_path)
    meta_out = Path(meta_out) if meta_out is not None else out_path.with_suffix(".meta.json")

    protected = {
        predictions_path.resolve(),
        manifest_path.resolve(),
        run_meta_path.resolve(),
    }
    if out_path.resolve() == predictions_path.resolve():
        raise CorrectionError("refusing to overwrite the source predictions file")
    if out_path.resolve() in protected:
        raise CorrectionError("refusing to overwrite a correction input file")
    if out_path.exists() and not overwrite:
        raise CorrectionError(
            f"{out_path} already exists; pass --overwrite or choose a new --out"
        )
    if meta_out.resolve() in protected | {out_path.resolve()}:
        raise CorrectionError("correction metadata path collides with an artifact path")
    if meta_out.exists() and not overwrite:
        raise CorrectionError(
            f"{meta_out} already exists; pass --overwrite or choose a new --meta"
        )

    predictions = read_jsonl(predictions_path)
    if not predictions:
        raise CorrectionError(f"no predictions in {predictions_path}")

    manifest = load_manifest(manifest_path)
    manifest_ids = {record.utt_id for record in manifest}
    manifest_sha = sha256_file(manifest_path)

    by_id: dict[str, dict[str, Any]] = {}
    fingerprints: set[str] = set()
    model_pairs: set[tuple[str, str]] = set()
    for index, record in enumerate(predictions):
        where = f"predictions row {index + 1}"
        utt_id = _validate_raw_record(record, where=where)
        if utt_id in by_id:
            raise CorrectionError(f"{where}: duplicate utt_id {utt_id!r}")
        by_id[utt_id] = record
        fingerprints.add(record["config_fingerprint"])
        model_pairs.add((record["model_id"], record["model_revision"]))

    if len(fingerprints) != 1:
        raise CorrectionError(
            f"predictions contain multiple config fingerprints: {sorted(fingerprints)}"
        )
    if len(model_pairs) != 1:
        raise CorrectionError(
            f"predictions contain multiple model identities: {sorted(model_pairs)}"
        )

    missing = sorted(manifest_ids - set(by_id))
    extra = sorted(set(by_id) - manifest_ids)
    if missing:
        raise CorrectionError(
            f"{len(missing)} manifest utterance(s) have no prediction: "
            f"{', '.join(missing[:5])}"
            + (" ..." if len(missing) > 5 else "")
        )
    if extra:
        raise CorrectionError(
            f"{len(extra)} prediction(s) are not in the manifest: "
            f"{', '.join(extra[:5])}"
            + (" ..." if len(extra) > 5 else "")
        )

    config_fingerprint = next(iter(fingerprints))
    model_id, model_revision = next(iter(model_pairs))

    run_meta = _read_json_object(run_meta_path, label="run metadata")
    if run_meta.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise CorrectionError(
            "run metadata schema_version is incompatible: "
            f"{run_meta.get('schema_version')!r}"
        )
    if run_meta.get("status") != "completed":
        raise CorrectionError(
            "correction requires a completed prediction run; "
            f"run status is {run_meta.get('status')!r}"
        )
    if run_meta.get("config_fingerprint") != config_fingerprint:
        raise CorrectionError("run metadata config fingerprint does not match predictions")

    manifest_meta = run_meta.get("manifest")
    if not isinstance(manifest_meta, dict):
        raise CorrectionError("run metadata is missing the manifest block")
    if manifest_meta.get("sha256") != manifest_sha:
        raise CorrectionError(
            "manifest SHA-256 does not match the run metadata; wrong manifest or run"
        )
    summary = manifest_meta.get("summary")
    if (
        isinstance(summary, dict)
        and "utterances" in summary
        and summary["utterances"] != len(manifest)
    ):
        raise CorrectionError(
            "manifest utterance count does not match the run metadata summary"
        )

    recorded_predictions_file = run_meta.get("predictions_file")
    if recorded_predictions_file and recorded_predictions_file != predictions_path.name:
        raise CorrectionError(
            "run metadata predictions_file does not match the supplied predictions file"
        )

    model_meta = run_meta.get("model")
    model_metadata_present = isinstance(model_meta, dict) and bool(model_meta)
    if model_metadata_present and (
        model_meta.get("model_id") != model_id
        or model_meta.get("model_revision") != model_revision
    ):
        raise CorrectionError(
            "run metadata model identity does not match the prediction rows"
        )

    source_sha = sha256_file(predictions_path)
    corrected_records: list[dict[str, Any]] = []
    changed_ids: list[str] = []
    edits_by_rule = dict.fromkeys(sorted(RULE_NAMES), 0)
    for record in predictions:
        corrected = correct_record(record)
        corrected_records.append(corrected)
        if corrected["correction"]["changed"]:
            changed_ids.append(record["utt_id"])
        for edit in corrected["correction"]["edits"]:
            edits_by_rule[edit["rule"]] += int(edit["count"])

    write_jsonl(out_path, corrected_records)

    result: dict[str, Any] = {
        "schema_version": CORRECTION_SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "correction_version": CORRECTION_VERSION,
        "correction_fingerprint": CORRECTION_FINGERPRINT,
        "rules": [
            {"name": rule.name, "description": rule.description} for rule in RULES
        ],
        "source_predictions": str(predictions_path),
        "source_predictions_sha256": source_sha,
        "output_predictions": str(out_path),
        "output_predictions_sha256": sha256_file(out_path),
        "meta_file": str(meta_out),
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "utterances": len(manifest),
        },
        "run_meta": {
            "path": str(run_meta_path),
            "sha256": sha256_file(run_meta_path),
            "status": run_meta.get("status"),
            "config_fingerprint": run_meta.get("config_fingerprint"),
            "model_metadata_present": model_metadata_present,
            "model_source": (
                "run_meta_and_prediction_rows"
                if model_metadata_present
                else "prediction_rows"
            ),
        },
        "model": {
            "model_id": model_id,
            "model_revision": model_revision,
        },
        "utterances": len(corrected_records),
        "changed_utterances": len(changed_ids),
        "changed_utterance_ids": changed_ids,
        "edits_by_rule": edits_by_rule,
    }
    write_json(meta_out, result)
    return result


def _validate_raw_record(record: dict[str, Any], *, where: str) -> str:
    if not isinstance(record, dict):
        raise CorrectionError(f"{where}: expected a JSON object")

    if record.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise CorrectionError(
            f"{where}: unsupported prediction schema_version "
            f"{record.get('schema_version')!r}"
        )

    utt_id = record.get("utt_id")
    if not isinstance(utt_id, str) or not utt_id:
        raise CorrectionError(f"{where}: 'utt_id' must be a non-empty string")

    hypothesis = record.get("hypothesis")
    if not isinstance(hypothesis, str):
        raise CorrectionError(f"{where}: 'hypothesis' must be a string")

    leaked = [key for key in record if key.startswith("reference")]
    if leaked:
        raise CorrectionError(
            f"{where}: prediction contains reference field(s) {leaked}; "
            "references must never enter the correction path"
        )

    if "corrected_hypothesis" in record or "correction" in record:
        raise CorrectionError(
            f"{where}: source predictions already contain correction fields; "
            "correct the raw prediction artifact instead"
        )

    truncated = record.get("truncated", False)
    if not isinstance(truncated, bool):
        raise CorrectionError(f"{where}: 'truncated' must be a boolean")
    if truncated:
        raise CorrectionError(
            f"{where}: truncated hypothesis cannot be corrected safely"
        )

    fingerprint = record.get("config_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise CorrectionError(f"{where}: 'config_fingerprint' must be a non-empty string")
    model_id = record.get("model_id")
    model_revision = record.get("model_revision")
    if not isinstance(model_id, str) or not model_id:
        raise CorrectionError(f"{where}: 'model_id' must be a non-empty string")
    if not isinstance(model_revision, str) or not model_revision:
        raise CorrectionError(f"{where}: 'model_revision' must be a non-empty string")

    return utt_id


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CorrectionError(f"{label} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CorrectionError(f"{label} is not valid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CorrectionError(f"{label} must be a JSON object: {path}")
    return value

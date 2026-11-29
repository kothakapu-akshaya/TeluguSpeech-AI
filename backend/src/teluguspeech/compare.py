"""Controlled baseline-versus-corrected evaluation.

This module reads one corrected prediction artifact that contains both the raw
``hypothesis`` and the derived ``corrected_hypothesis``. It scores both against
the same references with the same normalization, joins on exact utterance IDs,
and reports signed deltas. References are opened only here, after correction is
finished.

Delta orientation is always ``corrected - baseline``: a negative WER or CER
delta means fewer errors and is beneficial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from teluguspeech.config import NormalizationConfig
from teluguspeech.correction import (
    CORRECTION_FINGERPRINT,
    CORRECTION_VERSION,
    PREDICTION_SCHEMA_VERSION,
    RULE_NAMES,
    RULES,
)
from teluguspeech.io_utils import read_jsonl, utc_now_iso, write_json
from teluguspeech.manifest import load_references
from teluguspeech.metrics import aggregate_scores, score_pair

SCHEMA_VERSION = 1
COMPARISON_TOLERANCE = 1e-12


class CompareError(ValueError):
    """Raised when a baseline/corrected comparison is not safe or well formed."""


def classify_change(
    baseline_wer: float,
    baseline_cer: float,
    corrected_wer: float,
    corrected_cer: float,
    *,
    tolerance: float = COMPARISON_TOLERANCE,
) -> str:
    """Classify a metric change without calling a tie an improvement.

    ``improved`` means WER fell while CER did not rise, or WER was unchanged
    while CER fell. ``regressed`` is the symmetric case. If one metric improves
    and the other worsens, the result is ``mixed`` rather than being labeled an
    improvement.
    """
    values = (baseline_wer, baseline_cer, corrected_wer, corrected_cer)
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in values
    ):
        raise CompareError("WER/CER values must be numeric")

    delta_wer = corrected_wer - baseline_wer
    delta_cer = corrected_cer - baseline_cer

    wer_better = delta_wer < -tolerance
    wer_worse = delta_wer > tolerance
    cer_better = delta_cer < -tolerance
    cer_worse = delta_cer > tolerance

    if (wer_better and not cer_worse) or (cer_better and not wer_worse):
        return "improved"
    if (wer_worse and not cer_better) or (cer_worse and not wer_better):
        return "regressed"
    if not wer_better and not wer_worse and not cer_better and not cer_worse:
        return "unchanged"
    return "mixed"


def count_statuses(statuses: list[str]) -> dict[str, int]:
    counts = {"improved": 0, "regressed": 0, "unchanged": 0, "mixed": 0}
    for status in statuses:
        if status not in counts:
            raise CompareError(f"unknown comparison status {status!r}")
        counts[status] += 1
    counts["total"] = len(statuses)
    return counts


def run_compare(
    predictions_path: str | Path,
    references_path: str | Path,
    out_path: str | Path,
    normalization: NormalizationConfig,
) -> dict[str, Any]:
    """Compare raw and corrected hypotheses on an exact, shared utterance set."""
    predictions_path = Path(predictions_path)
    references_path = Path(references_path)
    out_path = Path(out_path)

    if out_path.resolve() in {predictions_path.resolve(), references_path.resolve()}:
        raise CompareError("refusing to overwrite a comparison input file")

    predictions = read_jsonl(predictions_path)
    if not predictions:
        raise CompareError(f"no predictions in {predictions_path}")

    by_id, changed_ids = _validate_corrected_predictions(predictions)
    references = load_references(references_path)

    missing_predictions = sorted(set(references) - set(by_id))
    missing_references = sorted(set(by_id) - set(references))
    if missing_predictions:
        raise CompareError(
            f"{len(missing_predictions)} reference(s) have no prediction: "
            f"{', '.join(missing_predictions[:5])}"
            + (" ..." if len(missing_predictions) > 5 else "")
        )
    if missing_references:
        raise CompareError(
            f"{len(missing_references)} prediction(s) have no reference: "
            f"{', '.join(missing_references[:5])}"
            + (" ..." if len(missing_references) > 5 else "")
        )

    per_utterance: list[dict[str, Any]] = []
    baseline_scores: list[dict[str, Any]] = []
    corrected_scores: list[dict[str, Any]] = []
    statuses: list[str] = []
    rule_utterances = dict.fromkeys(sorted(RULE_NAMES), 0)
    rule_applications = dict.fromkeys(sorted(RULE_NAMES), 0)

    for utt_id, record in by_id.items():
        reference = references[utt_id]
        baseline = score_pair(
            reference,
            record["hypothesis"],
            normalization,
            utt_id=utt_id,
        )
        corrected = score_pair(
            reference,
            record["corrected_hypothesis"],
            normalization,
            utt_id=utt_id,
        )
        baseline_scores.append(baseline)
        corrected_scores.append(corrected)

        delta_wer = corrected["wer"] - baseline["wer"]
        delta_cer = corrected["cer"] - baseline["cer"]
        status = classify_change(
            baseline["wer"],
            baseline["cer"],
            corrected["wer"],
            corrected["cer"],
        )
        statuses.append(status)

        edits = record["correction"]["edits"]
        seen_rules: set[str] = set()
        for edit in edits:
            rule = edit["rule"]
            rule_applications[rule] += int(edit["count"])
            seen_rules.add(rule)
        for rule in seen_rules:
            rule_utterances[rule] += 1

        per_utterance.append(
            {
                "utt_id": utt_id,
                "baseline": _metric_subset(baseline),
                "corrected": _metric_subset(corrected),
                "delta_wer": delta_wer,
                "delta_cer": delta_cer,
                "delta_wer_pp": 100.0 * delta_wer,
                "delta_cer_pp": 100.0 * delta_cer,
                "status": status,
                "correction_changed": record["correction"]["changed"],
                "edits": edits,
            }
        )

    baseline_corpus = aggregate_scores(baseline_scores)
    corrected_corpus = aggregate_scores(corrected_scores)
    delta_wer = corrected_corpus["wer"] - baseline_corpus["wer"]
    delta_cer = corrected_corpus["cer"] - baseline_corpus["cer"]
    overall_status = classify_change(
        baseline_corpus["wer"],
        baseline_corpus["cer"],
        corrected_corpus["wer"],
        corrected_corpus["cer"],
    )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "predictions_file": str(predictions_path),
        "references_file": str(references_path),
        "normalization": normalization.__dict__.copy(),
        "correction": {
            "version": CORRECTION_VERSION,
            "fingerprint": CORRECTION_FINGERPRINT,
            "changed_utterances": len(changed_ids),
            "changed_utterance_ids": changed_ids,
        },
        "corpus": {
            "utterances": len(per_utterance),
            "baseline": baseline_corpus,
            "corrected": corrected_corpus,
            "delta_wer": delta_wer,
            "delta_cer": delta_cer,
            "delta_wer_pp": 100.0 * delta_wer,
            "delta_cer_pp": 100.0 * delta_cer,
            "overall_status": overall_status,
        },
        "per_utterance": per_utterance,
        "counts": count_statuses(statuses),
        "rules": {
            "definitions": [
                {"name": rule.name, "description": rule.description} for rule in RULES
            ],
            "utterances_affected": rule_utterances,
            "applications": rule_applications,
        },
        "validation": {
            "predictions": len(predictions),
            "references": len(references),
            "duplicate_utt_ids": [],
            "missing_predictions": [],
            "missing_references": [],
            "malformed_rows": [],
        },
        "delta_orientation": (
            "corrected minus baseline; negative WER/CER is better (fewer errors)"
        ),
        "status_definition": (
            "improved: WER falls and CER does not rise, or WER is unchanged and "
            "CER falls; regressed: the symmetric case; mixed: one metric improves "
            "while the other worsens; unchanged: neither changes within 1e-12"
        ),
        "exploratory_only": True,
        "limitations": [
            "12-utterance FLEURS te_in test subset selected systematically, not randomly",
            "4 of 12 utterances overlap the Stage 2A smoke sample",
            "FLEURS test data is listed among the model authors' evaluation data",
            "read speech, not conversational Telugu-English code-switching",
            "formatting-only correction cannot repair lexical ASR errors",
        ],
    }

    model_info = _consistent_model_info(predictions)
    if model_info:
        result["model"] = model_info

    write_json(out_path, result)
    return result


def _validate_corrected_predictions(
    predictions: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    by_id: dict[str, dict[str, Any]] = {}
    changed_ids: list[str] = []

    for index, record in enumerate(predictions):
        where = f"predictions row {index + 1}"
        if not isinstance(record, dict):
            raise CompareError(f"{where}: expected a JSON object")

        if record.get("schema_version") != PREDICTION_SCHEMA_VERSION:
            raise CompareError(
                f"{where}: unsupported prediction schema_version "
                f"{record.get('schema_version')!r}"
            )

        utt_id = record.get("utt_id")
        if not isinstance(utt_id, str) or not utt_id:
            raise CompareError(f"{where}: 'utt_id' must be a non-empty string")
        if utt_id in by_id:
            raise CompareError(f"{where}: duplicate utt_id {utt_id!r}")

        hypothesis = record.get("hypothesis")
        corrected = record.get("corrected_hypothesis")
        if not isinstance(hypothesis, str):
            raise CompareError(f"{where}: 'hypothesis' must be a string")
        if not isinstance(corrected, str):
            raise CompareError(f"{where}: 'corrected_hypothesis' must be a string")

        leaked = [key for key in record if key.startswith("reference")]
        if leaked:
            raise CompareError(
                f"{where}: prediction contains reference field(s) {leaked}; "
                "references must never enter the prediction or correction artifact"
            )
        if record.get("truncated") is True:
            raise CompareError(
                f"{where}: truncated hypothesis cannot enter the controlled comparison"
            )

        correction = record.get("correction")
        if not isinstance(correction, dict):
            raise CompareError(f"{where}: missing correction metadata")
        if correction.get("version") != CORRECTION_VERSION:
            raise CompareError(
                f"{where}: unsupported correction version "
                f"{correction.get('version')!r}"
            )
        if correction.get("fingerprint") != CORRECTION_FINGERPRINT:
            raise CompareError(
                f"{where}: correction fingerprint does not match the implemented rules"
            )

        changed = correction.get("changed")
        if not isinstance(changed, bool):
            raise CompareError(f"{where}: correction 'changed' must be a boolean")
        if changed != (hypothesis != corrected):
            raise CompareError(
                f"{where}: correction 'changed' disagrees with the stored texts"
            )

        edits = correction.get("edits")
        if not isinstance(edits, list):
            raise CompareError(f"{where}: correction 'edits' must be a list")
        if changed and not edits:
            raise CompareError(
                f"{where}: changed correction has no auditable edits"
            )
        if not changed and edits:
            raise CompareError(
                f"{where}: unchanged correction lists edits"
            )

        for edit in edits:
            if not isinstance(edit, dict):
                raise CompareError(f"{where}: correction edit must be an object")
            unknown = set(edit) - {"rule", "count"}
            if unknown:
                raise CompareError(
                    f"{where}: correction edit has unknown field(s) {sorted(unknown)}"
                )
            rule = edit.get("rule")
            count = edit.get("count")
            if rule not in RULE_NAMES:
                raise CompareError(f"{where}: unknown correction rule {rule!r}")
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count <= 0
            ):
                raise CompareError(
                    f"{where}: correction edit count must be a positive integer"
                )

        by_id[utt_id] = record
        if changed:
            changed_ids.append(utt_id)

    return by_id, changed_ids


def _metric_subset(score: dict[str, Any]) -> dict[str, Any]:
    return {
        "wer": score["wer"],
        "cer": score["cer"],
        "wer_counts": score["wer_counts"],
        "cer_counts": score["cer_counts"],
        "reference_words": score["reference_words"],
        "reference_chars": score["reference_chars"],
    }


def _consistent_model_info(
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    pairs = {
        (record.get("model_id"), record.get("model_revision"))
        for record in predictions
    }
    if len(pairs) != 1:
        return {}
    model_id, revision = next(iter(pairs))
    if not model_id or not revision:
        return {}
    return {"model_id": model_id, "model_revision": revision}

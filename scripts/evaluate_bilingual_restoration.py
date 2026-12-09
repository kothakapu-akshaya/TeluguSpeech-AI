#!/usr/bin/env python3
"""Evaluate native-to-Latin transcript restoration on development predictions.

This script is text-only. It reads written predictions, development references
(scoring only), a private restoration index and an optional private Telugu
frequency vocabulary used as a protection safeguard. It never loads a model,
reads audio or touches the held-out/final evaluation set.

``--tune`` runs the small pre-registered 16-configuration grid and freezes a
research configuration under the approved safety constraints. The full grid,
including failures, is written to the private output. The component remains
disabled for production integration.

Usage:
    PYTHONPATH=backend/src python scripts/evaluate_bilingual_restoration.py \
        --predictions /path/to/dev/predictions.jsonl \
        --references /path/to/dev/references.jsonl \
        --index /path/to/private/bilingual_index.json \
        --protected-vocabulary /path/to/private/slr66_train_vocab.json \
        --out /path/to/bilingual_dev_evaluation.json \
        --audit-out /path/to/bilingual_dev_audit.json \
        --tune
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import time
from pathlib import Path
from typing import Any

from teluguspeech.config import NormalizationConfig
from teluguspeech.correction_bilingual import (
    BILINGUAL_VERSION,
    DEFAULT_RESTORATION_CONFIG,
    BilingualIndex,
    RestorationConfig,
    aggregate_restoration_counts,
    english_token_instances,
    restoration_alignment_counts,
    restore_text,
)
from teluguspeech.io_utils import read_jsonl, utc_now_iso, write_json
from teluguspeech.manifest import load_references
from teluguspeech.metrics import aggregate_scores, score_pair

SELECTION_MIN_PRECISION = 0.90
SELECTION_MIN_RECALL = 0.25
SELECTION_MAX_WER_REGRESSION_PP = 0.50
PRODUCTION_INTEGRATION = False

GRID_MARGINS = (0.5, 1.0, 1.5, 2.0)
GRID_MAX_REPLACEMENTS = (1, 3)
GRID_PROTECTION_THRESHOLDS = (0, 2)


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples_ms)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[p95_index], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _config_dict(config: RestorationConfig) -> dict[str, Any]:
    return {
        "margin": config.margin,
        "min_score": config.min_score,
        "max_replacements": config.max_replacements,
        "candidate_depth": config.candidate_depth,
        "weight_match": config.weight_match,
        "weight_frequency": config.weight_frequency,
        "weight_length": config.weight_length,
        "context_min_telugu_frequency": config.context_min_telugu_frequency,
        "fingerprint": config.fingerprint(),
    }


def _grid() -> list[RestorationConfig]:
    return [
        RestorationConfig(
            margin=margin,
            max_replacements=max_replacements,
            context_min_telugu_frequency=protection,
        )
        for margin in GRID_MARGINS
        for max_replacements in GRID_MAX_REPLACEMENTS
        for protection in GRID_PROTECTION_THRESHOLDS
    ]


def _load_protected_frequencies(path: str | None) -> dict[str, int] | None:
    if not path:
        return None
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    frequencies = payload.get("frequencies", payload)
    if not isinstance(frequencies, dict):
        raise SystemExit("protected vocabulary must contain a frequencies object")
    result: dict[str, int] = {}
    for token, frequency in frequencies.items():
        if not isinstance(token, str):
            raise SystemExit("protected vocabulary tokens must be strings")
        if (
            not isinstance(frequency, int)
            or isinstance(frequency, bool)
            or frequency <= 0
        ):
            raise SystemExit(
                "protected vocabulary frequencies must be positive integers"
            )
        result[token] = frequency
    return result


def _delta_pp(restored: float, raw: float) -> dict[str, float]:
    signed = (restored - raw) * 100.0
    return {"delta_pp": round(signed, 3), "absolute_delta_pp": round(abs(signed), 3)}


def _restoration_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary = aggregate_restoration_counts(records)
    precision = summary["precision"]
    recall = summary["recall"]
    f1 = summary["f1"]
    summary["precision"] = precision
    summary["recall"] = recall
    summary["f1"] = f1
    return summary


def _evaluate_config(
    rows: list[dict[str, Any]],
    references: dict[str, str],
    index: BilingualIndex,
    config: RestorationConfig,
    protected_frequencies: dict[str, int] | None,
    normalization: NormalizationConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if rows:
        # Warm-up is excluded from latency measurements.
        restore_text(rows[0]["hypothesis"], index, config, protected_frequencies)

    raw_scores: list[dict[str, Any]] = []
    restored_scores: list[dict[str, Any]] = []
    telugu_only_raw: list[dict[str, Any]] = []
    telugu_only_restored: list[dict[str, Any]] = []
    restoration_records: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    wall_ms: list[float] = []
    cpu_ms: list[float] = []
    changed = 0
    diagnostics = {
        "considered_tokens": 0,
        "applied": 0,
        "abstained_no_candidate": 0,
        "abstained_margin": 0,
        "abstained_min_score": 0,
        "abstained_protected": 0,
        "abstained_duplicate": 0,
        "cap_limited_utterances": 0,
    }

    for row in rows:
        utt_id = row["utt_id"]
        raw = row["hypothesis"]
        reference = references[utt_id]
        started = time.perf_counter_ns()
        started_cpu = time.process_time_ns()
        result = restore_text(raw, index, config, protected_frequencies)
        cpu_ms.append((time.process_time_ns() - started_cpu) / 1_000_000.0)
        wall_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

        if result.changed:
            changed += 1
        diagnostics["considered_tokens"] += result.considered_tokens
        diagnostics["applied"] += result.applied
        diagnostics["abstained_no_candidate"] += result.abstained_no_candidate
        diagnostics["abstained_margin"] += result.abstained_margin
        diagnostics["abstained_min_score"] += result.abstained_min_score
        diagnostics["abstained_protected"] += result.abstained_protected
        diagnostics["abstained_duplicate"] += result.abstained_duplicate
        diagnostics["cap_limited_utterances"] += int(result.cap_limited)

        raw_score = score_pair(reference, raw, normalization, utt_id=utt_id)
        restored_score = score_pair(
            reference, result.text, normalization, utt_id=utt_id
        )
        raw_scores.append(raw_score)
        restored_scores.append(restored_score)
        if not english_token_instances(reference, normalization):
            telugu_only_raw.append(raw_score)
            telugu_only_restored.append(restored_score)

        restoration_records.append(
            restoration_alignment_counts(
                reference, raw, result.text, result.edits, normalization
            )
        )
        if result.edits:
            audit_rows.append(
                {
                    "utt_id": utt_id,
                    "raw_text": raw,
                    "restored_text": result.text,
                    "edits": list(result.edits),
                }
            )

    raw_corpus = aggregate_scores(raw_scores)
    restored_corpus = aggregate_scores(restored_scores)
    telugu_only = None
    if telugu_only_raw:
        telugu_only = {
            "utterances": len(telugu_only_raw),
            "raw_wer": aggregate_scores(telugu_only_raw)["wer"],
            "restored_wer": aggregate_scores(telugu_only_restored)["wer"],
            "raw_cer": aggregate_scores(telugu_only_raw)["cer"],
            "restored_cer": aggregate_scores(telugu_only_restored)["cer"],
        }
        telugu_only["wer_delta_pp"] = _delta_pp(
            telugu_only["restored_wer"], telugu_only["raw_wer"]
        )
        telugu_only["cer_delta_pp"] = _delta_pp(
            telugu_only["restored_cer"], telugu_only["raw_cer"]
        )

    restoration = _restoration_summary(restoration_records)
    result: dict[str, Any] = {
        "config": _config_dict(config) if config is not None else None,
        "utterances": raw_corpus["utterances"],
        "raw_wer": raw_corpus["wer"],
        "raw_cer": raw_corpus["cer"],
        "restored_wer": restored_corpus["wer"],
        "restored_cer": restored_corpus["cer"],
        "wer_delta": _delta_pp(restored_corpus["wer"], raw_corpus["wer"]),
        "cer_delta": _delta_pp(restored_corpus["cer"], raw_corpus["cer"]),
        "changed_utterances": changed,
        "corrections": diagnostics["applied"],
        "restoration": restoration,
        "diagnostics": diagnostics,
        "telugu_only_utterances": telugu_only,
        "latency": _latency_summary(wall_ms),
        "latency_cpu": _latency_summary(cpu_ms),
    }
    return result, audit_rows


def _raw_layer(
    rows: list[dict[str, Any]],
    references: dict[str, str],
    normalization: NormalizationConfig,
) -> dict[str, Any]:
    raw_scores = [
        score_pair(
            references[row["utt_id"]],
            row["hypothesis"],
            normalization,
            utt_id=row["utt_id"],
        )
        for row in rows
    ]
    corpus = aggregate_scores(raw_scores)
    telugu_only_scores = [
        score
        for score, row in zip(raw_scores, rows, strict=True)
        if not english_token_instances(references[row["utt_id"]], normalization)
    ]
    telugu_only = None
    if telugu_only_scores:
        telugu_corpus = aggregate_scores(telugu_only_scores)
        telugu_only = {
            "utterances": len(telugu_only_scores),
            "raw_wer": telugu_corpus["wer"],
            "restored_wer": telugu_corpus["wer"],
            "raw_cer": telugu_corpus["cer"],
            "restored_cer": telugu_corpus["cer"],
            "wer_delta_pp": {"delta_pp": 0.0, "absolute_delta_pp": 0.0},
            "cer_delta_pp": {"delta_pp": 0.0, "absolute_delta_pp": 0.0},
        }
    restoration = _restoration_summary(
        [
            restoration_alignment_counts(
                references[row["utt_id"]],
                row["hypothesis"],
                row["hypothesis"],
                (),
                normalization,
            )
            for row in rows
        ]
    )
    return {
        "config": None,
        "utterances": corpus["utterances"],
        "raw_wer": corpus["wer"],
        "raw_cer": corpus["cer"],
        "restored_wer": corpus["wer"],
        "restored_cer": corpus["cer"],
        "wer_delta": {"delta_pp": 0.0, "absolute_delta_pp": 0.0},
        "cer_delta": {"delta_pp": 0.0, "absolute_delta_pp": 0.0},
        "changed_utterances": 0,
        "corrections": 0,
        "restoration": restoration,
        "diagnostics": {},
        "telugu_only_utterances": telugu_only,
        "latency": _latency_summary([]),
        "latency_cpu": _latency_summary([]),
        "no_op": True,
    }


def _telugu_only_wer_delta_pp(result: dict[str, Any]) -> float | None:
    telugu_only = result.get("telugu_only_utterances")
    if not isinstance(telugu_only, dict):
        return None
    delta = telugu_only.get("wer_delta_pp")
    if not isinstance(delta, dict):
        return None
    value = delta.get("delta_pp")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _qualifies(result: dict[str, Any]) -> bool:
    restoration = result["restoration"]
    precision = restoration["precision"]
    recall = restoration["recall"]
    telugu_only_delta = _telugu_only_wer_delta_pp(result)
    safety = result.get("safety_probes")
    safety_ok = True
    if isinstance(safety, dict) and safety.get("status") == "run":
        safety_ok = int(safety.get("false_substitutions", 0)) == 0
    return (
        safety_ok
        and restoration["telugu_only_false_substitutions"] == 0
        and precision is not None
        and precision >= SELECTION_MIN_PRECISION
        and recall is not None
        and recall >= SELECTION_MIN_RECALL
        and result["wer_delta"]["delta_pp"] <= SELECTION_MAX_WER_REGRESSION_PP
        and telugu_only_delta is not None
        and telugu_only_delta <= SELECTION_MAX_WER_REGRESSION_PP
    )


def _safety_not_run() -> dict[str, Any]:
    return {
        "status": "not_run",
        "probe_count": 0,
        "passed": 0,
        "failed": 0,
        "false_substitutions": 0,
        "note": "no safety-probe file was supplied; probes were not evaluated",
    }


def _load_safety_probes(path: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    probes = payload.get("probes") if isinstance(payload, dict) else payload
    if not isinstance(probes, list):
        raise SystemExit("safety probe file must be a list or contain a probes list")
    validated: list[dict[str, Any]] = []
    for index, probe in enumerate(probes, start=1):
        if not isinstance(probe, dict):
            raise SystemExit(f"safety probe {index}: expected an object")
        if not isinstance(probe.get("text"), str):
            raise SystemExit(f"safety probe {index}: text must be a string")
        expectation = probe.get("expectation", "no_change")
        if expectation not in {"no_change", "change"}:
            raise SystemExit(
                f"safety probe {index}: expectation must be no_change or change"
            )
        protected_tokens = probe.get("protected_tokens", [])
        if not isinstance(protected_tokens, list) or not all(
            isinstance(token, str) for token in protected_tokens
        ):
            raise SystemExit(f"safety probe {index}: protected_tokens must be strings")
        protected_frequencies = probe.get("protected_frequencies")
        if protected_frequencies is not None and not isinstance(
            protected_frequencies, dict
        ):
            raise SystemExit(
                f"safety probe {index}: protected_frequencies must be an object"
            )
        expected_text = probe.get("expected_text")
        if expected_text is not None and not isinstance(expected_text, str):
            raise SystemExit(f"safety probe {index}: expected_text must be a string")
        validated.append(dict(probe))
    return validated


def _evaluate_safety_probes(
    probes: list[dict[str, Any]],
    index: BilingualIndex,
    config: RestorationConfig,
    protected_frequencies: dict[str, int] | None,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    false_substitutions = 0
    failed = 0
    for probe in probes:
        text = probe["text"]
        probe_frequencies = dict(protected_frequencies or {})
        probe_frequencies.update(probe.get("protected_frequencies") or {})
        result = restore_text(
            text,
            index,
            config,
            probe_frequencies or None,
            probe.get("protected_tokens", ()),
        )
        expectation = probe.get("expectation", "no_change")
        expected_text = probe.get("expected_text")
        if expectation == "no_change":
            passed = not result.changed and result.text == text
            if result.changed:
                false_substitutions += 1
        elif expected_text is not None:
            passed = result.text == expected_text
        else:
            passed = result.changed
        if not passed:
            failed += 1
        details.append(
            {
                "probe_id": probe.get("probe_id", f"probe_{len(details) + 1}"),
                "category": probe.get("category"),
                "expectation": expectation,
                "passed": passed,
                "text_unchanged": result.text == text,
                "applied": result.applied,
                "counters": {
                    "abstained_no_candidate": result.abstained_no_candidate,
                    "abstained_margin": result.abstained_margin,
                    "abstained_min_score": result.abstained_min_score,
                    "abstained_protected": result.abstained_protected,
                    "abstained_duplicate": result.abstained_duplicate,
                },
            }
        )
    return {
        "status": "run",
        "probe_count": len(probes),
        "passed": len(probes) - failed,
        "failed": failed,
        "false_substitutions": false_substitutions,
        "probes": details,
    }


def _selection_key(result: dict[str, Any]) -> tuple[float, float, float]:
    restoration = result["restoration"]
    f1 = restoration["f1"] or 0.0
    recall = restoration["recall"] or 0.0
    latency = result["latency_cpu"]["mean_ms"]
    return (-f1, -recall, latency)


def _reject_repo_output(path: Path, label: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    resolved = path.resolve()
    if resolved == repo_root or resolved.is_relative_to(repo_root):
        raise SystemExit(
            f"refusing to write {label} inside the repository; choose an external private path"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", required=True, help="authorized development predictions"
    )
    parser.add_argument(
        "--references", required=True, help="development references (scoring only)"
    )
    parser.add_argument("--index", required=True, help="private restoration index JSON")
    parser.add_argument("--out", required=True, help="private evaluation result JSON")
    parser.add_argument(
        "--protected-vocabulary", help="optional private Telugu frequency JSON"
    )
    parser.add_argument(
        "--safety-probes",
        help="optional private JSON safety-probe file with texts and expectations",
    )
    parser.add_argument("--audit-out", help="optional private per-utterance audit JSON")
    parser.add_argument(
        "--tune", action="store_true", help="run the pre-registered 16-config grid"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing outputs"
    )
    args = parser.parse_args()

    out_path = Path(args.out).expanduser()
    audit_path = Path(args.audit_out).expanduser() if args.audit_out else None
    _reject_repo_output(out_path, "evaluation output")
    if audit_path is not None:
        _reject_repo_output(audit_path, "raw-transcript audit")
    for path in (out_path, audit_path):
        if path is not None and path.exists() and not args.overwrite:
            raise SystemExit(f"refusing to overwrite existing output: {path}")

    predictions_path = Path(args.predictions).expanduser()
    references_path = Path(args.references).expanduser()
    index_path = Path(args.index).expanduser()

    rows = read_jsonl(predictions_path)
    if not rows:
        raise SystemExit("no prediction rows")
    references = load_references(references_path)
    prediction_ids: list[str] = []
    for index, row in enumerate(rows, start=1):
        utt_id = row.get("utt_id")
        if not isinstance(utt_id, str) or not utt_id:
            raise SystemExit(f"row {index}: missing utt_id")
        if not isinstance(row.get("hypothesis"), str):
            raise SystemExit(f"row {index}: hypothesis must be a string")
        prediction_ids.append(utt_id)
    if len(set(prediction_ids)) != len(prediction_ids):
        raise SystemExit("duplicate utt_id in predictions")
    if set(prediction_ids) != set(references):
        raise SystemExit("prediction and reference utterance IDs do not match")

    normalization = NormalizationConfig()
    index = BilingualIndex.from_payload(
        json.loads(index_path.read_text(encoding="utf-8"))
    )
    protected_frequencies = _load_protected_frequencies(args.protected_vocabulary)
    safety_probes = (
        _load_safety_probes(args.safety_probes) if args.safety_probes else None
    )

    grid_results: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selection_status = "fixed_default"
    audit: list[dict[str, Any]] = []
    if args.tune:
        for config in _grid():
            result, _ = _evaluate_config(
                rows, references, index, config, protected_frequencies, normalization
            )
            result["safety_probes"] = (
                _evaluate_safety_probes(
                    safety_probes, index, config, protected_frequencies
                )
                if safety_probes is not None
                else _safety_not_run()
            )
            grid_results.append(result)
        qualifying = [result for result in grid_results if _qualifies(result)]
        if qualifying:
            selected = min(qualifying, key=_selection_key)
            selection_status = "selected"
        else:
            selected = _raw_layer(rows, references, normalization)
            selected["safety_probes"] = (
                _safety_not_run()
                if safety_probes is None
                else {
                    "status": "not_run_no_op",
                    "probe_count": len(safety_probes),
                    "passed": 0,
                    "failed": 0,
                    "false_substitutions": 0,
                    "note": "no restoration configuration qualified, so probes were not run",
                }
            )
            selection_status = "no_qualifying_config"
    else:
        selected, audit = _evaluate_config(
            rows,
            references,
            index,
            DEFAULT_RESTORATION_CONFIG,
            protected_frequencies,
            normalization,
        )
        selected["safety_probes"] = (
            _evaluate_safety_probes(
                safety_probes,
                index,
                DEFAULT_RESTORATION_CONFIG,
                protected_frequencies,
            )
            if safety_probes is not None
            else _safety_not_run()
        )

    if args.tune:
        # Re-run the selected configuration to collect an audit trail. This is a
        # single pass over the tiny development set, not a search expansion.
        if selection_status == "selected":
            selected_config = RestorationConfig(
                margin=selected["config"]["margin"],
                min_score=selected["config"]["min_score"],
                max_replacements=selected["config"]["max_replacements"],
                candidate_depth=selected["config"]["candidate_depth"],
                weight_match=selected["config"]["weight_match"],
                weight_frequency=selected["config"]["weight_frequency"],
                weight_length=selected["config"]["weight_length"],
                context_min_telugu_frequency=selected["config"][
                    "context_min_telugu_frequency"
                ],
            )
            selected, audit = _evaluate_config(
                rows,
                references,
                index,
                selected_config,
                protected_frequencies,
                normalization,
            )
            selected["safety_probes"] = (
                _evaluate_safety_probes(
                    safety_probes, index, selected_config, protected_frequencies
                )
                if safety_probes is not None
                else _safety_not_run()
            )

    qualifies = (
        selected is not None
        and not selected.get("no_op", False)
        and _qualifies(selected)
    )
    if not args.tune:
        selection_status = (
            "fixed_default_qualified" if qualifies else "fixed_default_not_qualified"
        )
    accepted = qualifies and selection_status in {"selected", "fixed_default_qualified"}
    safety_status = (selected.get("safety_probes") or _safety_not_run())["status"]
    safety_false_substitutions = (selected.get("safety_probes") or _safety_not_run())[
        "false_substitutions"
    ]
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    result = {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "bilingual_version": BILINGUAL_VERSION,
        "predictions_file": predictions_path.name,
        "references_file": references_path.name,
        "index": {
            "file": index_path.name,
            "version": index.version,
            "size": index.size,
            "candidate_pairs": index.candidate_pairs,
            "fingerprint": index.fingerprint(),
            "provenance_fingerprint": index.provenance_fingerprint(),
        },
        "normalization": normalization.__dict__.copy(),
        "protocol": {
            "selection_policy": {
                "min_precision": SELECTION_MIN_PRECISION,
                "min_recall": SELECTION_MIN_RECALL,
                "max_wer_regression_pp": SELECTION_MAX_WER_REGRESSION_PP,
                "require_zero_telugu_only_false_substitutions": True,
                "require_no_material_telugu_only_wer_regression": True,
                "require_zero_safety_probe_false_substitutions_when_run": True,
                "tie_break": "higher F1, then higher recall, then lower CPU mean latency",
            },
            "grid": {
                "margins": list(GRID_MARGINS),
                "max_replacements": list(GRID_MAX_REPLACEMENTS),
                "protection_thresholds": list(GRID_PROTECTION_THRESHOLDS),
                "configurations": len(GRID_MARGINS)
                * len(GRID_MAX_REPLACEMENTS)
                * len(GRID_PROTECTION_THRESHOLDS),
            },
            "metric_notes": (
                "TP requires alignment to the matching reference English token; "
                "unmapped/insertion/non-English alignments are conservative FP; "
                "FN counts expected English tokens neither already correct nor restored; "
                "protocol recall includes preserved already-correct instances."
            ),
        },
        "tuning": {
            "tune_requested": args.tune,
            "status": selection_status,
            "grid": grid_results,
            "selected_config": selected["config"] if selected else None,
            "accepted": accepted,
            "enabled": accepted,
            "production_integration": PRODUCTION_INTEGRATION,
        },
        "selected": selected,
        "safety_probes": selected.get("safety_probes"),
        "acceptance": {
            "accepted": accepted,
            "enabled": accepted,
            "production_integration": PRODUCTION_INTEGRATION,
            "selection_status": selection_status,
            "safety_probes_status": safety_status,
            "safety_probe_false_substitutions": safety_false_substitutions,
            "note": "Phase 5 freezes a research configuration only; production defaults are unchanged.",
        },
        "resource": {
            "process_peak_rss_mib": round(peak_rss_mib, 3),
            "index_artifact_bytes": index_path.stat().st_size,
        },
    }
    write_json(out_path, result)
    if audit_path is not None:
        write_json(audit_path, {"schema_version": 1, "audit": audit})

    print(f"utterances={selected['utterances']}")
    print(
        f"raw WER={100 * selected['raw_wer']:.2f}% CER={100 * selected['raw_cer']:.2f}%"
    )
    print(
        "restored "
        f"WER={100 * selected['restored_wer']:.2f}% "
        f"CER={100 * selected['restored_cer']:.2f}%"
    )
    restoration = selected["restoration"]
    print(
        f"restoration tp={restoration['tp']} fp={restoration['fp']} fn={restoration['fn']} "
        f"precision={restoration['precision']} recall={restoration['recall']}"
    )
    print(
        "telugu_only_false_substitutions="
        f"{restoration['telugu_only_false_substitutions']} "
        f"unmapped_decisions={restoration['unmapped_decision_count']}"
    )
    print(
        f"selection={selection_status} accepted={accepted} "
        f"safety_probes={safety_status} "
        f"safety_false_substitutions={safety_false_substitutions}"
    )
    print(f"wrote {out_path}")
    if audit_path is not None:
        print(f"wrote {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

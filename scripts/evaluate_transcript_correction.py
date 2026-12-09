#!/usr/bin/env python3
"""Compare C0-C4 correction layers on authorized development predictions (C6).

This script is text-only: it reads written predictions, a private vocabulary
artifact and (for scoring only) development references. It never loads a model,
reads audio or touches the held-out/final set. The caller is responsible for
supplying only authorized development artifacts.

Default mode evaluates the layer stack with a fixed configuration. ``--tune``
runs the pre-registered small grid on development data, selects by WER under the
overcorrection and CER constraints, and freezes the selected configuration in
the output. A negative result is reported, not hidden.

Usage:
    PYTHONPATH=backend/src python scripts/evaluate_transcript_correction.py \
        --predictions /path/to/dev/predictions.jsonl \
        --references /path/to/dev/references.jsonl \
        --vocabulary /path/to/private_vocabulary.json \
        --out /path/to/correction_dev_evaluation.json \
        --tune --audit-out /path/to/dev_correction_audit.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from teluguspeech.config import NormalizationConfig
from teluguspeech.correction import correct_text
from teluguspeech.correction_eval import overcorrection_counts
from teluguspeech.correction_lexical import (
    DEFAULT_LEXICAL_CONFIG,
    CandidateIndex,
    FrequencyVocabulary,
    LexicalConfig,
    correct_lexical_text,
)
from teluguspeech.correction_repetition import collapse_repetitions
from teluguspeech.io_utils import read_jsonl, utc_now_iso, write_json
from teluguspeech.manifest import load_references
from teluguspeech.metrics import aggregate_scores, score_pair
from teluguspeech.textnorm import normalize_text, word_tokens

LAYER_NAMES = ("c0", "c1", "c2", "c3", "c4")
OVERCORRECTION_LIMIT = 0.005
CER_REGRESSION_LIMIT_PP = 0.50
WER_IMPROVEMENT_TARGET_PP = 1.00
LATENCY_TARGET_MS = 50.0
MEMORY_TARGET_MIB = 200.0


def _alignable_tokens(text: str) -> list[str]:
    return word_tokens(normalize_text(text))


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


def _score_layer(
    rows: list[dict[str, Any]],
    references: dict[str, str],
    normalization: NormalizationConfig,
    transform: Callable[[dict[str, Any]], tuple[str, dict[str, Any]]],
    *,
    layer: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_utterance_scores: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    timings: list[float] = []
    cpu_timings: list[float] = []
    changed = 0
    removed_utterances = 0
    corrections = 0
    over_numerator = 0
    over_denominator = 0
    over_skipped = 0
    diagnostics = {
        "considered_tokens": 0,
        "applied": 0,
        "abstained_no_candidate_margin": 0,
        "abstained_margin": 0,
        "abstained_min_score": 0,
        "cap_limited_utterances": 0,
    }

    if rows:
        transform(rows[0])  # warm-up, excluded from latency

    for row in rows:
        utt_id = row["utt_id"]
        reference = references[utt_id]
        raw = row["hypothesis"]
        started = time.perf_counter_ns()
        started_cpu = time.process_time_ns()
        corrected_text, metadata = transform(row)
        cpu_timings.append((time.process_time_ns() - started_cpu) / 1_000_000.0)
        timings.append((time.perf_counter_ns() - started) / 1_000_000.0)

        if corrected_text != raw:
            changed += 1
        edits = metadata.get("edits", ())
        removals = metadata.get("removals", ())
        corrections += len(edits) + sum(int(item["removed_tokens"]) for item in removals)
        if removals:
            removed_utterances += 1
        layer_diagnostics = metadata.get("diagnostics")
        if isinstance(layer_diagnostics, dict):
            for key in diagnostics:
                if key == "cap_limited_utterances":
                    diagnostics[key] += int(bool(layer_diagnostics.get("stopped_at_cap")))
                else:
                    diagnostics[key] += int(layer_diagnostics.get(key, 0))

        # Overcorrection is defined against raw C0 positions. C3 is
        # token-preserving after formatting, so its indices map directly. C4
        # removes repeated spans first, so its indices no longer map to C0; it
        # is deliberately not assigned a misleading overcorrection rate.
        if layer == "c3":
            base_tokens = metadata.get("base_tokens")
            if not isinstance(base_tokens, list):
                over_skipped += 1
            else:
                normalized_reference = _alignable_tokens(reference)
                normalized_hypothesis = _alignable_tokens(" ".join(base_tokens))
                if len(normalized_hypothesis) != len(base_tokens):
                    over_skipped += 1
                else:
                    changed_indices = [int(edit["position"]) for edit in edits]
                    counts = overcorrection_counts(
                        normalized_reference,
                        normalized_hypothesis,
                        changed_indices,
                    )
                    over_numerator += int(counts["corrected_reference_correct_tokens"])
                    over_denominator += int(counts["reference_correct_tokens"])

        score = score_pair(reference, corrected_text, normalization, utt_id=utt_id)
        per_utterance_scores.append(score)
        compact_rows.append(
            {
                "utt_id": utt_id,
                "wer": score["wer"],
                "cer": score["cer"],
                "wer_counts": score["wer_counts"],
                "cer_counts": score["cer_counts"],
                "changed": corrected_text != raw,
            }
        )
        if edits or removals:
            audit_rows.append(
                {
                    "utt_id": utt_id,
                    "layer": layer,
                    "edits": list(edits),
                    "removals": list(removals),
                }
            )

    corpus = aggregate_scores(per_utterance_scores)
    result = {
        "layer": layer,
        "utterances": corpus["utterances"],
        "wer": corpus["wer"],
        "cer": corpus["cer"],
        "wer_counts": corpus["wer_counts"],
        "cer_counts": corpus["cer_counts"],
        "changed_utterances": changed,
        "removed_utterances": removed_utterances,
        "corrections": corrections,
        "overcorrection": {
            "corrected_reference_correct_tokens": over_numerator,
            "reference_correct_tokens": over_denominator,
            "rate": (over_numerator / over_denominator) if over_denominator else None,
            "skipped_utterances": over_skipped,
        },
        "latency": _latency_summary(timings),
        "latency_cpu": _latency_summary(cpu_timings),
        "lexical_diagnostics": diagnostics,
        "per_utterance": compact_rows,
    }
    return result, audit_rows


def _lexical_transform(
    vocabulary: FrequencyVocabulary,
    config: LexicalConfig,
    candidate_cache: dict[tuple[int, str, int], list[tuple[str, int, int]]],
    candidate_index: CandidateIndex,
) -> Callable[[dict[str, Any]], tuple[str, dict[str, Any]]]:
    def transform(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        formatted, _ = correct_text(row["hypothesis"])
        result = correct_lexical_text(
            formatted,
            vocabulary,
            config,
            candidate_cache=candidate_cache,
            candidate_index=candidate_index,
        )
        return result.text, {
            "edits": result.edits,
            "base_tokens": formatted.split(),
            "diagnostics": {
                "considered_tokens": result.considered_tokens,
                "applied": result.applied,
                "abstained_no_candidate_margin": result.abstained_no_candidate_margin,
                "abstained_margin": result.abstained_margin,
                "abstained_min_score": result.abstained_min_score,
                "stopped_at_cap": result.stopped_at_cap,
            },
            "config_fingerprint": result.config_fingerprint,
            "vocabulary_fingerprint": result.vocabulary_fingerprint,
        }

    return transform


def _repetition_transform(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    formatted, _ = correct_text(row["hypothesis"])
    result = collapse_repetitions(formatted)
    return result.text, {
        "removals": result.removals,
        "base_tokens": formatted.split(),
        "config_fingerprint": result.config_fingerprint,
    }


def _combined_transform(
    vocabulary: FrequencyVocabulary,
    config: LexicalConfig,
    candidate_cache: dict[tuple[int, str, int], list[tuple[str, int, int]]],
    candidate_index: CandidateIndex,
) -> Callable[[dict[str, Any]], tuple[str, dict[str, Any]]]:
    def transform(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        formatted, _ = correct_text(row["hypothesis"])
        repeated = collapse_repetitions(formatted)
        lexical = correct_lexical_text(
            repeated.text,
            vocabulary,
            config,
            candidate_cache=candidate_cache,
            candidate_index=candidate_index,
        )
        return lexical.text, {
            "edits": lexical.edits,
            "removals": repeated.removals,
            "base_tokens": repeated.text.split(),
            "diagnostics": {
                "considered_tokens": lexical.considered_tokens,
                "applied": lexical.applied,
                "abstained_no_candidate_margin": lexical.abstained_no_candidate_margin,
                "abstained_margin": lexical.abstained_margin,
                "abstained_min_score": lexical.abstained_min_score,
                "stopped_at_cap": lexical.stopped_at_cap,
            },
            "config_fingerprint": lexical.config_fingerprint,
            "vocabulary_fingerprint": lexical.vocabulary_fingerprint,
            "repetition_fingerprint": repeated.config_fingerprint,
        }

    return transform


def _formatting_transform(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    corrected, _ = correct_text(row["hypothesis"])
    return corrected, {"base_tokens": corrected.split(), "edits": ()}


def _identity_transform(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return row["hypothesis"], {"base_tokens": row["hypothesis"].split(), "edits": ()}


def _config_dict(config: LexicalConfig) -> dict[str, Any]:
    return {
        "lambda_frequency": config.lambda_frequency,
        "lambda_length": config.lambda_length,
        "lambda_context": config.lambda_context,
        "margin": config.margin,
        "min_score": config.min_score,
        "max_corrections": config.max_corrections,
        "correction_fraction": config.correction_fraction,
        "fingerprint": config.fingerprint(),
    }


def _grid() -> list[LexicalConfig]:
    return [
        LexicalConfig(lambda_frequency=lf, margin=margin, max_corrections=cap)
        for lf in (0.0, 0.5, 1.0)
        for margin in (0.5, 0.75, 1.0)
        for cap in (1, 2, 3)
    ]


def _select_config(
    grid_results: list[dict[str, Any]],
    baseline: dict[str, Any],
) -> dict[str, Any] | None:
    feasible = []
    for item in grid_results:
        overcorrection = item["overcorrection"]["rate"]
        over_ok = overcorrection is None or overcorrection <= OVERCORRECTION_LIMIT
        cer_ok = item["cer"] <= baseline["cer"] + CER_REGRESSION_LIMIT_PP / 100.0
        if over_ok and cer_ok:
            feasible.append(item)
    if not feasible:
        return None
    feasible.sort(
        key=lambda item: (
            item["wer"],
            item["overcorrection"]["rate"] if item["overcorrection"]["rate"] is not None else 0.0,
            -item["config"]["margin"],
            item["config"]["max_corrections"],
            item["config"]["lambda_frequency"],
        )
    )
    return feasible[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="authorized development predictions")
    parser.add_argument("--references", required=True, help="development references (scoring only)")
    parser.add_argument("--vocabulary", required=True, help="private frequency vocabulary JSON")
    parser.add_argument("--out", required=True, help="external evaluation result JSON")
    parser.add_argument("--audit-out", help="optional external per-utterance correction audit JSON")
    parser.add_argument("--tune", action="store_true", help="run the pre-registered dev grid")
    parser.add_argument("--lambda-frequency", type=float, default=DEFAULT_LEXICAL_CONFIG.lambda_frequency)
    parser.add_argument("--margin", type=float, default=DEFAULT_LEXICAL_CONFIG.margin)
    parser.add_argument("--max-corrections", type=int, default=DEFAULT_LEXICAL_CONFIG.max_corrections)
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    args = parser.parse_args()

    out_path = Path(args.out).expanduser()
    audit_path = Path(args.audit_out).expanduser() if args.audit_out else None
    repo_root = Path(__file__).resolve().parents[1]
    if audit_path is not None:
        resolved_audit = audit_path.resolve()
        if resolved_audit == repo_root or resolved_audit.is_relative_to(repo_root):
            raise SystemExit(
                "refusing to write raw-transcript correction audit inside the repository; "
                "choose an external private path"
            )
    for path in (out_path, audit_path):
        if path is not None and path.exists() and not args.overwrite:
            raise SystemExit(f"refusing to overwrite existing output: {path}")

    predictions_path = Path(args.predictions).expanduser()
    references_path = Path(args.references).expanduser()
    vocabulary_path = Path(args.vocabulary).expanduser()

    rows = read_jsonl(predictions_path)
    if not rows:
        raise SystemExit("no prediction rows")
    references = load_references(references_path)
    prediction_ids = []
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
    # The candidate index creates hundreds of thousands of short-lived strings.
    # Cyclic GC scans them repeatedly during a grid run and can add ~70 ms
    # pauses to an otherwise millisecond-scale text transform. The evaluation
    # graph is acyclic, so collection is disabled for the bounded run.
    gc.disable()
    vocabulary = FrequencyVocabulary.from_payload(
        json.loads(vocabulary_path.read_text(encoding="utf-8"))
    )
    candidate_index = CandidateIndex(vocabulary)
    candidate_cache: dict[tuple[int, str, int], list[tuple[str, int, int]]] = {}

    audit: list[dict[str, Any]] = []
    layers: dict[str, dict[str, Any]] = {}

    c0, c0_audit = _score_layer(
        rows, references, normalization, _identity_transform, layer="c0"
    )
    layers["c0"] = c0
    c1, c1_audit = _score_layer(
        rows, references, normalization, _formatting_transform, layer="c1"
    )
    layers["c1"] = c1
    c2, c2_audit = _score_layer(
        rows, references, normalization, _repetition_transform, layer="c2"
    )
    layers["c2"] = c2
    audit.extend(c0_audit + c1_audit + c2_audit)

    baseline_config = LexicalConfig(
        lambda_frequency=args.lambda_frequency,
        margin=args.margin,
        max_corrections=args.max_corrections,
    )
    grid_results: list[dict[str, Any]] = []
    selected_config = baseline_config
    selection_status = "fixed_configuration"
    if args.tune:
        for config in _grid():
            result, _ = _score_layer(
                rows,
                references,
                normalization,
                _lexical_transform(vocabulary, config, candidate_cache, candidate_index),
                layer="c3",
            )
            grid_results.append(
                {
                    "config": _config_dict(config),
                    "wer": result["wer"],
                    "cer": result["cer"],
                    "overcorrection": result["overcorrection"],
                    "changed_utterances": result["changed_utterances"],
                    "corrections": result["corrections"],
                    "latency": result["latency"],
                }
            )
        selected = _select_config(grid_results, c1)
        if selected is None:
            selection_status = "no_config_passes_constraints"
            selected_config = baseline_config
        elif selected["corrections"] == 0:
            selection_status = "no_effective_correction_config"
            selected_config = LexicalConfig(
                lambda_frequency=selected["config"]["lambda_frequency"],
                margin=selected["config"]["margin"],
                max_corrections=selected["config"]["max_corrections"],
            )
        else:
            selection_status = "selected"
            selected_config = LexicalConfig(
                lambda_frequency=selected["config"]["lambda_frequency"],
                margin=selected["config"]["margin"],
                max_corrections=selected["config"]["max_corrections"],
            )

    c3, c3_audit = _score_layer(
        rows,
        references,
        normalization,
        _lexical_transform(vocabulary, selected_config, candidate_cache, candidate_index),
        layer="c3",
    )
    layers["c3"] = c3
    c4, c4_audit = _score_layer(
        rows,
        references,
        normalization,
        _combined_transform(vocabulary, selected_config, candidate_cache, candidate_index),
        layer="c4",
    )
    layers["c4"] = c4
    audit.extend(c3_audit + c4_audit)

    process_peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    gc.enable()

    c1_wer = c1["wer"]
    c1_cer = c1["cer"]
    c3_wer = c3["wer"]
    c3_cer = c3["cer"]
    overcorrection = c3["overcorrection"]["rate"]
    wer_gain_pp = (c1_wer - c3_wer) * 100.0
    cer_change_pp = (c3_cer - c1_cer) * 100.0
    # Wall-clock latency is distorted when the process is deliberately run under
    # a CPU quota for thermal safety. CPU process time reports the compute cost;
    # both are recorded, and the gate uses CPU time with that limitation stated.
    latency_ok = c3["latency_cpu"]["p95_ms"] < LATENCY_TARGET_MS
    memory_ok = process_peak_rss_mib < MEMORY_TARGET_MIB
    over_ok = (
        overcorrection is not None
        and overcorrection <= OVERCORRECTION_LIMIT
        and c3["overcorrection"]["skipped_utterances"] == 0
        and c3["overcorrection"]["reference_correct_tokens"] > 0
    )
    cer_ok = cer_change_pp <= CER_REGRESSION_LIMIT_PP
    wer_ok = wer_gain_pp >= WER_IMPROVEMENT_TARGET_PP
    c3_gate = "pass" if all([wer_ok, cer_ok, over_ok, latency_ok, memory_ok]) else "fail"
    if overcorrection is None:
        c3_gate = "inconclusive"
    c2_gate = "synthetic_only" if c2["removed_utterances"] < 2 else "has_dev_loops"

    result = {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "predictions_file": predictions_path.name,
        "references_file": references_path.name,
        "normalization": normalization.__dict__.copy(),
        "vocabulary": {
            "version": vocabulary.version,
            "size": vocabulary.size,
            "fingerprint": vocabulary.fingerprint(),
        },
        "layers": layers,
        "tuning": {
            "enabled": args.tune,
            "status": selection_status,
            "grid": grid_results,
            "selected_config": _config_dict(selected_config),
        },
        "resource": {
            "process_peak_rss_mib": round(process_peak_rss_mib, 3),
            "vocabulary_artifact_bytes": vocabulary_path.stat().st_size,
            "vocabulary_entries": vocabulary.size,
            "candidate_index_entries": candidate_index.index_entries,
        },
        "acceptance": {
            "c2_gate": c2_gate,
            "c3_gate": c3_gate,
            "c3_wer_gain_pp": round(wer_gain_pp, 3),
            "c3_cer_change_pp": round(cer_change_pp, 3),
            "c3_overcorrection_rate": overcorrection,
            "c3_overcorrection_coverage_ok": (
                c3["overcorrection"]["skipped_utterances"] == 0
                and c3["overcorrection"]["reference_correct_tokens"] > 0
            ),
            "c3_latency_p95_ms": c3["latency_cpu"]["p95_ms"],
            "c3_latency_wall_p95_ms": c3["latency"]["p95_ms"],
            "c3_latency_method": "cpu_process_time (wall recorded; run may be CPU-quota throttled)",
            "c3_memory_peak_mib": round(process_peak_rss_mib, 3),
            "c3_memory_method": "whole-process peak RSS, not incremental",
            "c3_wer_target_pp": WER_IMPROVEMENT_TARGET_PP,
            "c3_cer_limit_pp": CER_REGRESSION_LIMIT_PP,
            "c3_overcorrection_limit": OVERCORRECTION_LIMIT,
            "meaning_change_audit": "manual review required before any claim",
        },
    }
    write_json(out_path, result)
    if audit_path is not None:
        write_json(audit_path, {"schema_version": 1, "audit": audit})

    print(f"utterances={c1['utterances']}")
    print(f"C0 WER={100 * c0['wer']:.2f}% CER={100 * c0['cer']:.2f}%")
    print(f"C1 WER={100 * c1_wer:.2f}% CER={100 * c1_cer:.2f}%")
    print(f"C2 WER={100 * c2['wer']:.2f}% CER={100 * c2['cer']:.2f}% loops={c2['removed_utterances']}")
    print(f"C3 WER={100 * c3_wer:.2f}% CER={100 * c3_cer:.2f}% corrections={c3['corrections']}")
    print(f"C4 WER={100 * c4['wer']:.2f}% CER={100 * c4['cer']:.2f}%")
    print(f"selected={selection_status} config={_config_dict(selected_config)}")
    print(f"c3_gate={c3_gate} c2_gate={c2_gate}")
    print(f"wrote {out_path}")
    if audit_path is not None:
        print(f"wrote {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

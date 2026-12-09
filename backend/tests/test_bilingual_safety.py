"""Safety probes and evaluation-metric helpers for bilingual restoration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from teluguspeech.correction_bilingual import (
    BilingualIndex,
    aggregate_restoration_counts,
    english_token_instances,
    restoration_alignment_counts,
    restore_text,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "bilingual_safety_probes.json"

EVAL_SCRIPT = ROOT / "scripts" / "evaluate_bilingual_restoration.py"
BUILD_SCRIPT = ROOT / "scripts" / "build_bilingual_index.py"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = _load_script("evaluate_bilingual_restoration_test", EVAL_SCRIPT)
builder = _load_script("build_bilingual_index_test", BUILD_SCRIPT)


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_safety_probes_never_substitute_telugu_only_text():
    fixture = _load_fixture()
    index = BilingualIndex(fixture["index"], metadata={"synthetic": True})
    failures = []
    for probe in fixture["probes"]:
        result = restore_text(
            probe["text"],
            index,
            protected_frequencies=probe.get("protected_frequencies"),
            protected_tokens=probe.get("protected_tokens", ()),
        )
        if probe["expectation"] == "no_change":
            if result.text != probe["text"] or result.changed:
                failures.append(
                    f"{probe['probe_id']}: expected unchanged text, got {result.text!r}"
                )
            for counter, expected in probe.get("expected_counters", {}).items():
                actual = getattr(result, counter)
                if actual != expected:
                    failures.append(
                        f"{probe['probe_id']}: {counter} expected {expected}, got {actual}"
                    )
        else:
            expected_text = probe.get("expected_text", "")
            if result.text != expected_text:
                failures.append(
                    f"{probe['probe_id']}: expected {expected_text!r}, got {result.text!r}"
                )
    assert not failures, failures


def test_supported_loanword_probe_restores():
    fixture = _load_fixture()
    index = BilingualIndex(fixture["index"], metadata={"synthetic": True})
    probe = next(item for item in fixture["probes"] if item["probe_id"] == "supported_loanword")
    result = restore_text(probe["text"], index)
    assert result.changed
    assert result.text == "నా laptop కొత్తది"


def test_probe_categories_cover_required_risks():
    fixture = _load_fixture()
    categories = {probe["category"] for probe in fixture["probes"]}
    assert {
        "telugu_only",
        "homograph",
        "name",
        "short",
        "numerals",
        "code_mixed",
        "margin",
        "frequency",
        "duplicate",
    } <= categories


def test_evaluate_safety_probes_reports_false_substitutions():
    fixture = _load_fixture()
    index = BilingualIndex(fixture["index"], metadata={"synthetic": True})
    # A tempting entry that will be applied by the default configuration.
    unsafe_index = BilingualIndex(
        {**fixture["index"], "మంచి": {"munich": 100}},
        metadata={"synthetic": True},
    )
    report = evaluation._evaluate_safety_probes(
        [
            {"probe_id": "unsafe", "text": "ఇది మంచి", "expectation": "no_change"},
            {"probe_id": "safe", "text": "ఇది లో", "expectation": "no_change"},
        ],
        unsafe_index,
        evaluation.DEFAULT_RESTORATION_CONFIG,
        None,
    )
    assert report["status"] == "run"
    assert report["false_substitutions"] == 1
    assert report["failed"] == 1
    assert index.lookup("మంచి") == (("munich", 100),)


def test_qualifies_requires_telugu_only_wer_regression_bound():
    base = {
        "restoration": {
            "precision": 1.0,
            "recall": 1.0,
            "telugu_only_false_substitutions": 0,
        },
        "wer_delta": {"delta_pp": 0.0},
        "telugu_only_utterances": {"wer_delta_pp": {"delta_pp": 0.0}},
    }
    assert evaluation._qualifies(base)
    regressed = json.loads(json.dumps(base))
    regressed["telugu_only_utterances"]["wer_delta_pp"]["delta_pp"] = 80.0
    assert not evaluation._qualifies(regressed)
    regressed["telugu_only_utterances"] = None
    assert not evaluation._qualifies(regressed)
    probe_failed = json.loads(json.dumps(base))
    probe_failed["safety_probes"] = {
        "status": "run",
        "false_substitutions": 1,
        "failed": 1,
    }
    assert not evaluation._qualifies(probe_failed)


def test_selection_key_prefers_f1_then_recall_then_latency():
    def result(f1, recall, latency):
        return {
            "restoration": {"f1": f1, "recall": recall},
            "latency_cpu": {"mean_ms": latency},
        }

    assert evaluation._selection_key(result(0.9, 0.5, 2.0)) < evaluation._selection_key(
        result(0.8, 0.9, 1.0)
    )
    assert evaluation._selection_key(result(0.9, 0.6, 2.0)) < evaluation._selection_key(
        result(0.9, 0.5, 1.0)
    )
    assert evaluation._selection_key(result(0.9, 0.5, 1.0)) < evaluation._selection_key(
        result(0.9, 0.5, 2.0)
    )


def test_scripts_refuse_repository_output_paths():
    for module in (evaluation, builder):
        with pytest.raises(SystemExit, match="inside the repository"):
            module._reject_repo_output(ROOT / "private-output.json", "private artifact")


def test_raw_layer_is_no_op_with_zero_deltas():
    rows = [{"utt_id": "u1", "hypothesis": "నా లాప్టాప్"}]
    references = {"u1": "నా laptop"}
    layer = evaluation._raw_layer(rows, references, evaluation.NormalizationConfig())
    assert layer["no_op"] is True
    assert layer["changed_utterances"] == 0
    assert layer["wer_delta"]["delta_pp"] == 0.0
    assert layer["restoration"]["recall"] == 0.0


def test_alignment_counts_true_positive_and_preserved_recall():
    counts = restoration_alignment_counts(
        "నా laptop వాడుతున్నా",
        "నా లాప్టాప్ వాడుతున్నా",
        "నా laptop వాడుతున్నా",
        [{"position": 1, "candidate": "laptop"}],
    )
    assert counts["expected_english_instances"] == 1
    assert counts["already_correct_latin_instances"] == 0
    assert counts["restored_true_positives"] == 1
    assert counts["preserved_english_instances"] == 0
    assert counts["false_negatives"] == 0
    assert counts["tp"] == 1
    assert counts["fp"] == 0
    assert counts["fn"] == 0
    assert counts["precision"] == 1.0
    assert counts["recall"] == 1.0
    assert counts["restoration_recall"] == 1.0
    assert counts["english_preservation"]["before_rate"] == 0.0
    assert counts["english_preservation"]["after_rate"] == 1.0


def test_alignment_counts_already_correct_latin_is_separate():
    counts = restoration_alignment_counts(
        "నా laptop వాడుతున్నా",
        "నా laptop వాడుతున్నా",
        "నా laptop వాడుతున్నా",
        [],
    )
    assert counts["expected_english_instances"] == 1
    assert counts["already_correct_latin_instances"] == 1
    assert counts["preserved_english_instances"] == 1
    assert counts["restored_true_positives"] == 0
    assert counts["restoration_targets"] == 0
    assert counts["tp"] == 0
    assert counts["fn"] == 0
    assert counts["recall"] == 1.0
    assert counts["restoration_recall"] is None
    assert counts["english_preservation"]["before_rate"] == 1.0
    assert counts["english_preservation"]["after_rate"] == 1.0


def test_alignment_counts_missing_english_is_false_negative():
    counts = restoration_alignment_counts(
        "నా laptop వాడుతున్నా",
        "నా వాడుతున్నా",
        "నా వాడుతున్నా",
        [],
    )
    assert counts["expected_english_instances"] == 1
    assert counts["already_correct_latin_instances"] == 0
    assert counts["restored_true_positives"] == 0
    assert counts["preserved_english_instances"] == 0
    assert counts["false_negatives"] == 1
    assert counts["tp"] == 0
    assert counts["fn"] == 1
    assert counts["recall"] == 0.0
    assert counts["restoration_recall"] == 0.0


def test_alignment_counts_recall_is_undefined_without_expected_english():
    counts = restoration_alignment_counts(
        "నా కలలు",
        "నా కలలు",
        "నా కలలు",
        [],
    )
    assert counts["expected_english_instances"] == 0
    assert counts["recall"] is None
    assert counts["restoration_recall"] is None


def test_alignment_counts_telugu_only_false_substitution():
    counts = restoration_alignment_counts(
        "నా కలలు",
        "నా కలలు",
        "నా call",
        [{"position": 1, "candidate": "call"}],
    )
    assert counts["expected_english_instances"] == 0
    assert counts["tp"] == 0
    assert counts["fp"] == 1
    assert counts["telugu_only_false_substitutions"] == 1
    assert counts["unmapped_decision_count"] == 0


def test_alignment_counts_wrong_english_word_is_not_telugu_only_fp():
    counts = restoration_alignment_counts(
        "నా laptop",
        "నా లాప్టాప్",
        "నా book",
        [{"position": 1, "candidate": "book"}],
    )
    assert counts["tp"] == 0
    assert counts["fp"] == 1
    assert counts["telugu_only_false_substitutions"] == 0


def test_alignment_counts_stale_edit_is_rejected_against_restored_text():
    counts = restoration_alignment_counts(
        "నా laptop",
        "నా లాప్టాప్",
        "నా లాప్టాప్",
        [{"position": 1, "candidate": "laptop"}],
    )
    assert counts["tp"] == 0
    assert counts["fp"] == 1
    assert counts["false_types"] == ["laptop"]


def test_alignment_counts_insertion_is_conservative_unmapped_fp():
    counts = restoration_alignment_counts(
        "నా మాట",
        "నా మాట",
        "నా మాట extra",
        [{"position": 2, "candidate": "extra"}],
    )
    assert counts["fp"] == 1
    assert counts["unmapped_decision_count"] == 1
    assert counts["telugu_only_false_substitutions"] == 1


def test_english_token_instances_are_case_insensitive_and_punctuation_safe():
    assert english_token_instances("Hello, WORLD. 2024") == ["hello", "world"]
    assert english_token_instances("నా laptop") == ["laptop"]


def test_aggregate_restoration_counts_micro_averages():
    first = restoration_alignment_counts(
        "నా laptop",
        "నా లాప్టాప్",
        "నా laptop",
        [{"position": 1, "candidate": "laptop"}],
    )
    second = restoration_alignment_counts(
        "నా laptop",
        "నా వాడుతున్నా",
        "నా వాడుతున్నా",
        [],
    )
    aggregate = aggregate_restoration_counts([first, second])
    assert aggregate["tp"] == 1
    assert aggregate["fn"] == 1
    assert aggregate["precision"] == 1.0
    assert aggregate["recall"] == 0.5
    assert aggregate["restoration_recall"] == 0.5


def test_aggregate_type_counts_use_global_unions_for_repeated_types():
    first = restoration_alignment_counts(
        "నా laptop",
        "నా లాప్టాప్",
        "నా laptop",
        [{"position": 1, "candidate": "laptop"}],
    )
    second = restoration_alignment_counts(
        "నా laptop",
        "నా వాడుతున్నా",
        "నా వాడుతున్నా",
        [],
    )
    aggregate = aggregate_restoration_counts([first, second])
    assert aggregate["type_level"]["expected_types"] == 1
    assert aggregate["type_level"]["target_types"] == 1
    assert aggregate["type_level"]["restored_types"] == 1
    assert aggregate["type_level"]["missed_types"] == 0
    assert aggregate["type_level"]["recall"] == 1.0


def test_aggregate_type_precision_deduplicates_repeated_false_types():
    first = restoration_alignment_counts(
        "నా మాట",
        "నా మాట",
        "నా book",
        [{"position": 1, "candidate": "book"}],
    )
    second = restoration_alignment_counts(
        "నా మాట",
        "నా మాట",
        "నా book",
        [{"position": 1, "candidate": "book"}],
    )
    aggregate = aggregate_restoration_counts([first, second])
    assert first["false_types"] == ["book"]
    assert aggregate["type_level"]["false_types"] == 1
    assert aggregate["type_level"]["precision"] == 0.0


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _run_evaluation(tmp_path: Path, index_payload: dict, monkeypatch) -> dict:
    import sys

    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    index_path = tmp_path / "index.json"
    out_path = tmp_path / "evaluation.json"
    probes = tmp_path / "probes.json"
    _write_jsonl(
        predictions,
        [
            {"utt_id": "u1", "hypothesis": "నా లాప్టాప్ వాడుతున్నా"},
            {"utt_id": "u2", "hypothesis": "ఇది ఒక మంచి మాట"},
        ],
    )
    _write_jsonl(
        references,
        [
            {"utt_id": "u1", "reference": "నా laptop వాడుతున్నా"},
            {"utt_id": "u2", "reference": "ఇది ఒక మంచి మాట"},
        ],
    )
    index_path.write_text(json.dumps(index_payload), encoding="utf-8")
    probes.write_text(
        json.dumps(
            {
                "probes": [
                    {
                        "probe_id": "safe_telugu",
                        "text": "ఇది ఒక మంచి మాట",
                        "expectation": "no_change",
                    },
                    {
                        "probe_id": "supported",
                        "text": "నా లాప్టాప్",
                        "expectation": "change",
                        "expected_text": "నా laptop",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_bilingual_restoration.py",
            "--predictions",
            str(predictions),
            "--references",
            str(references),
            "--index",
            str(index_path),
            "--out",
            str(out_path),
            "--safety-probes",
            str(probes),
        ],
    )
    assert evaluation.main() == 0
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_non_tune_fixed_default_is_gated_by_measured_metrics(tmp_path, monkeypatch):
    index_payload = BilingualIndex(
        {"లాప్టాప్": {"laptop": 50}}, metadata={"candidate_depth": 5}
    ).to_payload()
    result = _run_evaluation(tmp_path, index_payload, monkeypatch)
    assert result["acceptance"]["selection_status"] == "fixed_default_qualified"
    assert result["acceptance"]["accepted"] is True
    assert result["acceptance"]["enabled"] is True
    assert result["acceptance"]["safety_probes_status"] == "run"


def test_non_tune_fixed_default_failure_is_not_accepted(tmp_path, monkeypatch):
    index_payload = BilingualIndex(
        {"మంచి": {"munich": 100}}, metadata={"candidate_depth": 5}
    ).to_payload()
    result = _run_evaluation(tmp_path, index_payload, monkeypatch)
    assert result["acceptance"]["selection_status"] == "fixed_default_not_qualified"
    assert result["acceptance"]["accepted"] is False
    assert result["acceptance"]["enabled"] is False


def test_build_cli_rejects_candidate_depth_above_protocol_cap(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_bilingual_index.py",
            "--aksharantar",
            str(tmp_path / "rows.jsonl"),
            "--english-wordlist",
            str(tmp_path / "words.txt"),
            "--out",
            str(tmp_path / "index.json"),
            "--source-label",
            "synthetic",
            "--split-label",
            "synthetic",
            "--aksharantar-license-label",
            "synthetic",
            "--english-license-label",
            "synthetic",
            "--candidate-depth",
            "6",
        ],
    )
    with pytest.raises(SystemExit, match="between 1 and 5"):
        builder.main()

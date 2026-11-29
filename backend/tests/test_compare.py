"""Controlled baseline-versus-corrected comparison tests."""

from __future__ import annotations

import json

import pytest

from teluguspeech.compare import (
    CompareError,
    classify_change,
    count_statuses,
    run_compare,
)
from teluguspeech.config import NormalizationConfig
from teluguspeech.correction import CORRECTION_FINGERPRINT, CORRECTION_VERSION
from teluguspeech.io_utils import write_jsonl

MODEL_ID = "vasista22/whisper-telugu-small"
MODEL_REVISION = "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc"


def _prediction(
    utt_id: str,
    hypothesis: str,
    corrected_hypothesis: str | None = None,
    *,
    changed: bool | None = None,
    edits: list[dict] | None = None,
) -> dict:
    corrected = hypothesis if corrected_hypothesis is None else corrected_hypothesis
    if changed is None:
        changed = hypothesis != corrected
    if edits is None:
        edits = [{"rule": "collapse_whitespace", "count": 1}] if changed else []
    return {
        "schema_version": 1,
        "utt_id": utt_id,
        "hypothesis": hypothesis,
        "corrected_hypothesis": corrected,
        "correction": {
            "version": CORRECTION_VERSION,
            "fingerprint": CORRECTION_FINGERPRINT,
            "changed": changed,
            "edits": edits,
        },
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "config_fingerprint": "a" * 64,
        "truncated": False,
    }


def _write_inputs(tmp_path, predictions: list[dict], references: dict[str, str]):
    predictions_path = tmp_path / "predictions_corrected.jsonl"
    references_path = tmp_path / "references.jsonl"
    write_jsonl(predictions_path, predictions)
    write_jsonl(
        references_path,
        [{"utt_id": utt_id, "reference": text} for utt_id, text in references.items()],
    )
    return predictions_path, references_path


@pytest.mark.parametrize(
    ("baseline_wer", "baseline_cer", "corrected_wer", "corrected_cer", "expected"),
    [
        (0.5, 0.2, 0.4, 0.2, "improved"),
        (0.5, 0.2, 0.5, 0.1, "improved"),
        (0.5, 0.2, 0.6, 0.2, "regressed"),
        (0.5, 0.2, 0.5, 0.3, "regressed"),
        (0.5, 0.2, 0.4, 0.3, "mixed"),
        (0.5, 0.2, 0.6, 0.1, "mixed"),
        (0.5, 0.2, 0.5, 0.2, "unchanged"),
    ],
)
def test_classify_change(
    baseline_wer, baseline_cer, corrected_wer, corrected_cer, expected
):
    assert (
        classify_change(
            baseline_wer,
            baseline_cer,
            corrected_wer,
            corrected_cer,
        )
        == expected
    )


def test_count_statuses():
    assert count_statuses(["improved", "regressed", "unchanged", "unchanged"]) == {
        "improved": 1,
        "regressed": 1,
        "unchanged": 2,
        "mixed": 0,
        "total": 4,
    }


def test_compare_reports_improved_regressed_and_unchanged(tmp_path):
    references = {
        "u1": "ఒక రెండు మూడు",
        "u2": "ఒక రెండు మూడు",
        "u3": "ఒక రెండు",
    }
    predictions = [
        _prediction("u1", "ఒక రెండు నాలుగు", "ఒక రెండు మూడు"),
        _prediction("u2", "ఒక రెండు మూడు", "ఒక రెండు నాలుగు"),
        _prediction("u3", "ఒక రెండు"),
    ]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    out = tmp_path / "comparison.json"

    result = run_compare(
        predictions_path,
        references_path,
        out,
        NormalizationConfig(),
    )

    rows = {row["utt_id"]: row for row in result["per_utterance"]}
    assert rows["u1"]["status"] == "improved"
    assert rows["u1"]["delta_wer"] < 0
    assert rows["u2"]["status"] == "regressed"
    assert rows["u2"]["delta_wer"] > 0
    assert rows["u3"]["status"] == "unchanged"
    assert rows["u3"]["delta_wer"] == 0
    assert result["counts"] == {
        "improved": 1,
        "regressed": 1,
        "unchanged": 1,
        "mixed": 0,
        "total": 3,
    }
    assert result["corpus"]["delta_wer"] == 0
    assert result["corpus"]["overall_status"] == "unchanged"
    assert result["delta_orientation"].startswith("corrected minus baseline")
    assert out.is_file()


def test_compare_uses_micro_average_and_absolute_pp_deltas(tmp_path):
    references = {"u1": "ఒక రెండు మూడు", "u2": "ఒక రెండు మూడు"}
    predictions = [
        _prediction("u1", "ఒక రెండు నాలుగు", "ఒక రెండు మూడు"),
        _prediction("u2", "ఒక రెండు మూడు"),
    ]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    result = run_compare(
        predictions_path,
        references_path,
        tmp_path / "comparison.json",
        NormalizationConfig(),
    )
    assert result["corpus"]["baseline"]["wer"] == pytest.approx(1 / 6)
    assert result["corpus"]["corrected"]["wer"] == 0.0
    assert result["corpus"]["delta_wer"] == pytest.approx(-1 / 6)
    assert result["corpus"]["delta_wer_pp"] == pytest.approx(-100 / 6)


def test_compare_rule_frequency_and_changed_ids(tmp_path):
    references = {"u1": "ఒక రెండు", "u2": "ఒక రెండు"}
    predictions = [
        _prediction(
            "u1",
            "ఒక  రెండు",
            "ఒక రెండు",
            edits=[{"rule": "collapse_whitespace", "count": 2}],
        ),
        _prediction(
            "u2",
            "ఒక\tరెండు",
            "ఒక రెండు",
            edits=[{"rule": "collapse_whitespace", "count": 1}],
        ),
    ]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    result = run_compare(
        predictions_path,
        references_path,
        tmp_path / "comparison.json",
        NormalizationConfig(),
    )
    assert result["correction"]["changed_utterances"] == 2
    assert result["correction"]["changed_utterance_ids"] == ["u1", "u2"]
    assert result["rules"]["utterances_affected"] == {"collapse_whitespace": 2}
    assert result["rules"]["applications"] == {"collapse_whitespace": 3}


def test_compare_reports_clean_validation_and_limitations(tmp_path):
    references = {"u1": "ఒక రెండు"}
    predictions = [_prediction("u1", "ఒక రెండు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    result = run_compare(
        predictions_path,
        references_path,
        tmp_path / "comparison.json",
        NormalizationConfig(),
    )
    assert result["validation"] == {
        "predictions": 1,
        "references": 1,
        "duplicate_utt_ids": [],
        "missing_predictions": [],
        "missing_references": [],
        "malformed_rows": [],
    }
    assert result["exploratory_only"] is True
    assert len(result["limitations"]) >= 5


@pytest.mark.parametrize("target", ["predictions", "references"])
def test_compare_refuses_to_overwrite_inputs(tmp_path, target):
    references = {"u1": "ఒక రెండు"}
    predictions = [_prediction("u1", "ఒక రెండు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    out = predictions_path if target == "predictions" else references_path
    with pytest.raises(CompareError, match="overwrite a comparison input"):
        run_compare(
            predictions_path,
            references_path,
            out,
            NormalizationConfig(),
        )


def test_compare_rejects_missing_prediction(tmp_path):
    references = {"u1": "ఒక రెండు", "u2": "మూడు"}
    predictions = [_prediction("u1", "ఒక రెండు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    with pytest.raises(CompareError, match="no prediction"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_extra_prediction(tmp_path):
    references = {"u1": "ఒక రెండు"}
    predictions = [_prediction("u1", "ఒక రెండు"), _prediction("u2", "మూడు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    with pytest.raises(CompareError, match="no reference"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_duplicate_utt_id(tmp_path):
    references = {"u1": "ఒక రెండు"}
    predictions = [_prediction("u1", "ఒక రెండు"), _prediction("u1", "మూడు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    with pytest.raises(CompareError, match="duplicate utt_id"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_reference_field(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction("u1", "ఒక రెండు")
    prediction["reference"] = "ఒక రెండు"
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="reference field"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_truncated_row(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction("u1", "ఒక రెండు")
    prediction["truncated"] = True
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="truncated"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_missing_corrected_hypothesis(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction("u1", "ఒక రెండు")
    del prediction["corrected_hypothesis"]
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="corrected_hypothesis"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_changed_flag_mismatch(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction(
        "u1",
        "ఒక రెండు",
        "ఒక రెండు",
        changed=True,
        edits=[{"rule": "collapse_whitespace", "count": 1}],
    )
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="disagrees"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_changed_without_edits(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction("u1", "ఒక  రెండు", "ఒక రెండు", edits=[])
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="no auditable edits"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_unchanged_with_edits(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction(
        "u1",
        "ఒక రెండు",
        "ఒక రెండు",
        edits=[{"rule": "collapse_whitespace", "count": 1}],
    )
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="lists edits"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_unknown_rule(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction(
        "u1",
        "ఒక  రెండు",
        "ఒక రెండు",
        edits=[{"rule": "guess_spelling", "count": 1}],
    )
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="unknown correction rule"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_wrong_correction_version(tmp_path):
    references = {"u1": "ఒక రెండు"}
    prediction = _prediction("u1", "ఒక రెండు")
    prediction["correction"]["version"] = "other-version"
    predictions_path, references_path = _write_inputs(tmp_path, [prediction], references)
    with pytest.raises(CompareError, match="unsupported correction version"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_rejects_empty_predictions(tmp_path):
    references_path = tmp_path / "references.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(references_path, [{"utt_id": "u1", "reference": "ఒక రెండు"}])
    write_jsonl(predictions_path, [])
    with pytest.raises(CompareError, match="no predictions"):
        run_compare(
            predictions_path,
            references_path,
            tmp_path / "comparison.json",
            NormalizationConfig(),
        )


def test_compare_writes_a_json_metrics_artifact(tmp_path):
    references = {"u1": "ఒక రెండు"}
    predictions = [_prediction("u1", "ఒక రెండు")]
    predictions_path, references_path = _write_inputs(tmp_path, predictions, references)
    out = tmp_path / "comparison.json"
    run_compare(predictions_path, references_path, out, NormalizationConfig())
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["corpus"]["utterances"] == 1
    assert saved["counts"]["unchanged"] == 1

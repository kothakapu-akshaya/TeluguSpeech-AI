"""Scoring join, leakage guard, and metrics artifact tests."""

from __future__ import annotations

import json

import pytest

from teluguspeech.config import NormalizationConfig
from teluguspeech.io_utils import write_jsonl
from teluguspeech.metrics import aggregate_scores
from teluguspeech.score import ScoreError, run_score


def _prediction(utt_id: str, hypothesis: str) -> dict:
    return {
        "utt_id": utt_id,
        "hypothesis": hypothesis,
        "model_id": "vasista22/whisper-telugu-small",
        "model_revision": "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc",
    }


def _setup(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    write_jsonl(
        predictions,
        [
            _prediction("u1", "ఒక రెండు నాలుగు"),
            _prediction("u2", "హలో ప్రపంచం"),
        ],
    )
    write_jsonl(
        references,
        [
            {"utt_id": "u1", "reference": "ఒక రెండు మూడు"},
            {"utt_id": "u2", "reference": "హలో, ప్రపంచం!"},
        ],
    )
    return predictions, references


def test_score_produces_corpus_and_per_utterance_metrics(tmp_path):
    predictions, references = _setup(tmp_path)
    out = tmp_path / "metrics.json"
    result = run_score(predictions, references, out, NormalizationConfig())

    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["corpus"]["utterances"] == 2
    assert payload["corpus"]["wer"] == pytest.approx(1 / 5)
    assert payload["model"]["model_revision"].startswith("717212f")
    assert [row["utt_id"] for row in payload["per_utterance"]] == ["u1", "u2"]
    assert payload["per_utterance"][0]["reference_original"] == "ఒక రెండు మూడు"
    assert payload["per_utterance"][1]["reference_normalized"] == "హలో ప్రపంచం"
    assert payload["corpus"] == aggregate_scores(payload["per_utterance"])
    assert result["corpus"] == payload["corpus"]


def test_predictions_with_reference_fields_are_rejected(tmp_path):
    predictions, references = _setup(tmp_path)
    rows = [
        _prediction("u1", "ఒక రెండు మూడు"),
        _prediction("u2", "హలో ప్రపంచం"),
    ]
    rows[0]["reference_original"] = "ఒక రెండు మూడు"
    write_jsonl(predictions, rows)
    with pytest.raises(ScoreError, match="reference field"):
        run_score(predictions, references, tmp_path / "m.json", NormalizationConfig())


def test_missing_and_extra_predictions_are_rejected(tmp_path):
    predictions, references = _setup(tmp_path)
    write_jsonl(predictions, [_prediction("u1", "ఒక రెండు మూడు")])
    with pytest.raises(ScoreError, match="no prediction"):
        run_score(predictions, references, tmp_path / "m.json", NormalizationConfig())

    write_jsonl(
        predictions,
        [
            _prediction("u1", "ఒక రెండు మూడు"),
            _prediction("u2", "హలో ప్రపంచం"),
            _prediction("u3", "అదనపు"),
        ],
    )
    with pytest.raises(ScoreError, match="no reference"):
        run_score(predictions, references, tmp_path / "m.json", NormalizationConfig())


def test_duplicate_predictions_are_rejected(tmp_path):
    predictions, references = _setup(tmp_path)
    write_jsonl(
        predictions,
        [
            _prediction("u1", "ఒక"),
            _prediction("u1", "రెండు"),
            _prediction("u2", "హలో ప్రపంచం"),
        ],
    )
    with pytest.raises(ScoreError, match="duplicate utt_id"):
        run_score(predictions, references, tmp_path / "m.json", NormalizationConfig())


def test_empty_predictions_are_rejected(tmp_path):
    predictions, references = _setup(tmp_path)
    predictions.write_text("", encoding="utf-8")
    with pytest.raises(ScoreError, match="no predictions"):
        run_score(predictions, references, tmp_path / "m.json", NormalizationConfig())

"""Metric tests, including a jiwer cross-check on Telugu text."""

from __future__ import annotations

import math

import pytest

from teluguspeech.config import NormalizationConfig
from teluguspeech.metrics import (
    EditCounts,
    MetricError,
    aggregate_scores,
    cer,
    edit_counts,
    score_pair,
    wer,
)
from teluguspeech.textnorm import normalize_text

jiwer = pytest.importorskip("jiwer")


def test_edit_counts_identical():
    counts = edit_counts(list("abc"), list("abc"))
    assert counts == EditCounts(0, 0, 0, 3)


def test_edit_counts_substitution_insertion_deletion():
    assert edit_counts(list("abc"), list("axc")) == EditCounts(1, 0, 0, 3)
    assert edit_counts(list("abc"), list("ac")) == EditCounts(0, 1, 0, 3)
    assert edit_counts(list("ac"), list("abc")) == EditCounts(0, 0, 1, 2)


def test_wer_basic_and_normalization():
    ref = "ఒక రెండు మూడు"
    hyp = "ఒక రెండు నాలుగు"
    assert wer(ref, hyp) == pytest.approx(1 / 3)
    # Punctuation/case differences must not count as errors.
    assert wer("Hello, world!", "hello world") == 0.0


def test_wer_empty_hypothesis_is_one():
    assert wer("ఒక రెండు", "") == 1.0


def test_cer_basic():
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert cer("abc", "abc") == 0.0


def test_cer_can_include_spaces():
    cfg = NormalizationConfig(cer_keep_spaces=True)
    assert cer("a b", "ab", cfg) == pytest.approx(1 / 3)


def test_empty_reference_raises():
    with pytest.raises(MetricError):
        wer("", "ఏదో")
    with pytest.raises(MetricError):
        cer("", "ఏదో")


def test_aggregate_is_micro_average():
    # Utterance 1 has 1 reference word and 1 error; utterance 2 has 3 words and 0 errors.
    # Micro average = 1/4. Macro average would be (1.0 + 0.0) / 2 = 0.5.
    rows = [
        score_pair("ఒక", "రెండు", utt_id="u1"),
        score_pair("మూడు నాలుగు ఐదు", "మూడు నాలుగు ఐదు", utt_id="u2"),
    ]
    corpus = aggregate_scores(rows)
    assert corpus["wer"] == pytest.approx(0.25)
    assert corpus["wer_counts"]["ref_len"] == 4
    assert corpus["utterances"] == 2


def test_score_pair_preserves_originals_and_normalized_text():
    pair = score_pair("హలో, ప్రపంచం!", "హలో ప్రపంచం", utt_id="u1")
    assert pair["utt_id"] == "u1"
    assert pair["reference_original"] == "హలో, ప్రపంచం!"
    assert pair["hypothesis_original"] == "హలో ప్రపంచం"
    assert pair["reference_normalized"] == "హలో ప్రపంచం"
    assert pair["wer"] == 0.0
    assert pair["cer"] == 0.0
    assert pair["wer_counts"]["ref_len"] == 2


@pytest.mark.parametrize(
    ("reference", "hypothesis"),
    [
        (
            "బుధవారం జరిగిన ఈవెంట్‌కు ముందు, Carpanedo ఛాంపియన్‌షిప్‌లో రెండు రేసులు.",
            "బుధవారం జరిగిన ఈవెంట్ కు ముందు కార్పోనేడో ఛాంపియన్ షిప్ లో రెండు రేసులు",
        ),
        (
            "మీరు మీ స్వంతం ఆలోచనలతో కాకుండా ప్రభుత్వాల సలహా తీసుకోవాలి.",
            "మీరు మీ సొంతం ఆలోచనలతో కాకుండా ప్రభుత్వాల సలహా తీసుకోవాలి",
        ),
        (
            "ఇది పూర్తిగా తప్పు అనువాదం.",
            "",
        ),
    ],
)
def test_metrics_match_jiwer(reference: str, hypothesis: str):
    cfg = NormalizationConfig()
    ref_norm = normalize_text(reference, cfg)
    hyp_norm = normalize_text(hypothesis, cfg)

    expected_wer = jiwer.wer(ref_norm, hyp_norm)
    expected_cer = jiwer.cer(
        "".join(ref_norm.split()),
        "".join(hyp_norm.split()),
    )

    assert math.isclose(wer(reference, hypothesis, cfg), expected_wer, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(cer(reference, hypothesis, cfg), expected_cer, rel_tol=1e-12, abs_tol=1e-12)

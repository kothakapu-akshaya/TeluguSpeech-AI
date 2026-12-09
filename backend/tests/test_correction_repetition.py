"""C2 repeated-span detector: bounded, auditable, conservative tests."""

from __future__ import annotations

import pytest

from teluguspeech.correction_repetition import (
    DEFAULT_REPETITION_CONFIG,
    REPETITION_VERSION,
    RepetitionConfig,
    RepetitionError,
    collapse_repetitions,
    collapse_tokens,
)


def test_exact_trigram_run_is_collapsed_to_one_copy():
    result = collapse_repetitions(
        "ఒక రెండు మూడు ఒక రెండు మూడు ఒక రెండు మూడు తర్వాత ఈ రోజు మేము ఇంటికి వెళ్తాము"
    )
    assert result.text == "ఒక రెండు మూడు తర్వాత ఈ రోజు మేము ఇంటికి వెళ్తాము"
    assert result.removed_tokens == 6
    assert result.removals[0]["ngram"] == 3
    assert result.removals[0]["repeats"] == 3


def test_exact_bigram_run_is_collapsed_to_one_copy():
    result = collapse_repetitions(
        "మంచి రోజు మంచి రోజు మంచి రోజు ముగింపు ఇది ఒక పరీక్ష వాక్యం"
    )
    assert result.text == "మంచి రోజు ముగింపు ఇది ఒక పరీక్ష వాక్యం"
    assert result.removed_tokens == 4


def test_single_word_run_keeps_two_copies():
    result = collapse_repetitions("అవును అవును అవును అవును సరే")
    assert result.text == "అవును అవును సరే"
    assert result.removed_tokens == 2


def test_legitimate_emphasis_is_preserved():
    result = collapse_repetitions("చాలా చాలా బాగుంది")
    assert result.text == "చాలా చాలా బాగుంది"
    assert result.removals == ()
    assert result.removed_tokens == 0


def test_three_single_word_copies_are_below_threshold():
    result = collapse_repetitions("లేదు లేదు లేదు")
    assert result.text == "లేదు లేదు లేదు"
    assert not result.changed


def test_only_occurrence_is_never_removed():
    result = collapse_repetitions("ఒక వాక్యం")
    assert result.text == "ఒక వాక్యం"
    assert result.removed_tokens == 0


def test_empty_and_whitespace_only_inputs_are_safe():
    assert collapse_repetitions("").text == ""
    assert collapse_repetitions("   ").text == ""


def test_final_content_token_is_preserved():
    result = collapse_repetitions("ఇది మాట మాట మాట మాట")
    assert result.text.split()[-1] == "మాట"
    assert result.text == "ఇది మాట మాట"


def test_max_removed_fraction_bounds_large_removal():
    config = RepetitionConfig(max_removed_fraction=0.40)
    # Three copies of a 5-gram: keeping 1 copy would remove 10 of 15 tokens (>40%).
    tokens = ["ఒక", "రెండు", "మూడు", "నాలుగు", "ఐదు"] * 3
    result = collapse_tokens(tokens, config)
    assert result.removed_tokens == 0
    assert result.text.split() == tokens


def test_config_fingerprint_is_stable_and_versioned():
    first = DEFAULT_REPETITION_CONFIG.fingerprint()
    second = RepetitionConfig().fingerprint()
    assert first == second
    assert len(first) == 64
    assert REPETITION_VERSION == "phase4-c2-repetition-v1"


def test_detection_is_deterministic():
    text = "ఒక రెండు ఒక రెండు ఒక రెండు ముగింపు"
    assert collapse_repetitions(text) == collapse_repetitions(text)


def test_collapse_tokens_rejects_a_string():
    with pytest.raises(RepetitionError, match="sequence of tokens"):
        collapse_tokens("ఒక రెండు")  # type: ignore[arg-type]


def test_invalid_config_is_rejected():
    with pytest.raises(RepetitionError, match="max_removed_fraction"):
        RepetitionConfig(max_removed_fraction=0)
    with pytest.raises(RepetitionError, match="keep_single"):
        RepetitionConfig(keep_single=4, min_repeats_single=4)

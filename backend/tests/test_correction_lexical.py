"""C3/C4 lexical correction: vocabulary, abstention, protection, and determinism."""

from __future__ import annotations

import pytest

from teluguspeech.correction_lexical import (
    DEFAULT_LEXICAL_CONFIG,
    LEXICAL_VERSION,
    VOCABULARY_VERSION,
    CandidateIndex,
    FrequencyVocabulary,
    LexicalConfig,
    LexicalCorrectionError,
    build_frequency_vocabulary,
    correct_lexical_text,
    edit_distance,
    generate_candidates,
    is_protected_token,
    is_telugu_token,
    normalize_corpus_token,
)


def _vocabulary() -> FrequencyVocabulary:
    return FrequencyVocabulary({"రాముడి": 100, "రాముడ": 1})


def test_build_frequency_vocabulary_counts_only_telugu_tokens():
    vocabulary, stats = build_frequency_vocabulary(
        ["ఒక మాట.", "laptop 2024 ఒక"],
        source="synthetic test corpus",
        license="CC-BY-SA-4.0",
    )
    assert vocabulary.frequencies == {"ఒక": 2, "మాట": 1}
    assert stats == {
        "utterances": 2,
        "raw_tokens": 5,
        "telugu_tokens": 3,
        "latin_tokens": 1,
        "types": 2,
        "singleton_types": 1,
    }
    assert vocabulary.metadata["license"] == "CC-BY-SA-4.0"
    assert vocabulary.metadata["source"] == "synthetic test corpus"


def test_vocabulary_build_strips_literal_source_artifact_before_latin_count():
    vocabulary, stats = build_frequency_vocabulary(["మాట\\n"])
    assert vocabulary.frequencies == {"మాట": 1}
    assert stats["telugu_tokens"] == 1
    assert stats["latin_tokens"] == 0


def test_token_normalization_strips_punctuation_but_rejects_latin_and_digits():
    assert normalize_corpus_token("మాట,") == "మాట"
    assert normalize_corpus_token("మాట\\n") == "మాట"
    assert normalize_corpus_token("laptop") is None
    assert normalize_corpus_token("2024") is None
    assert normalize_corpus_token("మాటlaptop") is None
    assert is_telugu_token("మాట")
    assert not is_telugu_token("మాట,")


def test_clear_margin_substitution_is_applied():
    result = correct_lexical_text("రాముడు", _vocabulary())
    assert result.text == "రాముడి"
    assert result.applied == 1
    edit = result.edits[0]
    assert edit["rule"] == "lexical_substitution"
    assert edit["original"] == "రాముడు"
    assert edit["replacement"] == "రాముడి"
    assert edit["distance"] <= 2


def test_ambiguous_equal_scores_abstain():
    vocabulary = FrequencyVocabulary({"రాముడి": 10, "రాముడ": 10})
    result = correct_lexical_text("రాముడు", vocabulary)
    assert result.text == "రాముడు"
    assert result.applied == 0


def test_single_candidate_abstains_without_a_score_margin():
    vocabulary = FrequencyVocabulary({"రాముడి": 100})
    result = correct_lexical_text("రాముడు", vocabulary)
    assert result.text == "రాముడు"
    assert result.applied == 0


def test_tokens_already_in_vocabulary_are_not_rewritten():
    vocabulary = FrequencyVocabulary({"రాముడు": 50, "రాముడి": 100})
    result = correct_lexical_text("రాముడు", vocabulary)
    assert result.text == "రాముడు"
    assert result.applied == 0


def test_latin_digits_punctuation_and_short_tokens_are_untouched():
    text = "laptop 2024 మాట, లో"
    result = correct_lexical_text(text, _vocabulary())
    assert result.text == text
    assert result.applied == 0


def test_negation_particle_and_near_neighbour_are_protected():
    assert is_protected_token("కాదు")
    assert is_protected_token("కాది")
    vocabulary = FrequencyVocabulary({"కాది": 100, "కాదా": 1})
    result = correct_lexical_text("కాదు", vocabulary)
    assert result.text == "కాదు"
    assert result.applied == 0


def test_candidate_that_is_a_negation_near_neighbour_is_not_generated():
    vocabulary = FrequencyVocabulary({"కాది": 100, "రాముడి": 1})
    candidates = generate_candidates("రాముడు", vocabulary)
    assert all(candidate != "కాది" for candidate, _, _ in candidates)


def test_per_utterance_cap_limits_corrections():
    config = LexicalConfig(max_corrections=1)
    result = correct_lexical_text("రాముడు రాముడు", _vocabulary(), config)
    assert result.applied == 1
    assert result.text.count("రాముడి") == 1


def test_correction_cap_scales_with_five_percent_rule():
    assert DEFAULT_LEXICAL_CONFIG.correction_cap(10) == 1
    assert DEFAULT_LEXICAL_CONFIG.correction_cap(100) == 2
    assert DEFAULT_LEXICAL_CONFIG.correction_cap(0) == 0


def test_correction_is_deterministic_and_fingerprinted():
    first = correct_lexical_text("రాముడు", _vocabulary())
    second = correct_lexical_text("రాముడు", _vocabulary())
    assert first == second
    assert len(first.config_fingerprint) == 64
    assert len(first.vocabulary_fingerprint) == 64
    assert LEXICAL_VERSION == "phase4-c4-lexical-v1"
    assert VOCABULARY_VERSION == "phase4-c3-slr66-frequency-v1"


def test_candidate_index_matches_brute_force_lookup():
    vocabulary = FrequencyVocabulary(
        {
            "రాముడి": 100,
            "రాముడ": 1,
            "పాఠకులు": 50,
            "పాఠకుల": 5,
            "కాది": 9,
            "మాట": 20,
        }
    )
    index = CandidateIndex(vocabulary)
    for token in ["రాముడు", "పాఠకుడు", "మాటా", "కాదు", "వేరేపదం"]:
        assert index.candidates(token) == generate_candidates(token, vocabulary)


def test_vocabulary_payload_round_trip():
    vocabulary = _vocabulary()
    payload = vocabulary.to_payload({"source": "synthetic"})
    restored = FrequencyVocabulary.from_payload(payload)
    assert restored.frequencies == vocabulary.frequencies
    assert restored.fingerprint() == vocabulary.fingerprint()
    assert restored.metadata == {"source": "synthetic"}


def test_vocabulary_payload_rejects_tampered_fingerprint():
    payload = _vocabulary().to_payload({"source": "synthetic"})
    payload["frequencies"]["రాముడి"] = 999
    with pytest.raises(LexicalCorrectionError, match="fingerprint"):
        FrequencyVocabulary.from_payload(payload)


def test_vocabulary_copies_input_mappings():
    frequencies = {"రాముడి": 100}
    vocabulary = FrequencyVocabulary(frequencies)
    frequencies["రాముడి"] = 1
    assert vocabulary.frequencies["రాముడి"] == 100


def test_invalid_vocabulary_is_rejected():
    with pytest.raises(LexicalCorrectionError, match="not Telugu"):
        FrequencyVocabulary({"laptop": 1})
    with pytest.raises(LexicalCorrectionError, match="positive integer"):
        FrequencyVocabulary({"మాట": 0})


def test_edit_distance_and_distance_schedule():
    assert edit_distance("రాముడు", "రాముడి") == 1
    assert edit_distance("", "ఒక") == 2
    assert DEFAULT_LEXICAL_CONFIG.max_edit_distance("ఒక") == 1
    assert DEFAULT_LEXICAL_CONFIG.max_edit_distance("పుస్తకం") == 2
    assert DEFAULT_LEXICAL_CONFIG.max_edit_distance("పుస్తకశాలకు") == 3


def test_context_scoring_cannot_be_enabled_without_justification():
    with pytest.raises(LexicalCorrectionError, match="context scoring"):
        LexicalConfig(lambda_context=0.5)

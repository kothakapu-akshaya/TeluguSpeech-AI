"""Normalization tests, including Telugu-specific characters and code-switch text."""

from __future__ import annotations

import unicodedata

import pytest

from teluguspeech.config import NormalizationConfig
from teluguspeech.textnorm import (
    ZERO_WIDTH_CHARS,
    char_tokens,
    normalize_pair,
    normalize_text,
    word_tokens,
)


def test_nfc_normalization_is_applied():
    # U+0C48 (Telugu vowel sign AI) has a canonical two-part decomposition.
    decomposed = unicodedata.normalize("NFD", "కై")
    assert decomposed != "కై"
    assert normalize_text(decomposed) == unicodedata.normalize("NFC", "కై")


def test_zero_width_joiners_are_removed():
    text = "షెంగెన్\u200cలో"
    out = normalize_text(text)
    assert all(ch not in out for ch in ZERO_WIDTH_CHARS)
    assert out == "షెంగెన్లో"


def test_punctuation_is_stripped_but_words_remain():
    assert normalize_text("హలో, ప్రపంచం!") == "హలో ప్రపంచం"
    assert normalize_text("ఇది ఒక వాక్యం।") == "ఇది ఒక వాక్యం"


def test_latin_is_lowercased_and_preserved():
    # Latin must survive normalization so code-switch output can be measured.
    assert normalize_text("Hello WORLD, Carpanedo") == "hello world carpanedo"


def test_telugu_digits_are_not_translated_or_dropped():
    normalized = normalize_text("సంవత్సరం 2024")
    assert "2024" in normalized
    assert normalize_text("సంవత్సరం ౨౦౨౪") == "సంవత్సరం ౨౦౨౪"


def test_whitespace_is_collapsed():
    assert normalize_text("  ఒక\tవాక్యం\n\nఇంకా  ") == "ఒక వాక్యం ఇంకా"


def test_empty_string_is_allowed():
    assert normalize_text("") == ""


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        normalize_text(None)  # type: ignore[arg-type]


def test_toggles_disable_individual_steps():
    cfg = NormalizationConfig(
        remove_zero_width=False,
        strip_punctuation=False,
        lowercase_latin=False,
        collapse_whitespace=False,
    )
    text = "  Hello,\u200c  WORLD  "
    assert normalize_text(text, cfg) == "Hello,\u200c  WORLD"


def test_normalize_pair_preserves_originals_exactly():
    reference = "హలో, ప్రపంచం!"
    hypothesis = "హలో ప్రపంచం"
    pair = normalize_pair(reference, hypothesis)
    assert pair["reference_original"] == reference
    assert pair["hypothesis_original"] == hypothesis
    assert pair["reference_normalized"] == "హలో ప్రపంచం"
    assert pair["reference_original"] != pair["reference_normalized"]


def test_word_and_char_tokenization():
    normalized = "ఒక రెండు"
    assert word_tokens(normalized) == ["ఒక", "రెండు"]
    assert char_tokens(normalized) == list("ఒకరెండు")
    assert char_tokens(normalized, keep_spaces=True) == list("ఒక రెండు")

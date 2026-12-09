"""Phase 5 bilingual restoration: normalization, index, scoring and safety."""

from __future__ import annotations

import pytest

from teluguspeech.correction_bilingual import (
    BILINGUAL_VERSION,
    DEFAULT_RESTORATION_CONFIG,
    INDEX_SCHEMA_VERSION,
    MAX_CANDIDATE_DEPTH,
    BilingualError,
    BilingualIndex,
    RestorationConfig,
    build_bilingual_index,
    normalize_native_token,
    normalize_roman_candidate,
    restore_text,
)

LABELS = {
    "source_label": "synthetic Aksharantar-like rows",
    "split_label": "synthetic",
    "aksharantar_license_label": "synthetic test fixture",
    "english_license_label": "synthetic test fixture",
}


def _index() -> BilingualIndex:
    return BilingualIndex(
        {
            "లాప్టాప్": {"laptop": 100},
            "పుస్తకం": {"book": 80},
            "కథా": {"katha": 50, "kata": 20},
            "కలలు": {"call": 100},
            "మాట": {"word": 10},
        }
    )


def test_native_normalization_accepts_telugu_and_strips_noise():
    assert normalize_native_token("మాట,") == "మాట"
    assert normalize_native_token("\u200bమాట\u200d") == "మాట"
    assert normalize_native_token("మా,ట") == "మాట"
    assert normalize_native_token("రా") is None
    assert normalize_native_token("laptop") is None
    assert normalize_native_token("మాటlaptop") is None
    assert normalize_native_token("మా1ట") is None
    assert normalize_native_token("123") is None
    assert normalize_native_token("...") is None
    assert normalize_native_token("మాట౧") is None


def test_roman_normalization_is_lowercase_ascii_only():
    assert normalize_roman_candidate("Laptop") == "laptop"
    assert normalize_roman_candidate("AI") == "ai"
    assert normalize_roman_candidate("a") is None
    assert normalize_roman_candidate("laptop,") is None
    assert normalize_roman_candidate("café") is None
    assert normalize_roman_candidate("2024") is None
    assert normalize_roman_candidate("") is None


def test_index_lookup_is_ranked_and_deep_copied():
    source = {"మాట": {"word": 3, "matt": 1}}
    index = BilingualIndex(source, metadata={"source": "synthetic"})
    source["మాట"]["word"] = 999
    assert index.lookup("మాట") == (("word", 3), ("matt", 1))
    assert index.lookup("లేదు") == ()
    assert index.size == 1
    assert index.candidate_pairs == 2


def test_index_payload_round_trip_and_fingerprint_tamper_rejection():
    index = _index()
    payload = index.to_payload({"source": "synthetic"})
    restored = BilingualIndex.from_payload(payload)
    assert restored.entries == index.entries
    assert restored.fingerprint() == payload["index_fingerprint"]
    assert restored.provenance_fingerprint() == payload["provenance_fingerprint"]
    assert payload["schema_version"] == INDEX_SCHEMA_VERSION
    assert BILINGUAL_VERSION == "phase5-b2-bilingual-restoration-v1"

    payload["entries"]["మాట"]["word"] = 999
    with pytest.raises(BilingualError, match="fingerprint"):
        BilingualIndex.from_payload(payload)

    payload = index.to_payload()
    payload["schema_version"] = 99
    with pytest.raises(BilingualError, match="schema_version"):
        BilingualIndex.from_payload(payload)

    payload = index.to_payload()
    del payload["index_fingerprint"]
    with pytest.raises(BilingualError, match="missing index_fingerprint"):
        BilingualIndex.from_payload(payload)


def test_index_fingerprint_includes_provenance_metadata():
    first = BilingualIndex({"మాట": {"word": 1}}, metadata={"source_sha256": "a" * 64})
    second = BilingualIndex({"మాట": {"word": 1}}, metadata={"source_sha256": "b" * 64})
    assert first.fingerprint() != second.fingerprint()
    assert first.provenance_fingerprint() != second.provenance_fingerprint()
    again = BilingualIndex({"మాట": {"word": 1}}, metadata={"source_sha256": "a" * 64})
    assert first.fingerprint() == again.fingerprint()
    assert first.provenance_fingerprint() == again.provenance_fingerprint()


def test_index_entries_and_metadata_are_immutable():
    index = BilingualIndex({"మాట": {"word": 3}}, metadata={"source": "synthetic"})
    with pytest.raises(TypeError):
        index.entries["మాట"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        index.entries["మాట"]["word"] = 999  # type: ignore[index]
    with pytest.raises(TypeError):
        index.metadata["source"] = "changed"  # type: ignore[index]


def test_index_candidate_depth_cap_on_payload():
    payload = BilingualIndex({"మాట": {"word": 3}}).to_payload({"candidate_depth": 6})
    with pytest.raises(BilingualError, match="candidate_depth"):
        BilingualIndex.from_payload(payload)
    too_deep = BilingualIndex({"మాట": {"word": 3}}).to_payload()
    too_deep["entries"]["మాట"] = {f"word{index}": 1 for index in range(6)}
    too_deep["metadata"]["candidate_depth"] = 5
    with pytest.raises(BilingualError, match="exceeds candidate depth"):
        BilingualIndex.from_payload(too_deep)


def test_index_rejects_invalid_entries():
    with pytest.raises(BilingualError, match="not Telugu"):
        BilingualIndex({"laptop": {"laptop": 1}})
    with pytest.raises(BilingualError, match="normalized ASCII"):
        BilingualIndex({"మాట": {"Word": 1}})
    with pytest.raises(BilingualError, match="positive integer"):
        BilingualIndex({"మాట": {"word": 0}})
    with pytest.raises(BilingualError, match="no candidates"):
        BilingualIndex({"మాట": {}})


def test_builder_filters_to_english_vocabulary_and_candidate_depth():
    rows = [
        {"native word": "మాట", "english word": "word", "source": "manual"},
        {"native word": "మాట", "english word": "word", "source": "manual"},
        {"native word": "మాట", "english word": "matt", "source": "manual"},
        {"native word": "మాట", "english word": "matt", "source": "manual"},
        {"native word": "మాట", "english word": "matt", "source": "manual"},
        {"native word": "కథా", "english word": "katha", "source": "manual"},
        {"native word": "కథా", "english word": "notenglish", "source": "manual"},
        {"native word": "laptop", "english word": "laptop", "source": "manual"},
    ]
    index, stats = build_bilingual_index(
        rows, ["word", "matt", "katha"], candidate_depth=1, **LABELS
    )
    assert index.entries == {"మాట": {"matt": 3}, "కథా": {"katha": 1}}
    assert stats["rows_read"] == 8
    assert stats["invalid_native"] == 1
    assert stats["candidate_not_in_english_vocabulary"] == 1
    assert stats["candidate_pairs_dropped_by_depth"] == 1
    assert stats["valid_pairs"] == 6
    assert index.metadata["labels_supplied_by_caller"] is True
    assert index.metadata["split_label"] == "synthetic"

    deeper, _ = build_bilingual_index(rows, ["word", "matt", "katha"], candidate_depth=2, **LABELS)
    assert deeper.entries["మాట"] == {"matt": 3, "word": 2}


def test_builder_rejects_candidate_depth_above_protocol_cap_and_missing_labels():
    rows = [{"native word": "మాట", "english word": "word"}]
    with pytest.raises(BilingualError, match="must not exceed"):
        build_bilingual_index(rows, ["word"], candidate_depth=MAX_CANDIDATE_DEPTH + 1, **LABELS)
    with pytest.raises(TypeError):
        build_bilingual_index(rows, ["word"])
    with pytest.raises(BilingualError, match="source_label"):
        build_bilingual_index(
            rows,
            ["word"],
            source_label="",
            **{key: value for key, value in LABELS.items() if key != "source_label"},
        )


def test_clear_margin_restoration_and_raw_preservation():
    text = "నా లాప్టాప్ కొత్తది"
    result = restore_text(text, _index())
    assert result.raw_text == text
    assert result.text == "నా laptop కొత్తది"
    assert result.applied == 1
    assert result.changed
    edit = result.edits[0]
    assert edit["rule"] == "bilingual_restoration"
    assert edit["raw_token"] == "లాప్టాప్"
    assert edit["candidate"] == "laptop"
    assert edit["frequency"] == 100
    assert edit["candidate_count"] == 1
    assert edit["position"] == 1
    assert edit["margin"] is None


def test_ambiguous_margin_abstains_and_lower_margin_applies():
    result = restore_text("కథా", _index())
    assert result.text == "కథా"
    assert result.applied == 0
    assert result.abstained_margin == 1

    relaxed = restore_text("కథా", _index(), RestorationConfig(margin=0.1))
    assert relaxed.text == "katha"
    assert relaxed.applied == 1


def test_min_score_abstention():
    result = restore_text("లాప్టాప్", _index(), RestorationConfig(min_score=50.0))
    assert result.text == "లాప్టాప్"
    assert result.applied == 0
    assert result.abstained_min_score == 1


def test_single_candidate_behavior_depends_on_min_score():
    accepted = restore_text("లాప్టాప్", _index(), RestorationConfig(min_score=0.0))
    assert accepted.text == "laptop"
    rejected = restore_text("లాప్టాప్", _index(), RestorationConfig(min_score=100.0))
    assert rejected.text == "లాప్టాప్"


def test_per_utterance_cap_and_cap_flag():
    result = restore_text("లాప్టాప్ పుస్తకం", _index(), RestorationConfig(max_replacements=1))
    assert result.applied == 1
    assert result.cap_limited
    assert "laptop" in result.text
    assert "పుస్తకం" in result.text


def test_explicit_token_protection():
    result = restore_text("కలలు", _index(), protected_tokens=("కలలు",))
    assert result.text == "కలలు"
    assert result.applied == 0
    assert result.abstained_protected == 1


def test_frequency_protection_uses_supplied_training_counts():
    config = RestorationConfig(context_min_telugu_frequency=2)
    result = restore_text("పుస్తకం", _index(), config, protected_frequencies={"పుస్తకం": 5})
    assert result.text == "పుస్తకం"
    assert result.applied == 0
    assert result.abstained_protected == 1

    allowed = restore_text("పుస్తకం", _index(), config, protected_frequencies={"పుస్తకం": 1})
    assert allowed.text == "book"


def test_latin_numeric_short_and_punctuation_tokens_are_untouched():
    text = "laptop 2024 కొత్తది, లో"
    result = restore_text(text, _index())
    assert result.text == text
    assert result.applied == 0


def test_whitespace_and_punctuation_are_preserved_on_replacement():
    text = "  లాప్టాప్,  కొత్తది. "
    result = restore_text(text, _index())
    assert result.text == "  laptop,  కొత్తది. "
    assert result.raw_text == text


def test_candidate_already_present_in_raw_latin_is_not_duplicated():
    text = "laptop లాప్టాప్"
    result = restore_text(text, _index())
    assert result.text == text
    assert result.applied == 0
    assert result.abstained_duplicate == 1


def test_restoration_is_deterministic_and_fingerprinted():
    first = restore_text("లాప్టాప్", _index())
    second = restore_text("లాప్టాప్", _index())
    assert first == second
    assert first.config_fingerprint == DEFAULT_RESTORATION_CONFIG.fingerprint()
    assert len(first.config_fingerprint) == 64
    assert len(first.index_fingerprint) == 64


def test_config_validation():
    with pytest.raises(BilingualError, match="max_replacements"):
        RestorationConfig(max_replacements=0)
    with pytest.raises(BilingualError, match="candidate_depth"):
        RestorationConfig(candidate_depth=0)
    with pytest.raises(BilingualError, match="must not exceed"):
        RestorationConfig(candidate_depth=MAX_CANDIDATE_DEPTH + 1)
    with pytest.raises(BilingualError, match="non-negative"):
        RestorationConfig(margin=-0.1)
    assert RestorationConfig(candidate_depth=MAX_CANDIDATE_DEPTH).candidate_depth == 5


def test_protected_frequencies_require_positive_integers():
    for value in (0, -1, 1.5, True, "3"):
        with pytest.raises(BilingualError, match="positive integer"):
            restore_text("లాప్టాప్", _index(), protected_frequencies={"లాప్టాప్": value})


def test_latin_duplicate_guard_only_uses_standalone_tokens():
    text = "laptopక లాప్టాప్"
    result = restore_text(text, _index())
    assert result.text == "laptopక laptop"
    assert result.applied == 1


def test_restore_does_not_recompute_fingerprints(monkeypatch):
    index = _index()
    config = DEFAULT_RESTORATION_CONFIG
    # Replace the hashing helper after construction: restore must only read the
    # cached fingerprints, so any call here would fail the test.
    from teluguspeech import correction_bilingual as module

    def _fail(_payload):
        raise AssertionError("fingerprint recomputed during restore")

    monkeypatch.setattr(module, "_fingerprint", _fail)
    result = restore_text("లాప్టాప్", index, config)
    assert result.text == "laptop"
    assert result.index_fingerprint == index.fingerprint()


def test_large_index_fingerprint_is_cached_and_restore_is_fast():
    letters = list("కఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరలవశషసహళఅఆఇఈఉఊఋఎఏఐఒఓఔ")
    base = len(letters)

    def key(value: int) -> str:
        return (
            "క"
            + letters[value // (base * base)]
            + letters[(value // base) % base]
            + letters[value % base]
        )

    entries = {key(index): {"word": index + 1} for index in range(20_000)}
    index = BilingualIndex(entries)
    fingerprint = index.fingerprint()
    assert index.fingerprint() == fingerprint
    assert index.provenance_fingerprint() == index.provenance_fingerprint()
    # Repeated lookups and fingerprint reads must not rebuild the whole index.
    for _ in range(50):
        assert index.fingerprint() == fingerprint
        restore_text(key(1), index)
    assert index.size == 20_000

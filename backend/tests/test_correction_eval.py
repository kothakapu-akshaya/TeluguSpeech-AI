"""C5 safety probes and overcorrection alignment/audit tests."""

from __future__ import annotations

import json
from pathlib import Path

from teluguspeech.correction_eval import (
    align_tokens,
    overcorrection_counts,
    reference_correct_hypothesis_indices,
)
from teluguspeech.correction_lexical import FrequencyVocabulary, correct_lexical_text
from teluguspeech.correction_repetition import collapse_repetitions

FIXTURE = Path(__file__).parent / "fixtures" / "correction_safety_probes.json"


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_align_tokens_match_substitution_insertion_and_deletion():
    insertion = align_tokens(["ఒక", "మాట"], ["ఒక", "కొత్త", "మాట"])
    assert [step.operation for step in insertion] == ["match", "insertion", "match"]
    assert reference_correct_hypothesis_indices(
        ["ఒక", "మాట"], ["ఒక", "కొత్త", "మాట"]
    ) == {0, 2}

    substitution = align_tokens(["ఒక", "మాట"], ["ఒక", "కొత్త"])
    assert [step.operation for step in substitution] == ["match", "substitution"]
    assert reference_correct_hypothesis_indices(["ఒక", "మాట"], ["ఒక", "కొత్త"]) == {0}

    deletion = align_tokens(["ఒక", "మాట"], ["ఒక"])
    assert [step.operation for step in deletion] == ["match", "deletion"]
    assert reference_correct_hypothesis_indices(["ఒక", "మాట"], ["ఒక"]) == {0}


def test_overcorrection_counts_reference_correct_changes():
    counts = overcorrection_counts(
        ["ఒక", "మంచి", "మాట"],
        ["ఒక", "మంచి", "మాట"],
        [1, 2],
    )
    assert counts["reference_correct_tokens"] == 3
    assert counts["corrected_reference_correct_tokens"] == 2
    assert counts["overcorrection_rate"] == 2 / 3


def test_overcorrection_ignores_corrections_to_wrong_tokens():
    counts = overcorrection_counts(
        ["ఒక", "మాట"],
        ["ఒక", "తప్పు"],
        [1],
    )
    assert counts["reference_correct_tokens"] == 1
    assert counts["corrected_reference_correct_tokens"] == 0
    assert counts["overcorrection_rate"] == 0.0


def test_overcorrection_rate_is_null_with_no_reference_correct_tokens():
    counts = overcorrection_counts(["ఒక"], ["వేరే"], [0])
    assert counts["reference_correct_tokens"] == 0
    assert counts["overcorrection_rate"] is None


def test_safety_probe_fixture_expected_decisions_hold():
    fixture = _load_fixture()
    vocabulary = FrequencyVocabulary(fixture["vocabulary"])
    observations = []
    for probe in fixture["probes"]:
        # Mirror the implemented C4 order: C2 repetition removal, then C3.
        repeated = collapse_repetitions(probe["text"])
        lexical = correct_lexical_text(repeated.text, vocabulary)
        edits = len(lexical.edits) + len(repeated.removals)
        observations.append((probe["probe_id"], probe["expectation"], edits))

    failures = [
        f"{probe_id}: expected {expectation}, got {edits} edit(s)"
        for probe_id, expectation, edits in observations
        if (expectation == "no_change" and edits != 0)
        or (expectation == "change" and edits == 0)
    ]
    assert not failures, failures


def test_probe_categories_cover_required_risks():
    fixture = _load_fixture()
    categories = {probe["category"] for probe in fixture["probes"]}
    assert {
        "negation",
        "numerals",
        "name",
        "latin",
        "emphasis",
        "short",
        "code_mixed",
    } <= categories

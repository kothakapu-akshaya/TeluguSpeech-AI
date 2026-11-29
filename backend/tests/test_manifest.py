"""Manifest and reference schema tests."""

from __future__ import annotations

import pytest

from teluguspeech.io_utils import write_jsonl
from teluguspeech.manifest import (
    ManifestError,
    load_manifest,
    load_references,
    manifest_summary,
    missing_audio,
    validate_manifest_records,
)


def valid_record(utt_id: str = "u1", **overrides):
    record = {
        "utt_id": utt_id,
        "audio_path": f"audio/{utt_id}.wav",
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "license": "CC-BY-4.0",
        "duration_s": 8.4,
        "speaker_id": "170880",
        "gender": "MALE",
        "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
    }
    record.update(overrides)
    return record


def test_valid_manifest_roundtrip(tmp_path):
    path = tmp_path / "manifest.jsonl"
    write_jsonl(path, [valid_record("u1"), valid_record("u2")])
    records = load_manifest(path)
    assert [record.utt_id for record in records] == ["u1", "u2"]
    assert records[0].speaker_id == "170880"


def test_reference_field_in_manifest_is_rejected():
    with pytest.raises(ManifestError, match="unknown field"):
        validate_manifest_records([valid_record(reference="రహస్యం")])


def test_missing_required_field_is_rejected():
    record = valid_record()
    del record["license"]
    with pytest.raises(ManifestError, match="missing required field"):
        validate_manifest_records([record])


def test_duplicate_utt_id_is_rejected():
    with pytest.raises(ManifestError, match="duplicate utt_id"):
        validate_manifest_records([valid_record("u1"), valid_record("u1")])


@pytest.mark.parametrize(
    "bad_path",
    ["/abs/path.wav", "../escape.wav", "audio/../../escape.wav", "audio/file.txt", "audio\\file.wav"],
)
def test_bad_audio_paths_are_rejected(bad_path):
    with pytest.raises(ManifestError, match="audio_path"):
        validate_manifest_records([valid_record(audio_path=bad_path)])


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf"), "8.4", True])
def test_bad_durations_are_rejected(duration):
    with pytest.raises(ManifestError, match="duration_s"):
        validate_manifest_records([valid_record(duration_s=duration)])


def test_optional_speaker_metadata_may_be_null():
    records = validate_manifest_records([valid_record(speaker_id=None, gender=None)])
    assert records[0].speaker_id is None


def test_missing_audio_detection(tmp_path):
    records = validate_manifest_records([valid_record("u1"), valid_record("u2")])
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "u1.wav").write_bytes(b"placeholder")
    assert missing_audio(records, tmp_path) == ["u2"]


def test_manifest_summary_counts_speakers_and_duration():
    records = validate_manifest_records(
        [
            valid_record("u1", speaker_id="1", duration_s=2.0),
            valid_record("u2", speaker_id="1", duration_s=4.0),
            valid_record("u3", speaker_id=None, duration_s=6.0),
        ]
    )
    summary = manifest_summary(records)
    assert summary["utterances"] == 3
    assert summary["total_audio_s"] == 12.0
    assert summary["speakers_with_metadata"] == 1
    assert summary["speakers_missing_metadata"] == 1


def test_references_roundtrip_and_validation(tmp_path):
    path = tmp_path / "refs.jsonl"
    write_jsonl(
        path,
        [
            {"utt_id": "u1", "reference": "ఒక వాక్యం"},
            {"utt_id": "u2", "reference": "మరొక వాక్యం"},
        ],
    )
    references = load_references(path)
    assert references["u1"] == "ఒక వాక్యం"


def test_references_reject_unknown_fields_and_duplicates(tmp_path):
    path = tmp_path / "refs.jsonl"
    write_jsonl(path, [{"utt_id": "u1", "reference": "ఒక", "normalized": "ఒక"}])
    with pytest.raises(ManifestError, match="unknown field"):
        load_references(path)

    write_jsonl(
        path,
        [
            {"utt_id": "u1", "reference": "ఒక"},
            {"utt_id": "u1", "reference": "రెండు"},
        ],
    )
    with pytest.raises(ManifestError, match="duplicate utt_id"):
        load_references(path)


def test_empty_reference_is_rejected(tmp_path):
    path = tmp_path / "refs.jsonl"
    write_jsonl(path, [{"utt_id": "u1", "reference": "   "}])
    with pytest.raises(ManifestError, match="reference"):
        load_references(path)

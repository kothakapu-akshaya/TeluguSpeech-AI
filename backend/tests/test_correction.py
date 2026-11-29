"""Conservative correction: identity, audit, preservation, and provenance tests."""

from __future__ import annotations

import json

import pytest

from teluguspeech.config import NormalizationConfig
from teluguspeech.correction import (
    CORRECTION_FINGERPRINT,
    CORRECTION_VERSION,
    CorrectionError,
    correct_record,
    correct_text,
    run_correct,
)
from teluguspeech.io_utils import read_jsonl, sha256_file, write_json, write_jsonl
from teluguspeech.score import run_score

MODEL_ID = "vasista22/whisper-telugu-small"
MODEL_REVISION = "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc"
CONFIG_FINGERPRINT = "a" * 64


def _manifest_record(utt_id: str) -> dict:
    return {
        "utt_id": utt_id,
        "audio_path": f"audio/{utt_id}.wav",
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "license": "CC-BY-4.0",
        "duration_s": 1.0,
        "speaker_id": "1",
    }


def _prediction(utt_id: str, hypothesis: str, **overrides) -> dict:
    record = {
        "schema_version": 1,
        "utt_id": utt_id,
        "hypothesis": hypothesis,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "config_fingerprint": CONFIG_FINGERPRINT,
        "generated_tokens": 10,
        "truncated": False,
    }
    record.update(overrides)
    return record


def _setup_run(tmp_path, hypotheses: list[tuple[str, str]]):
    manifest_path = tmp_path / "manifest.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    run_meta_path = tmp_path / "run_meta.json"

    write_jsonl(
        manifest_path,
        [_manifest_record(utt_id) for utt_id, _ in hypotheses],
    )
    write_jsonl(
        predictions_path,
        [_prediction(utt_id, hypothesis) for utt_id, hypothesis in hypotheses],
    )
    write_json(
        run_meta_path,
        {
            "schema_version": 1,
            "status": "completed",
            "config_fingerprint": CONFIG_FINGERPRINT,
            "predictions_file": predictions_path.name,
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
                "summary": {"utterances": len(hypotheses)},
            },
            "model": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
            },
        },
    )
    return manifest_path, predictions_path, run_meta_path


def test_correct_text_identity():
    text = "ఒక రెండు మూడు"
    corrected, edits = correct_text(text)
    assert corrected == text
    assert edits == []


def test_correct_text_collapses_only_whitespace():
    text = "  ఒక\tరెండు\n\nమూడు  "
    corrected, edits = correct_text(text)
    assert corrected == "ఒక రెండు మూడు"
    assert edits == [{"rule": "collapse_whitespace", "count": 1}]


def test_telugu_latin_names_numbers_negation_and_entities_are_preserved():
    text = "Carpanedo 2024  కాదు ఇరాక్  Family"
    corrected, _ = correct_text(text)
    assert corrected.split() == text.split()
    assert "".join(corrected.split()) == "".join(text.split())
    assert "Carpanedo" in corrected
    assert "2024" in corrected
    assert "కాదు" in corrected
    assert "ఇరాక్" in corrected


def test_unknown_words_are_not_rewritten():
    text = "అపరిచితపదం zzzz"
    corrected, edits = correct_text(text)
    assert corrected == text
    assert edits == []


def test_correction_is_deterministic_and_has_stable_identity():
    text = "  ఒక   వాక్యం "
    first = correct_text(text)
    second = correct_text(text)
    assert first == second
    assert len(CORRECTION_FINGERPRINT) == 64
    assert CORRECTION_VERSION == "stage3-format-v1"


def test_correct_record_preserves_raw_text_and_audits_edit():
    record = _prediction("u1", "  ఒక   వాక్యం ")
    corrected = correct_record(record)

    assert corrected["hypothesis"] == "  ఒక   వాక్యం "
    assert corrected["corrected_hypothesis"] == "ఒక వాక్యం"
    assert corrected["correction"] == {
        "version": CORRECTION_VERSION,
        "fingerprint": CORRECTION_FINGERPRINT,
        "changed": True,
        "edits": [{"rule": "collapse_whitespace", "count": 1}],
    }
    assert corrected["model_id"] == MODEL_ID


def test_correct_record_noop_still_has_metadata():
    record = _prediction("u1", "ఒక వాక్యం")
    corrected = correct_record(record)
    assert corrected["hypothesis"] == "ఒక వాక్యం"
    assert corrected["corrected_hypothesis"] == "ఒక వాక్యం"
    assert corrected["correction"]["changed"] is False
    assert corrected["correction"]["edits"] == []


def test_correct_text_rejects_non_string():
    with pytest.raises(CorrectionError, match="hypothesis must be str"):
        correct_text(None)  # type: ignore[arg-type]


def test_correct_record_rejects_non_string_hypothesis():
    record = _prediction("u1", "ignored")
    record["hypothesis"] = 1
    with pytest.raises(CorrectionError, match="'hypothesis' must be a string"):
        correct_record(record)


def test_reference_fields_are_rejected():
    record = _prediction("u1", "ఒక వాక్యం", reference="కాదు")
    with pytest.raises(CorrectionError, match="reference field"):
        correct_record(record)


def test_already_corrected_input_is_rejected():
    record = _prediction("u1", "ఒక వాక్యం", corrected_hypothesis="ఒక వాక్యం")
    with pytest.raises(CorrectionError, match="already contain correction fields"):
        correct_record(record)


def test_run_correct_writes_new_artifact_and_metadata(tmp_path):
    manifest, predictions, run_meta = _setup_run(
        tmp_path,
        [("u1", "  ఒక   వాక్యం "), ("u2", "రెండు వాక్యం")],
    )
    source_hash = sha256_file(predictions)
    out = tmp_path / "predictions_corrected.jsonl"
    meta = tmp_path / "correction_meta.json"

    result = run_correct(predictions, manifest, run_meta, out, meta_out=meta)

    assert sha256_file(predictions) == source_hash
    assert result["utterances"] == 2
    assert result["changed_utterances"] == 1
    assert result["changed_utterance_ids"] == ["u1"]
    assert result["edits_by_rule"] == {"collapse_whitespace": 1}
    assert result["model"] == {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
    }
    assert result["meta_file"] == str(meta)

    rows = read_jsonl(out)
    assert [row["hypothesis"] for row in rows] == ["  ఒక   వాక్యం ", "రెండు వాక్యం"]
    assert [row["corrected_hypothesis"] for row in rows] == ["ఒక వాక్యం", "రెండు వాక్యం"]
    assert rows[0]["correction"]["changed"] is True
    assert rows[1]["correction"]["changed"] is False

    saved = json.loads(meta.read_text(encoding="utf-8"))
    assert saved["source_predictions_sha256"] == source_hash
    assert saved["run_meta"]["model_metadata_present"] is True


def test_run_correct_refuses_to_overwrite_source(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    with pytest.raises(CorrectionError, match="source predictions"):
        run_correct(predictions, manifest, run_meta, predictions)


@pytest.mark.parametrize("target", ["manifest", "run_meta"])
def test_run_correct_refuses_to_overwrite_provenance_inputs(tmp_path, target):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    target_path = manifest if target == "manifest" else run_meta
    with pytest.raises(CorrectionError, match="correction input"):
        run_correct(
            predictions,
            manifest,
            run_meta,
            target_path,
            overwrite=True,
        )


def test_run_correct_refuses_metadata_collision_with_run_meta(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    with pytest.raises(CorrectionError, match="collides"):
        run_correct(
            predictions,
            manifest,
            run_meta,
            tmp_path / "out.jsonl",
            meta_out=run_meta,
            overwrite=True,
        )


def test_run_correct_refuses_existing_output_without_overwrite(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    out = tmp_path / "predictions_corrected.jsonl"
    out.write_text("occupied\n", encoding="utf-8")
    with pytest.raises(CorrectionError, match="already exists"):
        run_correct(predictions, manifest, run_meta, out)


def test_run_correct_rejects_manifest_hash_mismatch(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    meta = json.loads(run_meta.read_text(encoding="utf-8"))
    meta["manifest"]["sha256"] = "b" * 64
    write_json(run_meta, meta)
    with pytest.raises(CorrectionError, match="SHA-256"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_missing_prediction(tmp_path):
    manifest, predictions, run_meta = _setup_run(
        tmp_path, [("u1", "ఒక వాక్యం"), ("u2", "రెండు వాక్యం")]
    )
    rows = read_jsonl(predictions)
    write_jsonl(predictions, rows[:1])
    with pytest.raises(CorrectionError, match="no prediction"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_extra_prediction(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    rows = read_jsonl(predictions)
    write_jsonl(predictions, [*rows, _prediction("u2", "రెండు వాక్యం")])
    with pytest.raises(CorrectionError, match="not in the manifest"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_truncated_row(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    rows = read_jsonl(predictions)
    rows[0]["truncated"] = True
    write_jsonl(predictions, rows)
    with pytest.raises(CorrectionError, match="truncated"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_inconsistent_config_fingerprint(tmp_path):
    manifest, predictions, run_meta = _setup_run(
        tmp_path, [("u1", "ఒక వాక్యం"), ("u2", "రెండు వాక్యం")]
    )
    rows = read_jsonl(predictions)
    rows[1]["config_fingerprint"] = "c" * 64
    write_jsonl(predictions, rows)
    with pytest.raises(CorrectionError, match="multiple config fingerprints"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_inconsistent_model(tmp_path):
    manifest, predictions, run_meta = _setup_run(
        tmp_path, [("u1", "ఒక వాక్యం"), ("u2", "రెండు వాక్యం")]
    )
    rows = read_jsonl(predictions)
    rows[1]["model_revision"] = "other"
    write_jsonl(predictions, rows)
    with pytest.raises(CorrectionError, match="multiple model identities"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_rejects_non_completed_run(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    meta = json.loads(run_meta.read_text(encoding="utf-8"))
    meta["status"] = "running"
    write_json(run_meta, meta)
    with pytest.raises(CorrectionError, match="completed prediction run"):
        run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")


def test_run_correct_accepts_missing_model_block_and_records_source(tmp_path):
    manifest, predictions, run_meta = _setup_run(tmp_path, [("u1", "ఒక వాక్యం")])
    meta = json.loads(run_meta.read_text(encoding="utf-8"))
    del meta["model"]
    write_json(run_meta, meta)

    result = run_correct(predictions, manifest, run_meta, tmp_path / "out.jsonl")
    assert result["run_meta"]["model_metadata_present"] is False
    assert result["run_meta"]["model_source"] == "prediction_rows"
    assert result["model"]["model_id"] == MODEL_ID


def test_corrected_artifact_remains_score_compatible(tmp_path):
    manifest, predictions, run_meta = _setup_run(
        tmp_path, [("u1", "  ఒక   వాక్యం ")]
    )
    references = tmp_path / "references.jsonl"
    write_jsonl(references, [{"utt_id": "u1", "reference": "ఒక వాక్యం"}])
    out = tmp_path / "predictions_corrected.jsonl"
    run_correct(predictions, manifest, run_meta, out)

    metrics = run_score(
        out,
        references,
        tmp_path / "metrics.json",
        NormalizationConfig(),
    )
    assert metrics["corpus"]["wer"] == 0.0
    assert metrics["corpus"]["cer"] == 0.0

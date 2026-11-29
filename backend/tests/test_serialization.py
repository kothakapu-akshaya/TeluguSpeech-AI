"""JSON/JSONL serialization and prediction-record schema tests."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.config import InferenceConfig, ModelConfig
from teluguspeech.io_utils import (
    SerializationError,
    read_jsonl,
    write_json,
    write_jsonl,
)
from teluguspeech.predict import _predict_one


class FakeRunner:
    model_cfg = ModelConfig(model_id="owner/model", revision="deadbeef")
    inference_cfg = InferenceConfig()

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> dict:
        return {
            "hypothesis": "పరీక్ష వాక్యం",
            "generated_tokens": 12,
            "truncated": False,
            "inference_s": 0.25,
            "audio_duration_s": samples.size / sample_rate,
            "real_time_factor": 0.5,
            "peak_rss_mb": 100.0,
        }


def test_jsonl_roundtrip_preserves_telugu(tmp_path):
    path = tmp_path / "records.jsonl"
    records = [
        {"utt_id": "u1", "text": "తెలుగు వాక్యం"},
        {"utt_id": "u2", "text": "English మిశ్రమం"},
    ]
    write_jsonl(path, records)
    assert read_jsonl(path) == records


def test_jsonl_reports_bad_line_numbers(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(SerializationError, match=":2:"):
        read_jsonl(path)


def test_jsonl_rejects_non_object_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(SerializationError, match="JSON object"):
        read_jsonl(path)


def test_json_write_is_atomic_and_replaces_content(tmp_path):
    path = tmp_path / "meta.json"
    write_json(path, {"a": 1})
    write_json(path, {"a": 2})
    import json

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 2}
    assert not list(tmp_path.glob("*.tmp"))


def test_prediction_record_schema_and_no_references(tmp_path):
    audio_path = tmp_path / "audio" / "u1.wav"
    audio_path.parent.mkdir()
    sf.write(str(audio_path), np.zeros(8000, dtype=np.float32), 16000)
    from teluguspeech.manifest import ManifestRecord

    record = ManifestRecord(
        utt_id="u1",
        audio_path="audio/u1.wav",
        dataset="google/fleurs",
        config="te_in",
        split="test",
        license="CC-BY-4.0",
        duration_s=0.5,
        speaker_id="170880",
    )
    prediction = _predict_one(FakeRunner(), record, tmp_path, "fingerprint")

    required = {
        "schema_version",
        "utt_id",
        "audio_path",
        "hypothesis",
        "model_id",
        "model_revision",
        "config_fingerprint",
        "dataset",
        "dataset_config",
        "split",
        "speaker_id",
        "language",
        "task",
        "num_beams",
        "max_new_tokens",
        "use_cache",
        "audio_duration_s",
        "audio_original_sample_rate",
        "audio_original_channels",
        "resampled",
        "inference_s",
        "real_time_factor",
        "generated_tokens",
        "truncated",
        "peak_rss_mb",
        "created_at",
    }
    assert required <= set(prediction)
    assert not any(key.startswith("reference") for key in prediction)
    assert prediction["hypothesis"] == "పరీక్ష వాక్యం"
    assert prediction["audio_original_sample_rate"] == 16000
    assert prediction["truncated"] is False

    out = tmp_path / "predictions.jsonl"
    write_jsonl(out, [prediction])
    assert read_jsonl(out)[0]["utt_id"] == "u1"

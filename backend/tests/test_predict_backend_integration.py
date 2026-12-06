"""Prediction-pipeline integration for explicit research backends."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import teluguspeech.predict as predict
from teluguspeech.asr.base import TIMING_METHOD_E2E, ASRError, TranscriptionResult
from teluguspeech.config import RunConfig

SHA = "e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6"


def _config_dict() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["backend"] = {
        "family": "wav2vec2_ctc",
        "artifact": {
            "filename": "model.safetensors",
            "sha256": SHA,
            "size": 377771080,
            "format": "safetensors",
        },
        "settings": {"decoding": "greedy", "blank_token_id": 1, "word_delimiter": "|"},
    }
    return data


def _manifest(tmp_path: Path, duration_s: float) -> Path:
    rows = [
        {
            "utt_id": "u1",
            "audio_path": "audio/u1.wav",
            "dataset": "synthetic",
            "config": "te_in",
            "split": "test",
            "license": "CC0-1.0",
            "duration_s": duration_s,
            "speaker_id": "synthetic",
        }
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    (tmp_path / "audio").mkdir(exist_ok=True)
    (tmp_path / "audio" / "u1.wav").write_bytes(b"")
    return path


def _audio(samples: int = 16000):
    return SimpleNamespace(
        samples=np.zeros(samples, dtype=np.float32),
        sample_rate=16000,
        original_sample_rate=16000,
        original_channels=1,
        resampled=False,
    )


class FakeCTCBackend:
    family = "wav2vec2_ctc"
    timing_method = TIMING_METHOD_E2E
    input_window_s = None
    required_sample_rate = 16000

    def __init__(self, config: RunConfig, fail: bool = False):
        self.model_cfg = config.model
        self.inference_cfg = config.inference
        self.backend_cfg = config.backend
        self.fail = fail

    def transcribe(self, samples, sample_rate):
        if self.fail:
            raise ASRError("simulated inference failure")
        duration = samples.size / float(sample_rate)
        return TranscriptionResult(
            hypothesis="hello",
            inference_s=0.5,
            audio_duration_s=duration,
            diagnostics={
                "decoder": "ctc_greedy",
                "frame_count": 42,
                "empty": False,
                "peak_rss_mb": 100.0,
            },
        )

    def metadata(self):
        return {
            "family": self.family,
            "model_id": self.model_cfg.model_id,
            "model_revision": self.model_cfg.revision,
            "artifact_sha256": self.backend_cfg.artifact.sha256,
            "timing_method": self.timing_method,
        }


class FakeWhisperBackend(FakeCTCBackend):
    family = "whisper"
    input_window_s = 30.0

    def transcribe(self, samples, sample_rate):
        duration = samples.size / float(sample_rate)
        return TranscriptionResult(
            hypothesis="whisper text",
            inference_s=0.5,
            audio_duration_s=duration,
            diagnostics={
                "decoder": "whisper_greedy",
                "generated_tokens": 5,
                "truncated": False,
                "peak_rss_mb": 100.0,
            },
        )


def _patch(monkeypatch, backend_factory, samples=16000):
    monkeypatch.setattr(predict, "load_audio", lambda *_a, **_k: _audio(samples))
    monkeypatch.setattr(
        predict,
        "build_backend",
        lambda model, inference, backend: backend_factory(
            SimpleNamespace(model=model, inference=inference, backend=backend)
        ),
    )


def test_research_prediction_schema_separates_frames_from_tokens(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    out = tmp_path / "run"
    _patch(monkeypatch, FakeCTCBackend)

    summary = predict.run_predict(config, manifest, tmp_path, out)
    assert summary["status"] == "completed"

    row = json.loads((out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["asr_family"] == "wav2vec2_ctc"
    assert row["decoder"] == "ctc_greedy"
    assert row["generated_tokens"] is None
    assert row["truncated"] is False
    assert row["backend_diagnostics"]["frame_count"] == 42
    assert row["timing_method"] == TIMING_METHOD_E2E
    assert row["status"] == "ok"
    assert row["artifact"]["sha256"] == SHA
    assert row["language"] is None
    assert not any(key.startswith("reference") for key in row)


def test_research_run_meta_records_backend_and_timing(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    out = tmp_path / "run"
    _patch(monkeypatch, FakeCTCBackend)

    predict.run_predict(config, manifest, tmp_path, out)
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["backend"]["family"] == "wav2vec2_ctc"
    assert meta["timing_method"] == TIMING_METHOD_E2E
    assert meta["run_config"]["backend"]["artifact"]["sha256"] == SHA


def test_ctc_backend_accepts_audio_longer_than_whisper_window(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 31.0)
    out = tmp_path / "run"
    _patch(monkeypatch, FakeCTCBackend, samples=31 * 16000)

    summary = predict.run_predict(config, manifest, tmp_path, out)
    assert summary["status"] == "completed"


def _whisper_config_dict() -> dict:
    data = _config_dict()
    data["backend"]["family"] = "whisper"
    data["backend"]["settings"] = {"decoding": "greedy", "prompt_style": "language_task"}
    return data


def test_whisper_research_backend_rejects_audio_over_window(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_whisper_config_dict())
    manifest = _manifest(tmp_path, 31.0)
    out = tmp_path / "run"
    called = {"build": False}

    def factory(_config):
        called["build"] = True
        return FakeWhisperBackend(_config)

    monkeypatch.setattr(predict, "load_audio", lambda *_a, **_k: _audio(31 * 16000))
    monkeypatch.setattr(predict, "build_backend", lambda m, i, b: factory(SimpleNamespace(model=m, inference=i, backend=b)))

    with pytest.raises(predict.PredictError, match="30-second"):
        predict.run_predict(config, manifest, tmp_path, out)
    assert called["build"] is False


def test_allow_download_is_rejected_for_research_backends(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    with pytest.raises(predict.PredictError, match="allow-download"):
        predict.run_predict(config, manifest, tmp_path, tmp_path / "run", allow_download=True)


def test_resume_rejects_changed_backend_identity(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    out = tmp_path / "run"
    out.mkdir()
    (out / "predictions.jsonl").write_text("", encoding="utf-8")

    changed = copy.deepcopy(config.to_dict())
    changed["backend"]["settings"]["blank_token_id"] = 0
    meta = {
        "config_fingerprint": config.fingerprint(),
        "manifest": {"sha256": predict.sha256_file(manifest)},
        "run_config": changed,
    }
    (out / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(predict.PredictError, match="backend configuration differs"):
        predict.run_predict(config, manifest, tmp_path, out, resume=True)


def test_resume_accepts_matching_backend_identity(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    out = tmp_path / "run"
    out.mkdir()
    (out / "predictions.jsonl").write_text("", encoding="utf-8")
    meta = {
        "config_fingerprint": config.fingerprint(),
        "manifest": {"sha256": predict.sha256_file(manifest)},
        "timing_method": TIMING_METHOD_E2E,
        "run_config": config.to_dict(),
    }
    (out / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _patch(monkeypatch, FakeCTCBackend)

    summary = predict.run_predict(config, manifest, tmp_path, out, resume=True)
    assert summary["status"] == "completed"


def test_inference_failure_is_reported_not_silently_dropped(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_config_dict())
    manifest = _manifest(tmp_path, 1.0)
    out = tmp_path / "run"
    _patch(monkeypatch, lambda cfg: FakeCTCBackend(cfg, fail=True))

    with pytest.raises(predict.PredictError, match="simulated inference failure"):
        predict.run_predict(config, manifest, tmp_path, out)

    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"


def test_legacy_configuration_has_no_backend_block():
    path = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    config = RunConfig.from_json_file(path)
    assert config.backend is None
    assert "backend" not in config.to_dict()

"""WP5 hardening: trusted pins, resume identity, threads and schema stability."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import teluguspeech.predict as predict
from teluguspeech.asr.base import TIMING_METHOD_E2E
from teluguspeech.asr.threading import (
    ThreadSettingError,
    configure_thread_settings,
    read_thread_settings,
    require_thread_settings,
)
from teluguspeech.asr.trusted_identities import (
    TRUSTED_IDENTITIES,
    lookup_trusted_identity,
)
from teluguspeech.config import RunConfig
from teluguspeech.predict import PredictError, check_resume_meta

MANIFEST_SHA = "b" * 64


def _baseline() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _research_config() -> RunConfig:
    data = _baseline()
    data["backend"] = {
        "family": "wav2vec2_ctc",
        "artifact": {
            "filename": "model.safetensors",
            "sha256": "e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6",
            "size": 377771080,
            "format": "safetensors",
        },
        "settings": {"decoding": "greedy", "blank_token_id": 1, "word_delimiter": "|"},
    }
    return RunConfig.from_dict(data)


def _meta(config: RunConfig, **overrides):
    value = {
        "schema_version": 1,
        "config_fingerprint": config.fingerprint(),
        "manifest": {"sha256": MANIFEST_SHA},
        "timing_method": TIMING_METHOD_E2E if config.backend else None,
        "run_config": config.to_dict(),
    }
    value.update(overrides)
    return value


def test_pinned_identities_match_the_required_models():
    model_a = lookup_trusted_identity(
        "vasista22/whisper-telugu-small",
        "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc",
    )
    model_b = lookup_trusted_identity(
        "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
    )
    model_c = lookup_trusted_identity(
        "swechatelangana/swecha-gonthuka-asr",
        "72dd62ff8ce62a053acbf9ba236a1c53dd2ba875",
    )
    assert model_a is not None and model_a.format == "pytorch"
    assert model_a.size == 967099139
    assert model_b is not None and model_b.size == 966995080
    assert model_c is not None
    assert model_c.filename == "model.safetensors"
    assert model_c.size == 377771080
    assert (
        model_c.sha256
        == "e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6"
    )
    assert len(TRUSTED_IDENTITIES) == 3


def test_resume_accepts_matching_research_identity():
    config = _research_config()
    check_resume_meta(
        _meta(config), config.fingerprint(), MANIFEST_SHA, config
    )


def test_resume_rejects_missing_run_config_when_config_is_supplied():
    config = RunConfig.from_dict(_baseline())
    meta = {
        "schema_version": 1,
        "config_fingerprint": config.fingerprint(),
        "manifest": {"sha256": MANIFEST_SHA},
    }
    with pytest.raises(PredictError, match="no run configuration record"):
        check_resume_meta(meta, config.fingerprint(), MANIFEST_SHA, config)


def test_resume_rejects_changed_artifact_identity():
    config = _research_config()
    meta = _meta(config)
    meta["run_config"]["backend"]["artifact"]["sha256"] = "c" * 64
    with pytest.raises(PredictError, match="backend configuration differs"):
        check_resume_meta(meta, config.fingerprint(), MANIFEST_SHA, config)


def test_resume_rejects_missing_research_timing_method():
    config = _research_config()
    meta = _meta(config, timing_method=None)
    with pytest.raises(PredictError, match="timing method differs"):
        check_resume_meta(meta, config.fingerprint(), MANIFEST_SHA, config)


def test_resume_rejects_legacy_run_with_research_timing_method():
    config = RunConfig.from_dict(_baseline())
    meta = _meta(config, timing_method=TIMING_METHOD_E2E)
    with pytest.raises(PredictError, match="non-legacy timing method"):
        check_resume_meta(meta, config.fingerprint(), MANIFEST_SHA, config)


def test_resume_rejects_unknown_schema_version():
    config = RunConfig.from_dict(_baseline())
    meta = _meta(config, schema_version=99)
    with pytest.raises(PredictError, match="unsupported run schema_version"):
        check_resume_meta(meta, config.fingerprint(), MANIFEST_SHA, config)


class FakeTorch:
    def __init__(self, intra=4, inter=4):
        self.intra = intra
        self.inter = inter
        self.set_intra = None
        self.set_inter = None

    def get_num_threads(self):
        return self.intra

    def get_num_interop_threads(self):
        return self.inter

    def set_num_threads(self, value):
        self.set_intra = value
        self.intra = value

    def set_num_interop_threads(self, value):
        self.set_inter = value
        self.inter = value


def test_thread_settings_are_read_back():
    settings = read_thread_settings(FakeTorch(intra=4, inter=4))
    assert settings.intra_op == 4
    assert settings.inter_op == 4


def test_thread_settings_can_be_configured_and_verified():
    torch = FakeTorch(intra=1, inter=1)
    settings = configure_thread_settings(torch, intra_op=4, inter_op=4)
    assert settings.intra_op == 4
    assert settings.inter_op == 4
    assert torch.set_intra == 4
    assert torch.set_inter == 4
    assert require_thread_settings(torch, intra_op=4, inter_op=4).intra_op == 4


def test_thread_settings_mismatch_fails_closed():
    with pytest.raises(ThreadSettingError, match="do not match"):
        require_thread_settings(FakeTorch(intra=2, inter=3), intra_op=4, inter_op=4)


def test_legacy_prediction_schema_is_unchanged(tmp_path, monkeypatch):
    config = RunConfig.from_dict(_baseline())

    class LegacyRunner:
        model_cfg = config.model
        inference_cfg = config.inference

        def transcribe(self, samples, sample_rate):
            return {
                "hypothesis": "text",
                "audio_duration_s": 1.0,
                "inference_s": 0.5,
                "real_time_factor": 0.5,
                "generated_tokens": 3,
                "truncated": False,
                "peak_rss_mb": 10.0,
            }

    audio = SimpleNamespace(
        samples=np.zeros(16000, dtype=np.float32),
        sample_rate=16000,
        original_sample_rate=16000,
        original_channels=1,
        resampled=False,
    )
    monkeypatch.setattr(predict, "load_audio", lambda *_a, **_k: audio)

    class Record:
        utt_id = "u1"
        audio_path = "audio/u1.wav"
        dataset = "synthetic"
        config = "te_in"
        split = "test"
        speaker_id = "synthetic"

        def audio_file(self, root):
            return Path(root) / self.audio_path

    record = Record()
    row = predict._predict_one(
        LegacyRunner(), record, tmp_path, "f" * 64, input_window=30.0
    )
    historical = {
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
    assert set(row) == historical
    assert "asr_family" not in row
    assert "timing_method" not in row

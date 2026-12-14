"""Explicit backend registry behaviour."""

from __future__ import annotations

import pytest

from teluguspeech.asr import registry
from teluguspeech.asr.base import ASRError
from teluguspeech.config import ArtifactConfig, BackendConfig, InferenceConfig, ModelConfig

SHA = "a" * 64


def _backend_cfg(family: str) -> BackendConfig:
    return BackendConfig(
        family=family,
        artifact=ArtifactConfig(filename="model.safetensors", sha256=SHA),
        settings={},
    )


def test_supported_families_are_explicit():
    assert registry.SUPPORTED_FAMILIES == ("whisper", "wav2vec2_ctc")


def test_input_window_policy_per_family():
    assert registry.input_window_s(_backend_cfg("whisper")) == 30.0
    assert registry.input_window_s(_backend_cfg("wav2vec2_ctc")) is None


def test_build_backend_dispatches_without_loading(tmp_path, monkeypatch):
    import teluguspeech.asr.wav2vec2_ctc as ctc_module
    import teluguspeech.asr.whisper as whisper_module

    sentinel = object()
    calls = {}

    class FakeWhisper:
        @classmethod
        def load(cls, model, inference, backend, cache_dir=None):
            calls["whisper"] = (model, inference, backend, cache_dir)
            return sentinel

    class FakeCTC:
        @classmethod
        def load(cls, model, inference, backend, cache_dir=None):
            calls["ctc"] = (model, inference, backend, cache_dir)
            return sentinel

    monkeypatch.setattr(whisper_module, "WhisperResearchBackend", FakeWhisper)
    monkeypatch.setattr(ctc_module, "Wav2Vec2CTCBackend", FakeCTC)

    model = ModelConfig(model_id="owner/name", revision="a" * 40)
    inference = InferenceConfig()
    for family in ("whisper", "wav2vec2_ctc"):
        assert registry.build_backend(
            model, inference, _backend_cfg(family), cache_dir=str(tmp_path)
        ) is sentinel
    assert calls["whisper"][3] == str(tmp_path)
    assert calls["ctc"][3] == str(tmp_path)


def test_build_backend_for_legacy_config_raises():
    from teluguspeech.config import NormalizationConfig, RunConfig

    model = ModelConfig(model_id="owner/name", revision="a" * 40)
    config = RunConfig(
        model=model, inference=InferenceConfig(), normalization=NormalizationConfig()
    )
    with pytest.raises(ASRError, match="does not select a research backend"):
        registry.build_backend_for_config(config)


def test_unknown_family_is_rejected_by_config():
    from teluguspeech.config import ConfigError

    with pytest.raises(ConfigError, match="backend family"):
        _backend_cfg("bogus")


def test_hybrid_family_is_rejected_by_config():
    # The experimental hybrid is runner-constructed only: configuration must
    # never be able to select it and change default application behaviour.
    from teluguspeech.config import ConfigError

    with pytest.raises(ConfigError, match="backend family"):
        _backend_cfg("hybrid")

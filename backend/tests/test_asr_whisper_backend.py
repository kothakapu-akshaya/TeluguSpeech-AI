"""Whisper research backend tests with mocked Transformers components."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from teluguspeech.asr.artifacts import VerifiedArtifact
from teluguspeech.asr.base import TIMING_METHOD_E2E, TranscriptionResult
from teluguspeech.asr.whisper import WhisperResearchBackend
from teluguspeech.config import ArtifactConfig, BackendConfig, InferenceConfig, ModelConfig

SHA = "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"


class FakeGenerated:
    def __init__(self, ids):
        self.ids = list(ids)

    def __getitem__(self, index):
        assert index == 0
        return SimpleNamespace(tolist=lambda: list(self.ids))


class FakeArray:
    def to(self, device):
        return self


class FakeTorch:
    float32 = "float32"
    cuda = SimpleNamespace(is_available=lambda: False)
    __version__ = "fake"

    def inference_mode(self):
        return contextlib.nullcontext()

    def get_num_threads(self):
        return 4


class FakeProcessor:
    def __call__(self, samples, sampling_rate, return_tensors):
        assert sampling_rate == 16000
        assert return_tensors == "pt"
        return SimpleNamespace(input_features=FakeArray())

    def batch_decode(self, generated, skip_special_tokens=True):
        return [" decoded text "]

    def get_decoder_prompt_ids(self, language, task):
        assert language == "te"
        assert task == "transcribe"
        return [(1, 50299), (2, 50359), (3, 50363)]


class FakeGenerationConfig:
    def __init__(self):
        self.forced_decoder_ids = [[1, None], [2, 50359]]
        self.language = "en"
        self.task = "transcribe"
        self.suppress_tokens = [1]
        self.use_cache = False
        self.decoder_start_token_id = 50258


class FakeModel:
    def __init__(self, ids=None):
        self.ids = ids or [50258, 50299, 50359, 50363, 10]
        self.generation_config = FakeGenerationConfig()

    def generate(self, features, **kwargs):
        self.last_kwargs = kwargs
        return FakeGenerated(self.ids)

    def parameters(self):
        return [SimpleNamespace(numel=lambda: 10)]

    def eval(self):
        return self

    def to(self, device):
        return self


def _config(settings=None, max_new_tokens=440):
    model_cfg = ModelConfig(
        model_id="openai/whisper-small",
        revision="973afd24965f72e36ca33b3055d56a652f456b4d",
    )
    inference = InferenceConfig(max_new_tokens=max_new_tokens)
    artifact = ArtifactConfig(filename="model.safetensors", sha256=SHA, size=966995080)
    backend_cfg = BackendConfig(
        family="whisper",
        artifact=artifact,
        settings=settings if settings is not None else {"decoding": "greedy"},
    )
    return model_cfg, inference, backend_cfg


def _direct(settings=None, ids=None, max_new_tokens=440):
    model_cfg, inference, backend_cfg = _config(settings, max_new_tokens)
    backend = WhisperResearchBackend(model_cfg, inference, backend_cfg)
    backend._processor = FakeProcessor()
    backend._model = FakeModel(ids)
    backend._torch = FakeTorch()
    backend._prompt_ids = []
    backend._forced_ids = []
    return backend


def test_result_is_common_contract_with_whisper_diagnostics():
    backend = _direct()
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert isinstance(result, TranscriptionResult)
    assert result.hypothesis == "decoded text"
    assert result.diagnostics["generated_tokens"] == 5
    assert result.diagnostics["truncated"] is False
    assert result.diagnostics["decoder"] == "whisper_greedy"
    assert result.diagnostics["prompt_style"] == "forced_ids"
    assert backend.timing_method == TIMING_METHOD_E2E


def test_token_cap_marks_truncation():
    backend = _direct(max_new_tokens=5, ids=[10, 11, 12, 13, 14, 15])
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.diagnostics["truncated"] is True
    assert result.diagnostics["generated_tokens"] == 6
    assert result.diagnostics["max_new_tokens"] == 5


def test_language_task_style_passes_language_and_task():
    backend = _direct(settings={"decoding": "greedy", "prompt_style": "language_task"})
    backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    kwargs = backend._model.last_kwargs
    assert kwargs["language"] == "te"
    assert kwargs["task"] == "transcribe"
    assert kwargs["do_sample"] is False
    assert kwargs["num_beams"] == 1


def test_forced_ids_style_does_not_pass_language_kwargs():
    backend = _direct(settings={"decoding": "greedy", "prompt_style": "forced_ids"})
    backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    kwargs = backend._model.last_kwargs
    assert "language" not in kwargs
    assert "task" not in kwargs


def test_wrong_sample_rate_and_empty_audio_are_rejected():
    backend = _direct()
    with pytest.raises(Exception, match="expected 16000 Hz"):
        backend.transcribe(np.zeros(16000, dtype=np.float32), 8000)
    with pytest.raises(Exception, match="non-empty 1-D audio"):
        backend.transcribe(np.zeros(0, dtype=np.float32), 16000)


def test_metadata_records_artifact_and_timing_identity(tmp_path):
    backend = _direct()
    artifact_path = tmp_path / "model.safetensors"
    artifact_path.write_bytes(b"x")
    backend.artifact = VerifiedArtifact(
        path=artifact_path,
        snapshot_dir=tmp_path,
        sha256=SHA,
        size=966995080,
    )
    metadata = backend.metadata()
    assert metadata["artifact_sha256"] == SHA
    assert metadata["artifact_file"] == "model.safetensors"
    assert metadata["timing_method"] == TIMING_METHOD_E2E
    assert metadata["family"] == "whisper"


def test_cleanup_clears_model_and_processor():
    backend = _direct()
    backend.close()
    backend.close()
    assert backend._model is None
    assert backend._processor is None


def test_load_uses_verified_snapshot_and_forced_ids(monkeypatch, tmp_path):
    import teluguspeech.asr.whisper as module

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    verified = VerifiedArtifact(
        path=snapshot / "model.safetensors",
        snapshot_dir=snapshot,
        sha256=SHA,
        size=966995080,
    )
    monkeypatch.setattr(module, "verify_artifact", lambda *a, **k: verified)

    calls = {}

    class LoadedWhisper:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["model"] = (path, kwargs)
            return FakeModel()

    class LoadedProcessor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["processor"] = (path, kwargs)
            return FakeProcessor()

    fake_transformers = SimpleNamespace(
        WhisperForConditionalGeneration=LoadedWhisper,
        WhisperProcessor=LoadedProcessor,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())

    model_cfg, inference, backend_cfg = _config()
    backend = WhisperResearchBackend.load(model_cfg, inference, backend_cfg)

    assert calls["model"][0] == str(snapshot)
    assert calls["processor"][0] == str(snapshot)
    assert calls["model"][1]["local_files_only"] is True
    assert backend._model.generation_config.forced_decoder_ids == [[1, 50299], [2, 50359], [3, 50363]]
    assert backend._model.generation_config.language is None
    assert backend._forced_ids == [[1, 50299], [2, 50359], [3, 50363]]


def test_baseline_import_path_is_preserved():
    from teluguspeech.inference import BaselineASR

    assert BaselineASR.__name__ == "BaselineASR"
    assert Path(BaselineASR.__module__) == Path("teluguspeech.inference")

"""Deterministic CTC decoding tests using mocked model components."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest

from teluguspeech.asr.base import ASRError
from teluguspeech.asr.wav2vec2_ctc import Wav2Vec2CTCBackend, collapse_ctc_ids
from teluguspeech.config import ArtifactConfig, BackendConfig, InferenceConfig, ModelConfig

SHA = "e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6"
TOKENS = {0: "a", 2: "b", 3: "c", 4: "<unk>", 1: "<pad>"}


class FakeRow:
    def __init__(self, ids):
        self.ids = list(ids)

    def tolist(self):
        return list(self.ids)


class FakeLogits:
    def __init__(self, ids):
        self.ids = list(ids)

    def argmax(self, dim=-1):
        return self

    def __getitem__(self, index):
        assert index == 0
        return FakeRow(self.ids)


class FakeArray:
    def to(self, device):
        return self


class FakeTorch:
    def inference_mode(self):
        return contextlib.nullcontext()

    def get_num_threads(self):
        return 4

    @property
    def __version__(self):
        return "fake"


class FakeTokenizer:
    unk_token_id = 4
    word_delimiter_token = "|"

    def __init__(self, size=5):
        self.size = size

    def __len__(self):
        return self.size


class FakeProcessor:
    def __init__(self, ids, size=5, join="|"):
        self.ids = ids
        self.tokenizer = FakeTokenizer(size)
        self.join = join

    def __call__(self, samples, sampling_rate, return_tensors):
        assert sampling_rate == 16000
        assert return_tensors == "pt"
        return {"input_values": FakeArray()}

    def batch_decode(self, sequences, skip_special_tokens=True):
        ids = sequences[0]
        return [self.join.join(TOKENS.get(i, "<unk>") for i in ids)]


class FakeModel:
    def __init__(self, ids):
        self.ids = ids
        self.config = SimpleNamespace(vocab_size=84, pad_token_id=1)

    def __call__(self, **inputs):
        return SimpleNamespace(logits=FakeLogits(self.ids))

    def parameters(self):
        return [SimpleNamespace(numel=lambda: 10)]

    def eval(self):
        return self

    def to(self, device):
        return self


def _backend(ids, *, size=5, join="|", on_unmapped="error", delimiter="|"):
    model_cfg = ModelConfig(
        model_id="example/wav2vec2-ctc",
        revision="0123456789abcdef0123456789abcdef01234567",
    )
    inference = InferenceConfig()
    artifact = ArtifactConfig(filename="model.safetensors", sha256=SHA, size=377771080)
    backend_cfg = BackendConfig(
        family="wav2vec2_ctc",
        artifact=artifact,
        settings={
            "decoding": "greedy",
            "blank_token_id": 1,
            "word_delimiter": delimiter,
            "on_unmapped": on_unmapped,
        },
    )
    backend = Wav2Vec2CTCBackend(model_cfg, inference, backend_cfg)
    backend._processor = FakeProcessor(ids, size=size, join=join)
    backend._model = FakeModel(ids)
    backend._torch = FakeTorch()
    backend.blank_token_id = 1
    backend.word_delimiter = delimiter
    backend.on_unmapped = on_unmapped
    backend.output_classes = 84
    return backend


def test_collapse_keeps_one_of_each_repeat_and_drops_blanks():
    assert collapse_ctc_ids([1, 1, 0, 0, 2, 1, 3, 3, 1], 1) == [0, 2, 3]


def test_collapse_does_not_merge_across_a_blank():
    # a blank 1 between two 0s means two separate 'a' emissions.
    assert collapse_ctc_ids([0, 1, 0], 1) == [0, 0]


def test_transcribe_reports_frames_not_generated_tokens():
    backend = _backend([1, 0, 1, 2, 2, 1, 3, 1])
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.hypothesis == "a b c"
    assert result.diagnostics["frame_count"] == 8
    assert result.diagnostics["collapsed_token_count"] == 3
    assert result.diagnostics["blank_token_id"] == 1
    assert result.diagnostics["decoder"] == "ctc_greedy"
    assert result.diagnostics["empty"] is False
    assert "generated_tokens" not in result.diagnostics
    assert "truncated" not in result.diagnostics
    assert result.diagnostics["real_time_factor"] >= 0.0


def test_empty_output_is_not_a_failure():
    backend = _backend([1, 1, 1, 1])
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.hypothesis == ""
    assert result.diagnostics["empty"] is True
    assert result.diagnostics["frame_count"] == 4


def test_word_delimiter_is_rendered_as_space():
    backend = _backend([0, 2, 3], join="|")
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.hypothesis == "a b c"


def test_unmapped_token_id_raises_by_default():
    backend = _backend([0, 7], size=5)
    with pytest.raises(ASRError, match="outside the tokenizer vocabulary"):
        backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)


def test_unmapped_token_id_can_be_explicitly_mapped_to_unk():
    backend = _backend([0, 7], size=5, on_unmapped="unk")
    result = backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.diagnostics["unmapped_token_ids"] == [7]
    assert result.diagnostics["decoded_token_count"] == 2
    assert result.hypothesis == "a <unk>"


def test_too_short_audio_is_rejected():
    backend = _backend([1])
    with pytest.raises(ASRError, match="too short"):
        backend.transcribe(np.zeros(10, dtype=np.float32), 16000)


def test_wrong_sample_rate_is_rejected():
    backend = _backend([1])
    with pytest.raises(ASRError, match="expected 16000 Hz"):
        backend.transcribe(np.zeros(16000, dtype=np.float32), 8000)


def test_forward_failure_is_wrapped_as_asr_error():
    backend = _backend([1])
    backend._model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=84, pad_token_id=1),
        __call__=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(ASRError, match="CTC inference failed"):
        backend.transcribe(np.zeros(16000, dtype=np.float32), 16000)


def test_cleanup_is_idempotent_and_clears_references():
    backend = _backend([1])
    backend.close()
    backend.close()
    assert backend._model is None
    assert backend._processor is None

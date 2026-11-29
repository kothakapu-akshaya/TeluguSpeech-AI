"""Truncation detection and configuration validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from teluguspeech.config import (
    ConfigError,
    InferenceConfig,
    ModelConfig,
    NormalizationConfig,
    RunConfig,
)
from teluguspeech.inference import detect_truncation

BASELINE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"


def test_detect_truncation_at_cap():
    assert detect_truncation(list(range(440)), max_new_tokens=440) is True


def test_detect_truncation_below_cap():
    assert detect_truncation(list(range(439)), max_new_tokens=440) is False


def test_detect_truncation_strips_prompt_prefix_when_present():
    prompt = [50258, 50299, 50359, 50363]
    ids = prompt + list(range(440))
    assert detect_truncation(ids, max_new_tokens=440, prompt_ids=prompt) is True


def test_detect_truncation_without_prompt_prefix():
    ids = list(range(10))
    assert detect_truncation(ids, max_new_tokens=440, prompt_ids=[1, 2, 3]) is False


def test_detect_truncation_empty_output():
    assert detect_truncation([], max_new_tokens=440) is False


def test_baseline_config_loads_and_fingerprint_is_stable():
    config = RunConfig.from_json_file(BASELINE_CONFIG)
    assert config.model.model_id == "vasista22/whisper-telugu-small"
    assert config.model.revision == "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc"
    assert config.inference.max_new_tokens == 440
    assert config.inference.use_cache is True

    reordered = RunConfig.from_dict(
        {
            "normalization": config.normalization.__dict__,
            "inference": config.inference.__dict__,
            "model": config.model.__dict__,
        }
    )
    assert reordered.fingerprint() == config.fingerprint()
    assert len(config.fingerprint()) == 64


def test_unpinned_revision_is_rejected():
    with pytest.raises(ConfigError, match="moving ref"):
        ModelConfig(model_id="owner/model", revision="main")


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ConfigError, match="unknown keys"):
        RunConfig.from_dict(
            {
                "model": {
                    "model_id": "owner/model",
                    "revision": "abc",
                    "typo": 1,
                },
                "inference": {},
                "normalization": {},
            }
        )


def test_invalid_inference_values_are_rejected():
    with pytest.raises(ConfigError):
        InferenceConfig(num_beams=0)
    with pytest.raises(ConfigError):
        InferenceConfig(max_new_tokens=0)
    with pytest.raises(ConfigError):
        InferenceConfig(on_truncation="ignore")


def test_invalid_dtype_and_device_are_rejected():
    with pytest.raises(ConfigError):
        ModelConfig(model_id="owner/model", revision="abc", dtype="int8")
    with pytest.raises(ConfigError):
        ModelConfig(model_id="owner/model", revision="abc", device="tpu")


def test_normalization_defaults_are_explicit():
    cfg = NormalizationConfig()
    assert cfg.unicode_form == "NFC"
    assert cfg.remove_zero_width is True
    assert cfg.strip_punctuation is True
    assert cfg.cer_keep_spaces is False

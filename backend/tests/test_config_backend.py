"""Configuration compatibility and explicit research-backend selection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from teluguspeech.config import (
    ArtifactConfig,
    BackendConfig,
    ConfigError,
    RunConfig,
)

BASELINE_FINGERPRINT = "4f07f382e6c7e6ec350f938cca976f256179a74945ce077e2dc2e711b2583b3d"
SHA = "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"


def _baseline_dict() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _backend(**overrides) -> dict:
    value = {
        "family": "wav2vec2_ctc",
        "artifact": {
            "filename": "model.safetensors",
            "sha256": SHA,
            "size": 966995080,
            "format": "safetensors",
        },
        "settings": {"decoding": "greedy", "blank_token_id": 1, "word_delimiter": "|"},
    }
    value.update(overrides)
    return value


def test_historical_baseline_fingerprint_is_unchanged():
    config = RunConfig.from_json_file(
        Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    )
    assert config.fingerprint() == BASELINE_FINGERPRINT
    assert config.backend is None


def test_absent_backend_is_omitted_from_canonical_json():
    legacy = _baseline_dict()
    config = RunConfig.from_dict(legacy)
    assert "backend" not in config.to_dict()
    expected_canonical = json.dumps(
        legacy, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert config.canonical_json() == expected_canonical


def test_backend_block_round_trips_and_changes_fingerprint():
    data = _baseline_dict()
    data["backend"] = _backend()
    config = RunConfig.from_dict(data)
    assert config.backend is not None
    assert config.backend.family == "wav2vec2_ctc"
    assert config.fingerprint() != BASELINE_FINGERPRINT
    assert config.to_dict()["backend"]["settings"]["blank_token_id"] == 1


def test_backend_fingerprint_is_deterministic_and_setting_sensitive():
    data = _baseline_dict()
    data["backend"] = _backend()
    first = RunConfig.from_dict(data)
    second = RunConfig.from_dict(copy.deepcopy(data))
    assert first.fingerprint() == second.fingerprint()

    changed = copy.deepcopy(data)
    changed["backend"]["settings"]["blank_token_id"] = 0
    assert RunConfig.from_dict(changed).fingerprint() != first.fingerprint()

    changed_artifact = copy.deepcopy(data)
    changed_artifact["backend"]["artifact"]["sha256"] = "a" * 64
    assert RunConfig.from_dict(changed_artifact).fingerprint() != first.fingerprint()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["backend"].update(family="ctc_unknown"), "backend family"),
        (lambda d: d["backend"]["settings"].update(language="te"), "unknown settings"),
        (lambda d: d["backend"].pop("artifact"), "missing keys in 'backend'"),
        (lambda d: d["backend"].update(extra=1), "unknown keys in 'backend'"),
        (
            lambda d: d["backend"]["artifact"].update(format="onnx"),
            "artifact format",
        ),
        (lambda d: d["backend"]["artifact"].update(sha256="ABC"), "sha256"),
        (
            lambda d: d["backend"]["artifact"].update(filename="../weight.bin"),
            "plain file name",
        ),
        (lambda d: d["backend"]["artifact"].update(size=0), "artifact size"),
        (
            lambda d: d["backend"].update(
                settings={"decoding": "greedy", "prompt_style": "forced_ids"}
            ),
            "unknown settings",
        ),
        (
            lambda d: d["backend"].update(family="whisper", settings={"blank_token_id": 1}),
            "unknown settings",
        ),
        (lambda d: d["backend"].update(settings={"decoding": "beam"}), "decoding"),
        (
            lambda d: d["backend"].update(settings={"word_delimiter": ""}),
            "word_delimiter",
        ),
        (
            lambda d: d["backend"].update(settings={"on_unmapped": "guess"}),
            "on_unmapped",
        ),
    ],
)
def test_invalid_backend_configuration_is_rejected(mutate, message):
    data = _baseline_dict()
    data["backend"] = _backend()
    mutate(data)
    with pytest.raises(ConfigError, match=message):
        RunConfig.from_dict(data)


def test_whisper_backend_defaults_to_forced_ids_and_accepts_language_task():
    artifact = ArtifactConfig(filename="model.safetensors", sha256=SHA, size=10)
    default = BackendConfig(family="whisper", artifact=artifact, settings={})
    assert default.to_dict()["settings"] == {}
    language_task = BackendConfig(
        family="whisper", artifact=artifact, settings={"prompt_style": "language_task"}
    )
    assert language_task.to_dict()["settings"]["prompt_style"] == "language_task"


def test_artifact_size_is_optional_but_serialized_when_present():
    without_size = ArtifactConfig(filename="model.safetensors", sha256=SHA)
    assert "size" not in without_size.to_dict()
    with_size = ArtifactConfig(filename="model.safetensors", sha256=SHA, size=5)
    assert with_size.to_dict()["size"] == 5


def test_backend_requires_mapping_not_string():
    data = _baseline_dict()
    data["backend"] = "whisper"
    with pytest.raises(ConfigError, match="must be a JSON object"):
        RunConfig.from_dict(data)

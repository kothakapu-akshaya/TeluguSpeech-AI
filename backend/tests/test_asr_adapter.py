"""Synthetic tests for opt-in backend adapter integration.

No torch, peft, model weights, or audio are loaded. A fake PEFT module records
the call, and manifests/weights are tiny local files.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from teluguspeech.asr import adapter as adapter_module

MODEL_ID = "vasista22/whisper-telugu-small"
REVISION = "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc"


class _FakeModel:
    def __init__(self):
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self


def _backend():
    model = _FakeModel()
    return SimpleNamespace(
        model_cfg=SimpleNamespace(model_id=MODEL_ID, revision=REVISION),
        _model=model,
    )


class _FakePeft:
    class PeftModel:
        calls = []

        @classmethod
        def from_pretrained(cls, model, adapter_dir):
            cls.calls.append((model, adapter_dir))
            return model


def _write_adapter(tmp_path: Path, *, weight=b"weights", model_id=MODEL_ID, revision=REVISION):
    directory = tmp_path / "adapter"
    directory.mkdir()
    weights = directory / adapter_module.WEIGHTS_NAME
    weights.write_bytes(weight)
    manifest = {
        "schema": "wp4-adapter-manifest-v1",
        "base_model": {"model_id": model_id, "revision": revision},
        "weights_sha256": adapter_module.sha256_file(weights),
    }
    (directory / adapter_module.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_default_path_loads_nothing(tmp_path):
    backend = _backend()
    adapter_module.apply_configured_adapter(backend, environ={})
    assert backend.adapter_info == {"adapter": None, "mode": "default"}
    assert not backend._model.eval_called


def test_env_var_applies_verified_adapter(tmp_path):
    directory = _write_adapter(tmp_path)
    backend = _backend()
    _FakePeft.PeftModel.calls.clear()
    adapter_module.apply_configured_adapter(
        backend,
        environ={adapter_module.ADAPTER_ENV_VAR: str(directory)},
        peft_module=_FakePeft,
    )
    assert backend.adapter_info["mode"] == "opt-in"
    assert backend.adapter_info["weights_sha256"]
    assert backend._model.eval_called
    assert len(_FakePeft.PeftModel.calls) == 1


def test_tampered_weights_rejected_before_loading(tmp_path):
    directory = _write_adapter(tmp_path)
    (directory / adapter_module.WEIGHTS_NAME).write_bytes(b"tampered")
    backend = _backend()
    _FakePeft.PeftModel.calls.clear()
    with pytest.raises(adapter_module.AdapterError, match="SHA-256"):
        adapter_module.apply_configured_adapter(
            backend,
            environ={adapter_module.ADAPTER_ENV_VAR: str(directory)},
            peft_module=_FakePeft,
        )
    assert not _FakePeft.PeftModel.calls


def test_wrong_base_pin_rejected(tmp_path):
    directory = _write_adapter(tmp_path, revision="deadbeef")
    with pytest.raises(adapter_module.AdapterError, match="base model"):
        adapter_module.apply_adapter(_backend(), directory, peft_module=_FakePeft)


def test_missing_adapter_directory_stops_loudly(tmp_path):
    with pytest.raises(adapter_module.AdapterError, match="does not exist"):
        adapter_module.apply_configured_adapter(
            _backend(),
            environ={adapter_module.ADAPTER_ENV_VAR: str(tmp_path / "absent")},
            peft_module=_FakePeft,
        )

"""Focused security tests for acquisition integrity (synthetic fixtures; no downloads)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "acquire_indictrans2.py"
spec_mod = importlib.util.spec_from_file_location("acquire_indictrans2", SCRIPT)
acquire = importlib.util.module_from_spec(spec_mod)
spec_mod.loader.exec_module(acquire)

from teluguspeech import trusted_artifacts  # noqa: E402
from teluguspeech.translation_protocol import MODELS  # noqa: E402

MODEL_ID = "synthetic/model"
REVISION = "a" * 40
WEIGHT = b"SYNTHETIC-WEIGHT"
FILES = {
    "model.safetensors": WEIGHT,
    "config.json": b'{"model_type":"test"}',
    "generation_config.json": b"{}",
    "tokenizer_config.json": b"{}",
    "dict.SRC.json": b"{}",
    "model.SRC": b"spm",
    "configuration_indictrans.py": b"class C: pass\n",
    "modeling_indictrans.py": b"class M: pass\n",
    "tokenization_indictrans.py": b"class T: pass\n",
}


@dataclass(frozen=True)
class Spec:
    key: str = "synthetic"
    model_id: str = MODEL_ID
    revision: str = REVISION
    weight_sha256: str = hashlib.sha256(WEIGHT).hexdigest()

    @property
    def directory_name(self) -> str:
        return self.revision


SPEC = Spec()


def inventory():
    return {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in FILES.items()}


@pytest.fixture()
def trusted(monkeypatch):
    inv = inventory()
    monkeypatch.setitem(trusted_artifacts.TRUSTED, MODEL_ID, {REVISION: inv})
    monkeypatch.setitem(acquire.TRUSTED, MODEL_ID, {REVISION: inv})
    return inv


@pytest.fixture()
def installed(tmp_path, trusted):
    directory = tmp_path / REVISION
    directory.mkdir()
    for name, data in FILES.items():
        (directory / name).write_bytes(data)
    return tmp_path, directory


def metadata(directory: Path):
    return {p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in directory.iterdir() if p.is_file()}


def test_trusted_non_lfs_artifact_verification(installed):
    tmp, directory = installed
    entry = acquire.build_entry(directory, SPEC, metadata(directory))
    assert entry["verified"] and len(entry["files"]) == len(FILES)
    assert all(f["sha256_matches_hf"] for f in entry["files"])


def test_modified_custom_python_and_config_rejected(installed):
    tmp, directory = installed
    meta = metadata(directory)
    (directory / "modeling_indictrans.py").write_bytes(b"class EVIL: pass\n")
    with pytest.raises(Exception, match="size mismatch|checksum mismatch"):
        acquire.verify_existing(tmp, SPEC, meta)
    (directory / "modeling_indictrans.py").write_bytes(FILES["modeling_indictrans.py"])
    (directory / "config.json").write_bytes(b'{"model_type":"other"}')
    with pytest.raises(Exception, match="size mismatch|checksum mismatch"):
        acquire.verify_existing(tmp, SPEC, meta)


def test_incorrect_trusted_checksum_and_size_rejected(installed, monkeypatch):
    tmp, directory = installed
    bad = inventory()
    name = "config.json"
    bad[name] = (bad[name][0], "0" * 64)
    monkeypatch.setitem(trusted_artifacts.TRUSTED[MODEL_ID], REVISION, bad)
    with pytest.raises(Exception, match="checksum mismatch"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))
    bad[name] = (inventory()[name][0] + 1, "0" * 64)
    monkeypatch.setitem(trusted_artifacts.TRUSTED[MODEL_ID], REVISION, bad)
    with pytest.raises(Exception, match="size mismatch"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))


def test_missing_trusted_inventory_entry_and_revision(installed, monkeypatch):
    tmp, directory = installed
    monkeypatch.delitem(trusted_artifacts.TRUSTED, MODEL_ID)
    with pytest.raises(Exception, match="no trusted inventory"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))
    monkeypatch.setitem(trusted_artifacts.TRUSTED, MODEL_ID, {"b" * 40: inventory()})
    with pytest.raises(Exception, match="no trusted inventory"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))


def test_symbolic_link_and_unsafe_destination_rejected(installed, trusted):
    tmp, directory = installed
    link = directory / "config.json.link"
    link.symlink_to(directory / "config.json")
    with pytest.raises(Exception, match="unexpected artifact|symbolic link"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))
    link.unlink()
    models_link = tmp / "models-link"
    models_link.symlink_to(tmp, target_is_directory=True)
    args = type("A", (), {"models_dir": str(models_link)})()
    with pytest.raises(acquire.AcquisitionError, match="symbolic link"):
        acquire.models_dir_from_args(args)


def test_unexpected_weight_format_rejected(installed, trusted):
    tmp, directory = installed
    (directory / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(Exception, match="unsafe weight|unexpected"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))


def test_unexpected_nested_directory_rejected(installed, trusted):
    tmp, directory = installed
    nested = directory / "unexpected"
    nested.mkdir()
    (nested / "payload.bin").write_bytes(b"x")
    with pytest.raises(Exception, match="unexpected nested directory"):
        acquire.verify_existing(tmp, SPEC, metadata(directory))


def test_offline_verification_and_atomic_manifest(installed, monkeypatch, trusted):
    tmp, directory = installed
    monkeypatch.setattr(acquire, "MODELS", {SPEC.key: SPEC})
    monkeypatch.setattr(acquire, "_hf_api", lambda: pytest.fail("network used in verify-only"))
    manifest = acquire.publish_manifest(tmp, [acquire.build_entry(directory, SPEC, metadata(directory))])
    assert manifest.name == "acquisition_manifest.json"
    assert not list(tmp.glob(".manifest-*.tmp"))
    assert acquire.main(["--models-dir", str(tmp), "--verify-only", "--model", SPEC.key]) == 0


def test_modified_acquisition_manifest_rejected_by_worker(installed, monkeypatch, trusted):
    tmp, directory = installed
    entry = acquire.build_entry(directory, SPEC, metadata(directory))
    entry["files"][0]["sha256_computed"] = "0" * 64
    (tmp / "acquisition_manifest.json").write_text(json.dumps({"models": [entry]}))
    import teluguspeech.translation_worker as worker
    monkeypatch.setattr(worker, "CONFIG", replace(worker.CONFIG, models_dir=tmp))
    monkeypatch.setitem(worker.MODELS, SPEC.key, SPEC)
    with pytest.raises(Exception, match="manifest disagrees|no trusted inventory|missing"):
        worker.verify_artifacts(SPEC.key)


def test_credential_redaction_and_real_artifacts(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy-secret-value")
    with pytest.raises(Exception) as exc:
        acquire.main(["--models-dir", "/tmp/opencode/definitely-missing-f8c", "--verify-only"])
    assert "dummy-secret-value" not in str(exc.value)
    # Existing real artifacts verify against historical trusted inventory.
    from teluguspeech.translation_config import TranslationConfig
    real = TranslationConfig.from_env().models_dir
    for _key, real_spec in MODELS.items():
        files = trusted_artifacts.verify_directory(real / real_spec.directory_name, real_spec)
        assert files and all(f["verified"] for f in files)

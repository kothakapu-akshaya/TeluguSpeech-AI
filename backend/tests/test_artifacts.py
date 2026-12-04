"""Artifact verification, including Hugging Face cache symlink layouts."""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

from teluguspeech.asr.artifacts import (
    ArtifactError,
    repository_cache_dir,
    resolve_snapshot_dir,
    validate_safetensors_header,
    verify_artifact,
)
from teluguspeech.config import ArtifactConfig, BackendConfig

REV = "973afd24965f72e36ca33b3055d56a652f456b4d"
MODEL_ID = "openai/whisper-small"


def _safetensors_bytes(salt: bytes = b"") -> bytes:
    header = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "F32"}}).encode()
    return struct.pack("<Q", len(header)) + header + salt


def _artifact(payload: bytes, *, size: int | None = None) -> ArtifactConfig:
    return ArtifactConfig(
        filename="model.safetensors",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload) if size is None else size,
    )


def _make_cache(tmp_path, payload: bytes, *, layout: str = "global"):
    hub = tmp_path / "hub"
    repo = repo = hub / "models--openai--whisper-small"
    snap = repo / "snapshots" / REV
    snap.mkdir(parents=True)
    digest = hashlib.sha256(payload).hexdigest()
    if layout == "global":
        blob = hub / "blobs" / digest[:2] / digest
        blob.parent.mkdir(parents=True)
        blob.write_bytes(payload)
        repo_blob = repo / "blobs" / digest
        repo_blob.parent.mkdir(parents=True)
        repo_blob.symlink_to(blob)
        (snap / "model.safetensors").symlink_to(repo_blob)
    else:
        blob = repo / "blobs" / digest
        blob.parent.mkdir(parents=True)
        blob.write_bytes(payload)
        (snap / "model.safetensors").symlink_to(blob)
    return hub, snap


def test_repository_and_snapshot_resolution(tmp_path):
    hub, snap = _make_cache(tmp_path, _safetensors_bytes())
    assert repository_cache_dir(MODEL_ID, hub) == hub / "models--openai--whisper-small"
    assert resolve_snapshot_dir(MODEL_ID, REV, hub) == snap


def test_revision_mismatch_is_rejected(tmp_path):
    hub, _ = _make_cache(tmp_path, _safetensors_bytes())
    with pytest.raises(ArtifactError, match="no local snapshot"):
        verify_artifact(MODEL_ID, "0" * 40, _artifact(_safetensors_bytes()), hub)


def test_missing_artifact_is_rejected(tmp_path):
    hub, _ = _make_cache(tmp_path, _safetensors_bytes())
    missing = ArtifactConfig(filename="config.json", sha256="a" * 64)
    with pytest.raises(ArtifactError, match="missing artifact"):
        verify_artifact(MODEL_ID, REV, missing, hub)


def test_valid_global_xet_symlink_is_accepted(tmp_path):
    payload = _safetensors_bytes()
    hub, snap = _make_cache(tmp_path, payload)
    verified = verify_artifact(MODEL_ID, REV, _artifact(payload), hub)
    assert verified.size == len(payload)
    assert verified.sha256 == hashlib.sha256(payload).hexdigest()
    assert verified.snapshot_dir == snap
    assert verified.path.read_bytes() == payload


def test_valid_repo_local_symlink_is_accepted(tmp_path):
    payload = _safetensors_bytes()
    hub, _ = _make_cache(tmp_path, payload, layout="repo")
    verified = verify_artifact(MODEL_ID, REV, _artifact(payload), hub)
    assert verified.size == len(payload)


def test_regular_file_inside_snapshot_is_accepted(tmp_path):
    payload = _safetensors_bytes()
    hub, snap = _make_cache(tmp_path, payload)
    (snap / "model.safetensors").unlink()
    (snap / "model.safetensors").write_bytes(payload)
    verified = verify_artifact(MODEL_ID, REV, _artifact(payload), hub)
    assert verified.path == snap / "model.safetensors"


def test_wrong_size_is_rejected(tmp_path):
    payload = _safetensors_bytes()
    hub, _ = _make_cache(tmp_path, payload)
    with pytest.raises(ArtifactError, match="size mismatch"):
        verify_artifact(MODEL_ID, REV, _artifact(payload, size=len(payload) + 1), hub)


def test_wrong_sha_is_rejected(tmp_path):
    payload = _safetensors_bytes()
    hub, _ = _make_cache(tmp_path, payload)
    wrong = ArtifactConfig(filename="model.safetensors", sha256="b" * 64, size=len(payload))
    with pytest.raises(ArtifactError, match="SHA-256 mismatch"):
        verify_artifact(MODEL_ID, REV, wrong, hub)


def test_unsafe_symlink_escape_is_rejected(tmp_path):
    payload = _safetensors_bytes()
    hub, snap = _make_cache(tmp_path, payload)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(payload)
    (snap / "model.safetensors").unlink()
    (snap / "model.safetensors").symlink_to(outside)
    with pytest.raises(ArtifactError, match="outside the trusted cache blobs"):
        verify_artifact(MODEL_ID, REV, _artifact(payload), hub)


def test_invalid_safetensors_header_is_rejected(tmp_path):
    payload = b"not-a-safetensors-file"
    hub, _ = _make_cache(tmp_path, payload)
    with pytest.raises(ArtifactError, match="header"):
        verify_artifact(MODEL_ID, REV, _artifact(payload), hub)


def test_safetensors_header_validator_accepts_minimal_file(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(_safetensors_bytes())
    header = validate_safetensors_header(path)
    assert header["__metadata__"]["format"] == "pt"


def test_artifact_config_rejects_pickle_without_size():
    from teluguspeech.config import ConfigError

    with pytest.raises(ConfigError, match="require an explicit size"):
        ArtifactConfig(filename="pytorch_model.bin", sha256="a" * 64, format="pytorch")


def test_ctc_backend_rejects_pytorch_artifact():
    from teluguspeech.config import ConfigError

    artifact = ArtifactConfig(
        filename="pytorch_model.bin", sha256="a" * 64, size=10, format="pytorch"
    )
    with pytest.raises(ConfigError, match="require a safetensors"):
        BackendConfig(family="wav2vec2_ctc", artifact=artifact, settings={})


def test_pytorch_artifact_is_verified_without_header_parsing(tmp_path):
    payload = b"opaque pickle bytes"
    hub, snap = _make_cache(tmp_path, payload)
    (snap / "model.safetensors").unlink()
    target = snap / "pytorch_model.bin"
    target.write_bytes(payload)
    artifact = ArtifactConfig(
        filename="pytorch_model.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        format="pytorch",
    )
    verified = verify_artifact(MODEL_ID, REV, artifact, hub)
    assert verified.path == target
    assert verified.size == len(payload)


def test_ambiguous_weight_files_are_rejected(tmp_path):
    payload = _safetensors_bytes()
    hub, snap = _make_cache(tmp_path, payload)
    (snap / "pytorch_model.bin").write_bytes(b"competing")
    with pytest.raises(ArtifactError, match="ambiguous weight files"):
        verify_artifact(MODEL_ID, REV, _artifact(payload), hub)

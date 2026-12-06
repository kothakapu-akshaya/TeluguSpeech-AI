"""Trusted cache-alias resolution for the pinned Gonthuka CTC checkpoint.

These tests use synthetic cache fixtures and mocked trust lookups only. No
real model weight is loaded and no network access is possible.
"""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

import teluguspeech.asr.artifacts as artifacts_module
from teluguspeech.asr.artifacts import ArtifactError, verify_artifact
from teluguspeech.asr.trusted_identities import (
    TrustedCacheAlias,
    TrustedIdentity,
    TrustedSupportingFile,
    lookup_trusted_cache_alias,
)
from teluguspeech.config import ArtifactConfig, ConfigError

CANON = "example/canonical-model"
ALIAS = "example/alias-model"
REV = "a" * 40
OTHER_REV = "b" * 40
MODEL_C = "swechatelangana/swecha-gonthuka-asr"
MODEL_C_REV = "72dd62ff8ce62a053acbf9ba236a1c53dd2ba875"
MODEL_C_ALIAS = "viswamaicoe/swecha-gonthuka-asr"


def _safetensors_bytes(salt: bytes = b"") -> bytes:
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, len(salt)]},
        }
    ).encode()
    return struct.pack("<Q", len(header)) + header + salt


def _artifact(payload: bytes) -> ArtifactConfig:
    return ArtifactConfig(
        filename="model.safetensors",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )


def _identity(payload: bytes) -> TrustedIdentity:
    return TrustedIdentity(
        filename="model.safetensors",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        format="safetensors",
        source="test pin",
    )


def _patch_trust(
    monkeypatch,
    payload: bytes,
    *,
    alias: str | None = ALIAS,
    supporting: tuple[TrustedSupportingFile, ...] = (),
    model_id: str = CANON,
    revision: str = REV,
) -> None:
    identity = _identity(payload)
    monkeypatch.setattr(
        artifacts_module,
        "lookup_trusted_identity",
        lambda mid, rev: identity if (mid, rev) == (model_id, revision) else None,
    )
    monkeypatch.setattr(
        artifacts_module,
        "lookup_trusted_cache_alias",
        lambda mid, rev: (
            TrustedCacheAlias(model_id=mid, revision=rev, alias_model_id=alias)
            if alias is not None and (mid, rev) == (model_id, revision)
            else None
        ),
    )
    monkeypatch.setattr(
        artifacts_module,
        "lookup_trusted_supporting_files",
        lambda mid, rev: supporting if (mid, rev) == (model_id, revision) else (),
    )


def _make_snapshot(
    root,
    repository: str,
    revision: str,
    payload: bytes,
    *,
    files: dict[str, bytes] | None = None,
):
    repo = root / ("models--" + repository.replace("/", "--"))
    snap = repo / "snapshots" / revision
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(payload)
    for name, content in (files or {}).items():
        (snap / name).write_bytes(content)
    return repo, snap


def test_canonical_snapshot_resolves_without_alias(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"canonical")
    _patch_trust(monkeypatch, payload)
    _make_snapshot(tmp_path / "hub", CANON, REV, payload)
    verified = verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")
    assert verified.via_alias is False
    assert verified.cache_model_id == CANON
    assert verified.model_id == CANON


def test_approved_alias_resolves_when_canonical_absent(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"alias")
    _patch_trust(monkeypatch, payload)
    _, snap = _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    verified = verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")
    assert verified.via_alias is True
    assert verified.model_id == CANON
    assert verified.cache_model_id == ALIAS
    assert verified.snapshot_dir == snap


def test_real_approved_gonthuka_alias_is_used(tmp_path, monkeypatch):
    """The real reviewed alias entry resolves while identity stays canonical."""
    payload = _safetensors_bytes(b"gonthuka")
    identity = _identity(payload)
    monkeypatch.setattr(artifacts_module, "lookup_trusted_identity", lambda *_a: identity)
    monkeypatch.setattr(artifacts_module, "lookup_trusted_supporting_files", lambda *_a: ())
    _, snap = _make_snapshot(tmp_path / "hub", MODEL_C_ALIAS, MODEL_C_REV, payload)
    verified = verify_artifact(MODEL_C, MODEL_C_REV, _artifact(payload), tmp_path / "hub")
    assert verified.via_alias is True
    assert verified.model_id == MODEL_C
    assert verified.cache_model_id == MODEL_C_ALIAS
    assert verified.snapshot_dir == snap


def test_alias_requires_exact_revision(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"revision")
    _patch_trust(monkeypatch, payload)
    _make_snapshot(tmp_path / "hub", ALIAS, OTHER_REV, payload)
    with pytest.raises(ArtifactError, match="no local snapshot"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_unapproved_alias_is_rejected(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"unapproved")
    _patch_trust(monkeypatch, payload, alias=None)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    with pytest.raises(ArtifactError, match="no approved cache alias"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_real_alias_table_does_not_cover_unrelated_models():
    assert lookup_trusted_cache_alias("example/unrelated", REV) is None
    assert lookup_trusted_cache_alias(MODEL_C, OTHER_REV) is None
    alias = lookup_trusted_cache_alias(MODEL_C, MODEL_C_REV)
    assert alias is not None
    assert alias.alias_model_id == MODEL_C_ALIAS


def test_caller_supplied_hash_cannot_bypass_pin(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"pin")
    _patch_trust(monkeypatch, payload)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    forged = ArtifactConfig(
        filename="model.safetensors",
        sha256="c" * 64,
        size=len(payload),
    )
    with pytest.raises(ArtifactError, match="does not match the independently trusted pin"):
        verify_artifact(CANON, REV, forged, tmp_path / "hub")


def test_incorrect_weight_size_is_rejected_via_alias(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"size")
    _patch_trust(monkeypatch, payload)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    wrong = ArtifactConfig(
        filename="model.safetensors",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload) + 5,
    )
    # The pin still matches by hash, so the size check is what fails.
    monkeypatch.setattr(
        artifacts_module,
        "lookup_trusted_identity",
        lambda *_a: TrustedIdentity(
            filename="model.safetensors",
            size=len(payload) + 5,
            sha256=hashlib.sha256(payload).hexdigest(),
            format="safetensors",
            source="test pin",
        ),
    )
    with pytest.raises(ArtifactError, match="size mismatch"):
        verify_artifact(CANON, REV, wrong, tmp_path / "hub")


def test_incorrect_weight_sha_is_rejected_via_alias(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"sha")
    _patch_trust(monkeypatch, payload)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    wrong = ArtifactConfig(
        filename="model.safetensors",
        sha256="d" * 64,
        size=len(payload),
    )
    monkeypatch.setattr(
        artifacts_module,
        "lookup_trusted_identity",
        lambda *_a: TrustedIdentity(
            filename="model.safetensors",
            size=len(payload),
            sha256="d" * 64,
            format="safetensors",
            source="test pin",
        ),
    )
    with pytest.raises(ArtifactError, match="SHA-256 mismatch"):
        verify_artifact(CANON, REV, wrong, tmp_path / "hub")


def test_supporting_file_identity_is_verified(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"support")
    config_bytes = b'{"model_type": "wav2vec2"}'
    supporting = (
        TrustedSupportingFile(
            filename="config.json",
            size=len(config_bytes),
            sha256=hashlib.sha256(config_bytes).hexdigest(),
        ),
    )
    _patch_trust(monkeypatch, payload, supporting=supporting)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload, files={"config.json": config_bytes})
    verified = verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")
    assert verified.supporting_sha256 == {
        "config.json": hashlib.sha256(config_bytes).hexdigest()
    }


def test_incorrect_supporting_file_identity_is_rejected(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"support-bad")
    good = b"good-config"
    supporting = (
        TrustedSupportingFile(
            filename="config.json",
            size=len(good),
            sha256=hashlib.sha256(good).hexdigest(),
        ),
    )
    _patch_trust(monkeypatch, payload, supporting=supporting)
    _make_snapshot(
        tmp_path / "hub", ALIAS, REV, payload, files={"config.json": b"tampered-config"}
    )
    with pytest.raises(ArtifactError, match="supporting file size mismatch|SHA-256 mismatch"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_missing_supporting_file_is_rejected(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"support-missing")
    supporting = (
        TrustedSupportingFile(filename="vocab.json", size=4, sha256="e" * 64),
    )
    _patch_trust(monkeypatch, payload, supporting=supporting)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    with pytest.raises(ArtifactError, match="missing artifact"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_unsafe_supporting_symlink_is_rejected(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"support-link")
    config_bytes = b"config"
    supporting = (
        TrustedSupportingFile(
            filename="config.json",
            size=len(config_bytes),
            sha256=hashlib.sha256(config_bytes).hexdigest(),
        ),
    )
    _patch_trust(monkeypatch, payload, supporting=supporting)
    _, snap = _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    outside = tmp_path / "outside-config.json"
    outside.write_bytes(config_bytes)
    (snap / "config.json").symlink_to(outside)
    with pytest.raises(ArtifactError, match="outside the trusted cache blobs"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_artifact_filename_traversal_is_rejected():
    with pytest.raises(ConfigError, match="must not traverse"):
        ArtifactConfig(filename="..", sha256="a" * 64)


def test_canonical_failure_does_not_fall_back_to_alias(tmp_path, monkeypatch):
    good = _safetensors_bytes(b"good-alias")
    _patch_trust(monkeypatch, good)
    _make_snapshot(tmp_path / "hub", CANON, REV, _safetensors_bytes(b"tamperedxx"))
    _make_snapshot(tmp_path / "hub", ALIAS, REV, good)
    with pytest.raises(ArtifactError, match="SHA-256 mismatch"):
        verify_artifact(CANON, REV, _artifact(good), tmp_path / "hub")


def test_missing_canonical_and_alias_fails_closed(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"none")
    _patch_trust(monkeypatch, payload)
    with pytest.raises(ArtifactError, match="has no snapshot"):
        verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")


def test_both_present_uses_canonical_deterministically(tmp_path, monkeypatch):
    payload = _safetensors_bytes(b"both")
    _patch_trust(monkeypatch, payload)
    _, canon_snap = _make_snapshot(tmp_path / "hub", CANON, REV, payload)
    _make_snapshot(tmp_path / "hub", ALIAS, REV, payload)
    verified = verify_artifact(CANON, REV, _artifact(payload), tmp_path / "hub")
    assert verified.via_alias is False
    assert verified.snapshot_dir == canon_snap
    assert verified.cache_model_id == CANON

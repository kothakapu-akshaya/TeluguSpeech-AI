"""Verification of explicitly configured model weight artifacts.

Newly configured research backends must name the exact weight file, its size
and its SHA-256. The loader is then pointed at the verified snapshot directory,
so the file that was checked is the file the loader selects.

Hugging Face snapshots normally store files as symlinks into a sibling
``blobs`` directory. Legitimate cache symlinks are accepted; targets that
escape the repository's own ``blobs`` directory are rejected.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

from teluguspeech.asr.trusted_identities import (
    TrustedIdentity,
    lookup_trusted_cache_alias,
    lookup_trusted_identity,
    lookup_trusted_supporting_files,
)
from teluguspeech.config import ArtifactConfig


class ArtifactError(RuntimeError):
    """Raised when a configured artifact is missing, unsafe or mismatched."""


@dataclass(frozen=True)
class VerifiedArtifact:
    """A weight file whose identity was checked before loading."""

    path: Path
    snapshot_dir: Path
    sha256: str
    size: int
    model_id: str | None = None
    cache_model_id: str | None = None
    via_alias: bool = False
    supporting_sha256: dict[str, str] = field(default_factory=dict)


def hub_cache_dir() -> Path:
    """Return the Hugging Face hub cache directory without importing torch."""
    try:  # pragma: no cover - depends on installed huggingface_hub
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except Exception:  # noqa: BLE001 - fall back to the documented default
        home = os.environ.get("HF_HOME")
        if home:
            return Path(home) / "hub"
        return Path.home() / ".cache" / "huggingface" / "hub"


def repository_cache_dir(model_id: str, cache_dir: str | Path | None = None) -> Path:
    root = Path(cache_dir) if cache_dir is not None else hub_cache_dir()
    return root / ("models--" + model_id.replace("/", "--"))


def _snapshot_in(repo_dir: Path, revision: str) -> Path | None:
    snapshot = repo_dir / "snapshots" / revision
    return snapshot if snapshot.is_dir() else None


def _require_contained_snapshot(snapshot: Path, repo_dir: Path, model_id: str) -> None:
    try:
        snapshot.resolve().relative_to(repo_dir.resolve())
    except ValueError as exc:
        raise ArtifactError(
            f"snapshot directory for {model_id} escapes the model cache: {snapshot}"
        ) from exc


def resolve_snapshot_dir(
    model_id: str,
    revision: str,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve the canonical local snapshot for a pinned model.

    This never consults an approved cache alias. Alias resolution is applied
    only by :func:`verify_artifact`, which records the actual cache identity.
    """
    repo_dir = repository_cache_dir(model_id, cache_dir)
    snapshot = _snapshot_in(repo_dir, revision)
    if snapshot is None:
        raise ArtifactError(
            f"no local snapshot for {model_id} @ {revision} under {repo_dir}"
        )
    _require_contained_snapshot(snapshot, repo_dir, model_id)
    return snapshot


def _resolve_verified_snapshot(
    model_id: str,
    revision: str,
    cache_dir: str | Path | None,
) -> tuple[Path, Path, str, bool]:
    """Return ``(repo_dir, snapshot, cache_model_id, via_alias)``.

    Canonical precedence is deterministic: when the canonical snapshot exists
    it is the only candidate, so a later verification failure is never hidden
    by falling back to the alias. The approved alias is consulted only when the
    canonical snapshot is absent. If neither exists, this fails closed.
    """
    canonical_repo = repository_cache_dir(model_id, cache_dir)
    canonical_snapshot = _snapshot_in(canonical_repo, revision)
    if canonical_snapshot is not None:
        _require_contained_snapshot(canonical_snapshot, canonical_repo, model_id)
        return canonical_repo, canonical_snapshot, model_id, False

    alias = lookup_trusted_cache_alias(model_id, revision)
    if alias is None:
        raise ArtifactError(
            f"no local snapshot for {model_id} @ {revision} under {canonical_repo} "
            "and no approved cache alias is recorded"
        )
    alias_repo = repository_cache_dir(alias.alias_model_id, cache_dir)
    alias_snapshot = _snapshot_in(alias_repo, revision)
    if alias_snapshot is None:
        raise ArtifactError(
            f"no local snapshot for {model_id} @ {revision} under {canonical_repo}, "
            f"and the approved cache alias {alias.alias_model_id} has no snapshot "
            f"for revision {revision} under {alias_repo}"
        )
    _require_contained_snapshot(alias_snapshot, alias_repo, alias.alias_model_id)
    return alias_repo, alias_snapshot, alias.alias_model_id, True


def _trusted_blob_roots(repo_dir: Path) -> tuple[Path, ...]:
    """Return the blob roots a cache symlink may resolve into.

    Local caches use ``models--<id>/blobs``. The Xet-backed cache adds a
    further link into the hub-level ``hub/blobs/<prefix>/<hash>`` store.
    Both are part of the normal Hugging Face cache layout.
    """
    return ((repo_dir / "blobs").resolve(), (repo_dir.parent / "blobs").resolve())


_KNOWN_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "flax_model.msgpack",
    "tf_model.h5",
    "rust_model.ot",
    "model.ckpt",
)


def _resolve_artifact_path(snapshot: Path, repo_dir: Path, filename: str, model_id: str) -> Path:
    candidate = snapshot / filename
    if not candidate.exists():
        raise ArtifactError(f"missing artifact {filename!r} for {model_id}: {candidate}")
    if candidate.is_symlink():
        target = candidate.resolve()
        roots = _trusted_blob_roots(repo_dir)
        if not any(_is_within(target, root) for root in roots):
            raise ArtifactError(
                f"artifact {filename!r} points outside the trusted cache blobs: {candidate} -> {target}"
            )
        if not target.is_file():
            raise ArtifactError(f"artifact {filename!r} symlink target is not a file: {target}")
        return target
    if not candidate.is_file():
        raise ArtifactError(f"artifact {filename!r} is not a regular file: {candidate}")
    if not _is_within(candidate.resolve(), snapshot.resolve()):
        raise ArtifactError(f"artifact {filename!r} escapes its snapshot: {candidate}")
    return candidate


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_safetensors_header(path: Path) -> dict:
    """Read and validate the safetensors header without loading tensors.

    The header is untrusted input. Besides valid JSON, every tensor entry must
    declare a dtype, a non-negative shape and two offsets that lie inside the
    file's data section. This is a structural check only; it does not
    authenticate the tensor bytes.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ArtifactError(f"safetensors header truncated: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > size - 8 or header_len > 100 * 1024 * 1024:
            raise ArtifactError(f"invalid safetensors header length {header_len} in {path}")
        header = handle.read(header_len)
    if len(header) != header_len:
        raise ArtifactError(f"safetensors header truncated: {path}")
    try:
        parsed = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ArtifactError(f"invalid safetensors header structure in {path}")
    metadata = parsed.get("__metadata__")
    if metadata is not None and (
        not isinstance(metadata, dict)
        or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in metadata.items()
        )
    ):
        raise ArtifactError(f"invalid safetensors metadata in {path}")

    data_length = size - 8 - header_len
    for name, entry in parsed.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ArtifactError(f"invalid safetensors tensor entry in {path}")
        if not isinstance(entry.get("dtype"), str):
            raise ArtifactError(f"safetensors tensor {name!r} has no dtype in {path}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
        ):
            raise ArtifactError(f"safetensors tensor {name!r} has an invalid shape in {path}")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) and not isinstance(value, bool) for value in offsets)
        ):
            raise ArtifactError(f"safetensors tensor {name!r} has invalid data offsets in {path}")
        begin, end = offsets
        if begin < 0 or end < begin or end > data_length:
            raise ArtifactError(
                f"safetensors tensor {name!r} data offsets {begin}:{end} exceed "
                f"the data section of {data_length} bytes in {path}"
            )
    return parsed


def _require_trusted_identity(
    model_id: str,
    revision: str,
    artifact: ArtifactConfig,
    trusted: TrustedIdentity | None,
) -> None:
    """Require a weight file to match an independently recorded identity.

    Non-weight files are not part of the artifact contract. When the configured
    filename is a known weight file, the pinned identity must exist and match
    exactly. This prevents a caller from supplying a self-consistent but
    attacker-chosen SHA-256 for a pickle or safetensors weight.
    """
    if artifact.filename not in _KNOWN_WEIGHT_FILES:
        return
    if trusted is None:
        raise ArtifactError(
            f"no independently trusted identity for {model_id} @ {revision}; "
            "refusing to load an unpinned weight file. Add a reviewed entry to "
            "teluguspeech.asr.trusted_identities before using this checkpoint."
        )
    if (
        trusted.filename != artifact.filename
        or trusted.size != artifact.size
        or trusted.sha256 != artifact.sha256
        or trusted.format != artifact.format
    ):
        raise ArtifactError(
            f"configured artifact identity for {model_id} @ {revision} does not "
            "match the independently trusted pin "
            f"({trusted.filename}, {trusted.size} bytes, sha256 {trusted.sha256})"
        )


def _verify_supporting_files(
    model_id: str,
    revision: str,
    snapshot: Path,
    repo_dir: Path,
) -> dict[str, str]:
    """Verify every required supporting file against its recorded identity.

    Supporting-file hashes come from reviewed public model artifacts, never
    from the run configuration or the local filesystem. A model without a
    recorded supporting-file inventory is left to weight-only verification.
    """
    verified: dict[str, str] = {}
    for expected in lookup_trusted_supporting_files(model_id, revision):
        path = _resolve_artifact_path(snapshot, repo_dir, expected.filename, model_id)
        size = path.stat().st_size
        if size != expected.size:
            raise ArtifactError(
                f"supporting file size mismatch for {expected.filename}: "
                f"expected {expected.size}, got {size}"
            )
        digest = _sha256_file(path)
        if digest != expected.sha256:
            raise ArtifactError(
                f"supporting file SHA-256 mismatch for {expected.filename}: "
                f"expected {expected.sha256}, got {digest}"
            )
        verified[expected.filename] = digest
    return verified


def verify_artifact(
    model_id: str,
    revision: str,
    artifact: ArtifactConfig,
    cache_dir: str | Path | None = None,
) -> VerifiedArtifact:
    """Verify a configured artifact and return its resolved path.

    A weight file must match the independently recorded identity for the
    pinned revision before its bytes are checked. This makes the trust anchor
    the reviewed pin, not a caller-provided hash.

    When the canonical cache snapshot is absent, an explicitly approved cache
    alias for the exact pinned revision may be used. The canonical model
    identity is retained in the returned record; ``cache_model_id`` records
    the repository that actually supplied the files.
    """
    trusted = lookup_trusted_identity(model_id, revision)
    _require_trusted_identity(model_id, revision, artifact, trusted)
    repo_dir, snapshot, cache_model_id, via_alias = _resolve_verified_snapshot(
        model_id, revision, cache_dir
    )
    competing = (
        [
            name
            for name in _KNOWN_WEIGHT_FILES
            if name != artifact.filename and (snapshot / name).exists()
        ]
        if artifact.filename in _KNOWN_WEIGHT_FILES
        else []
    )
    if competing:
        raise ArtifactError(
            f"ambiguous weight files in {model_id} snapshot: configured "
            f"{artifact.filename!r} but also found {sorted(competing)}; the "
            "loader could select a different file"
        )
    path = _resolve_artifact_path(snapshot, repo_dir, artifact.filename, model_id)

    size = path.stat().st_size
    if artifact.size is not None and size != artifact.size:
        raise ArtifactError(
            f"artifact size mismatch for {artifact.filename}: expected {artifact.size}, got {size}"
        )
    digest = _sha256_file(path)
    if digest != artifact.sha256:
        raise ArtifactError(
            f"artifact SHA-256 mismatch for {artifact.filename}: "
            f"expected {artifact.sha256}, got {digest}"
        )
    if artifact.format == "safetensors":
        validate_safetensors_header(path)
    # A ``pytorch`` artifact is not header-validated: pickle is opaque. Its
    # trust anchor is the exact size and SHA-256 above plus the pinned
    # revision. Only the explicitly configured file is ever accepted.

    supporting = _verify_supporting_files(model_id, revision, snapshot, repo_dir)

    return VerifiedArtifact(
        path=path,
        snapshot_dir=snapshot,
        sha256=digest,
        size=size,
        model_id=model_id,
        cache_model_id=cache_model_id,
        via_alias=via_alias,
        supporting_sha256=supporting,
    )

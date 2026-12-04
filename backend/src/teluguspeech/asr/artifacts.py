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
from dataclasses import dataclass
from pathlib import Path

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


def resolve_snapshot_dir(
    model_id: str,
    revision: str,
    cache_dir: str | Path | None = None,
) -> Path:
    repo_dir = repository_cache_dir(model_id, cache_dir)
    snapshot = repo_dir / "snapshots" / revision
    if not snapshot.is_dir():
        raise ArtifactError(
            f"no local snapshot for {model_id} @ {revision} under {repo_dir}"
        )
    try:
        snapshot.resolve().relative_to(repo_dir.resolve())
    except ValueError as exc:
        raise ArtifactError(f"snapshot directory escapes the model cache: {snapshot}") from exc
    return snapshot


def _trusted_blob_roots(repo_dir: Path) -> tuple[Path, ...]:
    """Return the blob roots a cache symlink may resolve into.

    Local caches use ``models--<id>/blobs``. The Xet-backed cache adds a
    further link into the hub-level ``hub/blobs/<prefix>/<hash>`` store.
    Both are part of the normal Hugging Face cache layout.
    """
    return ((repo_dir / "blobs").resolve(), (repo_dir.parent / "blobs").resolve())


_KNOWN_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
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
    """Read and validate the safetensors header without loading tensors."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ArtifactError(f"safetensors header truncated: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > size - 8 or header_len > 100 * 1024 * 1024:
            raise ArtifactError(f"invalid safetensors header length {header_len} in {path}")
        header = handle.read(header_len)
    try:
        parsed = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(parsed, dict) or "__metadata__" in parsed and not isinstance(
        parsed["__metadata__"], dict
    ):
        raise ArtifactError(f"invalid safetensors header structure in {path}")
    return parsed


def verify_artifact(
    model_id: str,
    revision: str,
    artifact: ArtifactConfig,
    cache_dir: str | Path | None = None,
) -> VerifiedArtifact:
    """Verify a configured artifact and return its resolved path."""
    snapshot = resolve_snapshot_dir(model_id, revision, cache_dir)
    repo_dir = repository_cache_dir(model_id, cache_dir)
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

    return VerifiedArtifact(path=path, snapshot_dir=snapshot, sha256=digest, size=size)

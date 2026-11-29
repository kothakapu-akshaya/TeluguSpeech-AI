#!/usr/bin/env python3
"""Acquire pinned IndicTrans2 artifacts and generate the worker acquisition manifest.

Trust is derived from the reviewed F3B inventory, never from freshly computed local
hashes. This script does not execute model code or perform inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))
from teluguspeech.translation_protocol import MODELS, ProtocolError  # noqa: E402
from teluguspeech.trusted_artifacts import (  # noqa: E402
    TRUSTED,
    trusted_files,
    verify_directory,
)

MANIFEST_NAME = "acquisition_manifest.json"
SCHEMA_VERSION = 1


class AcquisitionError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def models_dir_from_args(args: argparse.Namespace) -> Path:
    raw = args.models_dir or os.environ.get("TELUGUSPEECH_TRANSLATE_MODELS_DIR")
    path = Path(raw).expanduser() if raw else (
        Path.home() / ".cache" / "teluguspeech-ai" / "models" / "indictrans2"
    )
    if path.is_symlink():
        raise AcquisitionError("models directory must not be a symbolic link")
    return path.resolve()


def expected_files(models_dir: Path, spec) -> Path:
    return models_dir / spec.directory_name


def authoritative_metadata(api, repo_id: str, revision: str) -> dict[str, dict]:
    try:
        info = api.repo_info(repo_id, repo_type="model", revision=revision, files_metadata=True)
    except Exception as exc:  # noqa: BLE001
        raise AcquisitionError(
            f"cannot read gated model metadata for {repo_id} at {revision}: "
            f"{type(exc).__name__}. Accept the model terms and authenticate with 'hf auth login'."
        ) from exc
    return {
        sibling.rfilename: {
            "size": getattr(sibling, "size", None),
            "sha256": getattr(getattr(sibling, "lfs", None), "sha256", None),
        }
        for sibling in info.siblings or []
    }


def _trusted_entry(spec) -> dict:
    trusted = trusted_files(spec)
    if set(trusted) != set(TRUSTED[spec.model_id][spec.revision]):
        raise AcquisitionError("trusted inventory is incomplete")
    return {"model_id": spec.model_id, "revision": spec.revision, "trusted_files": sorted(trusted)}


def build_entry(directory: Path, spec, metadata: dict[str, dict]) -> dict:
    files = verify_directory(directory, spec)
    trusted = trusted_files(spec)
    for item in files:
        name = item["filename"]
        lfs_sha = metadata.get(name, {}).get("sha256")
        expected_size = metadata.get(name, {}).get("size")
        if expected_size is not None and expected_size != trusted[name][0]:
            raise AcquisitionError(f"trusted size disagrees with HF metadata for {name}")
        if name == "model.safetensors":
            if lfs_sha is None or lfs_sha != spec.weight_sha256:
                raise AcquisitionError("authoritative LFS checksum disagrees with trusted weight")
            item["authoritative_lfs_sha256"] = lfs_sha
        else:
            item["authoritative_lfs_sha256"] = lfs_sha
    return {"model_id": spec.model_id, "revision": spec.revision,
            "files": files, "verified": True}


def verify_existing(models_dir: Path, spec, metadata: dict[str, dict]) -> dict:
    return build_entry(expected_files(models_dir, spec), spec, metadata)


def _hf_api():
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise AcquisitionError("huggingface_hub is required; use the documented ASR environment") from exc
    return HfApi(), snapshot_download


def acquire(models_dir: Path, spec, metadata: dict[str, dict], snapshot_download) -> dict:
    target = expected_files(models_dir, spec)
    if target.exists():
        raise AcquisitionError(f"destination already exists: {target}; verify it or choose another models dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acquire-", dir=models_dir) as tmp:
        staging = Path(tmp) / spec.directory_name
        snapshot_download(repo_id=spec.model_id, revision=spec.revision,
                          allow_patterns=sorted(trusted_files(spec)), local_dir=str(staging))
        entry = build_entry(staging, spec, metadata)
        staging.rename(target)
    return entry


def publish_manifest(models_dir: Path, entries: list[dict]) -> Path:
    manifest = {"schema_version": SCHEMA_VERSION, "models": entries,
                "trust_source": "reviewed F3B acquisition inventory"}
    content = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    final = models_dir / MANIFEST_NAME
    if final.exists():
        if final.read_text(encoding="utf-8") == content:
            return final
        raise AcquisitionError("existing acquisition manifest differs; owner review required")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=models_dir,
                                     prefix=".manifest-", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(content)
    os.replace(tmp, final)
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", help="external model cache directory (or TELUGUSPEECH_TRANSLATE_MODELS_DIR)")
    parser.add_argument("--model", choices=sorted(MODELS), help="acquire one model only")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify existing artifacts using the trusted inventory, without network")
    args = parser.parse_args(argv)
    models_dir = models_dir_from_args(args)
    keys = [args.model] if args.model else sorted(MODELS)
    api = snapshot_download = None
    if not args.verify_only:
        api, snapshot_download = _hf_api()
    entries = []
    for key in keys:
        spec = MODELS[key]
        _trusted_entry(spec)
        if args.verify_only:
            manifest_path = models_dir / MANIFEST_NAME
            if not manifest_path.is_file():
                raise AcquisitionError("offline verification requires an existing acquisition manifest")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            found = next((m for m in manifest.get("models", [])
                          if m.get("model_id") == spec.model_id and m.get("revision") == spec.revision), None)
            if found is None:
                raise AcquisitionError(f"manifest has no entry for {spec.model_id} @ {spec.revision}")
            metadata = {f["filename"]: {"size": f["size"],
                                        "sha256": f.get("authoritative_lfs_sha256")}
                        for f in found.get("files", [])}
        else:
            metadata = authoritative_metadata(api, spec.model_id, spec.revision)
        if args.verify_only or (models_dir / MANIFEST_NAME).is_file() and any(
            m.get("model_id") == spec.model_id and m.get("revision") == spec.revision
            for m in json.loads((models_dir / MANIFEST_NAME).read_text(encoding="utf-8")).get("models", [])
        ):
            entries.append(verify_existing(models_dir, spec, metadata))
        else:
            entries.append(acquire(models_dir, spec, metadata, snapshot_download))
        print(f"verified {spec.model_id} @ {spec.revision}")
    if not args.verify_only:
        path = publish_manifest(models_dir, entries)
        print(f"manifest published: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AcquisitionError, ProtocolError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

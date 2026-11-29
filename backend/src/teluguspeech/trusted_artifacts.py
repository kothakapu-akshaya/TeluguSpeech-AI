"""Trusted IndicTrans2 artifact inventory from the reviewed F3B acquisition evidence.

Checksums and sizes below were recorded from the official pinned revisions in
Stage F3B and are the single trust source shared by the acquisition utility and
the translation worker. They are not derived from the current local files.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .translation_protocol import MODELS, ProtocolError

EN = "ai4bharat/indictrans2-indic-en-dist-200M"
II = "ai4bharat/indictrans2-indic-indic-dist-320M"

_COMMON = {
    "LICENSE": (1128, "383258420065a19d9fef0daf00d10792d3f8a5ccf783d94a91f5d6755386615b"),
    "configuration_indictrans.py": (14155, "d7e4ce84efacc18981228f5071b00dba6e3bf165f8ea7bcc8ecdada8942e1a52"),
    "dict.SRC.json": (3391208, "3d3b180702520742dec423a5a7f7b4e3dad399d69e40ca7df294a1567884bed5"),
    "model.SRC": (3256903, "ac9257c8e76b8b607705b959cc3d075656ea33032f7a974e467b8941df6e98d4"),
    "tokenization_indictrans.py": (8044, "35396cf65b9fdc21379f8bc12cd658eec32fbe5de87a25fa5f4df190c5ffc4e3"),
}

TRUSTED: dict[str, dict[str, dict[str, tuple[int, str]]]] = {
    EN: {
        MODELS["indic-en"].revision: {
            **_COMMON,
            "config.json": (1370, "7268e8cc0fb12d2791d5380595eb44039d03a2066c995f99a1bcc9da8d1100a6"),
            "dict.TGT.json": (644755, "13c3a162fe655dbe99c790a413675c5d0634cd771fadcefe8d407676a7d1a311"),
            "generation_config.json": (163, "6c8b29ae72e680d5a2d9e849567f6f556d3f4e9bbd42434964a646f49b556972"),
            "model.TGT": (759425, "3cedc5cbcc740369b76201942a0f096fec7287fee039b55bdb956f301235b914"),
            "model.safetensors": (913353672, MODELS["indic-en"].weight_sha256),
            "modeling_indictrans.py": (79785, "3b02ccd83a829d061aa11bb48190962fce6725309ac6a65621595ce45a03d47f"),
            "tokenizer_config.json": (1105, "b0c7ac8aeb57d54d079494ce726563cc37398e698086104bd06b5aa5b69a775d"),
        },
    },
    II: {
        MODELS["indic-indic"].revision: {
            **_COMMON,
            "config.json": (1382, "26b4ea9e28ec600085f3b872506c31e61edac3b0523158806cf61c41332d6323"),
            "dict.TGT.json": (3390440, "f7817850c9e4b99c59fad57d0611c7720f1921f215e6f247cf25d52eff7f1146"),
            "generation_config.json": (168, "8eed3ca41af1a8bcfc433db9444d8967d3fdf500239ad70adda780b701d2f3b2"),
            "model.TGT": (3256903, "ac9257c8e76b8b607705b959cc3d075656ea33032f7a974e467b8941df6e98d4"),
            "model.safetensors": (1283534352, MODELS["indic-indic"].weight_sha256),
            "modeling_indictrans.py": (79782, "5bfe8befd063b9e2ebf6f0d4f993317df3e250d096f394d8ac48957f64354d6a"),
            "special_tokens_map.json": (96, "9046da57c270c8e74d0f38832b4adce269c9d914ef21d2a0925e7772152dd793"),
            "tokenizer_config.json": (1109, "a6bccdb273564be33d9a648af19e89e44b7011716f72c45071b0e93a012f518b"),
        },
    },
}


def trusted_files(spec) -> dict[str, tuple[int, str]]:
    try:
        return TRUSTED[spec.model_id][spec.revision]
    except KeyError as exc:
        raise ProtocolError(f"no trusted inventory for {spec.model_id} @ {spec.revision}") from exc


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_directory(directory: Path, spec) -> list[dict]:
    """Verify a pinned artifact directory against the trusted inventory."""
    if not directory.is_dir() or directory.is_symlink():
        raise ProtocolError("model directory is missing or a symbolic link")
    trusted = trusted_files(spec)
    allowed_metadata_dirs = {
        Path(".cache"),
        Path(".cache/huggingface"),
        Path(".cache/huggingface/download"),
    }
    for root, dirs, files in os.walk(directory, followlinks=False):
        root_path = Path(root)
        relative_root = root_path.relative_to(directory)
        for name in dirs:
            candidate = root_path / name
            if candidate.is_symlink():
                raise ProtocolError(f"symbolic link in model directory: {name}")
            relative = candidate.relative_to(directory)
            if relative not in allowed_metadata_dirs:
                raise ProtocolError(f"unexpected nested directory: {relative}")
        for name in files:
            candidate = root_path / name
            if candidate.is_symlink():
                raise ProtocolError(f"symbolic link in model directory: {name}")
            if relative_root == Path(".cache/huggingface"):
                if name != ".gitignore":
                    raise ProtocolError(f"unexpected metadata file: {candidate.relative_to(directory)}")
            elif (relative_root == Path(".cache/huggingface/download")
                  and not (name.endswith(".lock") or name.endswith(".metadata"))):
                raise ProtocolError(f"unexpected metadata file: {candidate.relative_to(directory)}")
    for name in trusted:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ProtocolError(f"artifact missing or not a regular file: {name}")
    for path in directory.iterdir():
        if path.is_file() and path.name not in trusted:
            raise ProtocolError(f"unexpected artifact: {path.name}")
        if path.is_file() and path.name.endswith(".bin"):
            raise ProtocolError("unsafe weight format present")
    files = []
    for name, (size, digest) in sorted(trusted.items()):
        path = directory / name
        if path.stat().st_size != size:
            raise ProtocolError(f"size mismatch for {name}")
        actual = sha256(path)
        if actual != digest:
            raise ProtocolError(f"checksum mismatch for {name}")
        if name.endswith(".py") and bool(path.stat().st_mode & 0o111):
            raise ProtocolError(f"executable bit set on model code: {name}")
        files.append({"filename": name, "size": size, "sha256_computed": actual,
                      "sha256_matches_hf": actual == digest, "verified": True})
    return files

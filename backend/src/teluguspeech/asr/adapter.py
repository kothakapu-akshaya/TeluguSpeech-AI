"""Opt-in LoRA adapter application for the research Whisper backend.

This module makes the backend able to consume a WP4 adapter *without* changing
production defaults. Nothing is loaded unless ``TELUGUSPEECH_WHISPER_ADAPTER``
is explicitly set. The adapter directory must contain ``adapter_manifest.json``
with the pinned base model and the SHA-256 of ``adapter_model.safetensors``;
both are verified before PEFT is imported or any weights are loaded.

Rollback is unsetting the environment variable and restarting the process.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ADAPTER_ENV_VAR = "TELUGUSPEECH_WHISPER_ADAPTER"
MANIFEST_NAME = "adapter_manifest.json"
WEIGHTS_NAME = "adapter_model.safetensors"


class AdapterError(RuntimeError):
    """Raised when an opt-in adapter cannot be verified or applied."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_adapter(
    adapter_dir: Path | str,
    *,
    model_id: str,
    revision: str,
) -> dict[str, Any]:
    """Verify the adapter manifest, base pin, and weight hash."""
    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise AdapterError(f"adapter directory does not exist: {adapter_path}")
    manifest_path = adapter_path / MANIFEST_NAME
    if not manifest_path.is_file():
        raise AdapterError(f"adapter manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AdapterError(f"adapter manifest is unreadable: {exc}") from exc

    base = manifest.get("base_model") or {}
    if base.get("model_id") != model_id or base.get("revision") != revision:
        raise AdapterError(
            "adapter base model does not match the configured model pin: "
            f"manifest={base!r} configured={model_id!r}@{revision!r}"
        )

    weights_path = adapter_path / WEIGHTS_NAME
    if not weights_path.is_file():
        raise AdapterError(f"adapter weights are missing: {weights_path}")
    expected = manifest.get("weights_sha256")
    if not expected:
        raise AdapterError("adapter manifest does not record weights_sha256")
    actual = sha256_file(weights_path)
    if actual != expected:
        raise AdapterError(
            "adapter weights SHA-256 does not match the manifest: "
            f"expected={expected} actual={actual}"
        )
    return manifest


def apply_adapter(
    backend: Any,
    adapter_dir: Path | str,
    *,
    peft_module: Any | None = None,
) -> Any:
    """Wrap ``backend._model`` with a verified PEFT adapter.

    ``peft_module`` exists so synthetic tests can inject a fake without
    importing torch or peft.
    """
    manifest = validate_adapter(
        adapter_dir,
        model_id=backend.model_cfg.model_id,
        revision=backend.model_cfg.revision,
    )
    if peft_module is None:
        try:
            import peft as peft_module  # type: ignore[no-redef]
        except Exception as exc:  # pragma: no cover - optional dependency
            raise AdapterError(f"peft is required to load an adapter: {exc}") from exc

    try:
        backend._model = peft_module.PeftModel.from_pretrained(
            backend._model, str(adapter_dir)
        )
        backend._model.eval()
    except Exception as exc:
        raise AdapterError(f"could not apply adapter {adapter_dir}: {exc}") from exc

    backend.adapter_info = {
        "adapter": str(adapter_dir),
        "mode": "opt-in",
        "weights_sha256": manifest["weights_sha256"],
        "base_model_id": backend.model_cfg.model_id,
        "base_revision": backend.model_cfg.revision,
    }
    return backend


def apply_configured_adapter(
    backend: Any,
    *,
    environ: Mapping[str, str] | None = None,
    peft_module: Any | None = None,
) -> Any:
    """Apply an adapter only when the opt-in environment variable is set."""
    env = os.environ if environ is None else environ
    raw = str(env.get(ADAPTER_ENV_VAR) or "").strip()
    if not raw:
        backend.adapter_info = {"adapter": None, "mode": "default"}
        return backend
    return apply_adapter(backend, raw, peft_module=peft_module)


__all__ = [
    "ADAPTER_ENV_VAR",
    "AdapterError",
    "apply_adapter",
    "apply_configured_adapter",
    "validate_adapter",
]

#!/usr/bin/env python3
"""Isolated translation worker: JSON-over-stdio, one checkpoint resident.

Executed ONLY with the optional translation interpreter. Stdout carries protocol
lines exclusively; diagnostics go to stderr. No remote access, no downloads,
no ASR imports.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

# --- Offline / credential isolation before importing model libraries ---
for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
             "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[_key] = "1"
os.environ["HF_ENDPOINT"] = "http://127.0.0.1:9"
for _key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    os.environ.pop(_key, None)


def _deny(*_args, **_kwargs):
    raise RuntimeError("translation worker: external network access is disabled")


class _NoNetworkSocket(socket.socket):
    def connect(self, *_args, **_kwargs):
        _deny()

    def connect_ex(self, *_args, **_kwargs):
        _deny()


socket.socket = _NoNetworkSocket
socket.create_connection = _deny

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teluguspeech.translation_config import TranslationConfig  # noqa: E402
from teluguspeech.translation_protocol import (  # noqa: E402
    MODELS,
    ProtocolError,
    TokenLimitExceeded,
    decode,
    encode,
    error_response,
    ok_response,
    validate_request,
    validate_token_limit,
)
from teluguspeech.trusted_artifacts import verify_directory  # noqa: E402

CONFIG = TranslationConfig.from_env()
MAX_INPUT_TOKENS = 256
MAX_NEW_TOKENS = 256

_state: dict = {"key": None, "tokenizer": None, "model": None, "processor": None}


def log(message: str) -> None:
    print(f"[translation-worker] {message}", file=sys.stderr, flush=True)


def send(message: dict) -> None:
    sys.stdout.write(encode(message))
    sys.stdout.flush()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(key: str) -> Path:
    """Verify pinned revision and every artifact against the trusted F3B inventory.

    The acquisition manifest is required for provenance but is never a trust source:
    a modified manifest cannot authorize altered model code or configuration.
    """
    spec = MODELS[key]
    path = CONFIG.models_dir / spec.directory_name
    manifest_path = CONFIG.models_dir / "acquisition_manifest.json"
    if not manifest_path.is_file():
        raise ProtocolError("acquisition manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProtocolError("acquisition manifest is unreadable") from exc
    entry = next((m for m in manifest.get("models", [])
                  if m.get("model_id") == spec.model_id and m.get("revision") == spec.revision), None)
    if entry is None:
        raise ProtocolError("pinned model revision is absent from acquisition manifest")
    # Trusted verification is independent of manifest-supplied checksums.
    files = verify_directory(path, spec)
    manifest_files = {f["filename"]: f for f in entry.get("files", [])}
    for item in files:
        recorded = manifest_files.get(item["filename"])
        if recorded is None or recorded.get("size") != item["size"] \
                or recorded.get("sha256_computed") != item["sha256_computed"]:
            raise ProtocolError(f"manifest disagrees with trusted artifact: {item['filename']}")
    return path


def load_model(key: str) -> None:
    if _state["key"] == key and _state["model"] is not None:
        return
    if _state["model"] is not None:
        unload_model()
    path = verify_artifacts(key)
    import torch
    from IndicTransToolkit import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), trust_remote_code=True, local_files_only=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(path), trust_remote_code=True, local_files_only=True, use_safetensors=True,
    )
    model.eval()
    _state.update({"key": key, "tokenizer": tokenizer, "model": model,
                   "processor": IndicProcessor(inference=True)})
    log(f"loaded {key} from pinned local revision")


def unload_model() -> None:
    import gc

    _state.update({"key": None, "tokenizer": None, "model": None, "processor": None})
    gc.collect()
    log("unloaded checkpoint")


def translate(payload: dict) -> dict:
    target_language = payload["target_language"]
    text = payload["text"]
    if target_language == "te":
        # Explicit identity operation: no model, never presented as generated.
        return {
            "translation": text,
            "source_language": "te",
            "target_language": "te",
            "model_id": "identity",
            "inference_s": 0.0,
            "segment_count": 1,
            "identity": True,
        }
    key = "indic-en" if target_language == "en" else "indic-indic"
    if _state["key"] is not None and _state["key"] != key:
        raise ProtocolError("worker is bound to a different checkpoint; parent must restart it")
    load_model(key)
    tokenizer, model, processor = (
        _state["tokenizer"], _state["model"], _state["processor"],
    )
    prepared = processor.preprocess_batch(
        [text], src_lang=payload["source_tag"], tgt_lang=payload["target_tag"],
    )
    batch = tokenizer(prepared, padding=True, truncation=False, return_tensors="pt")
    input_tokens = int(batch["input_ids"].shape[1])
    validate_token_limit(input_tokens, MAX_INPUT_TOKENS)
    started = time.perf_counter()
    outputs = model.generate(**batch, num_beams=5, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False)
    inference_s = time.perf_counter() - started
    output_tokens = int(outputs.shape[1])
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    final = processor.postprocess_batch(decoded, lang=payload["target_tag"])
    if output_tokens >= MAX_NEW_TOKENS or not final or not final[0].strip():
        raise ProtocolError("possible output truncation or empty model output")
    translation = final[0]
    if "\ufffd" in translation:
        raise ProtocolError("malformed unicode in model output")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in translation):
        raise ProtocolError("unexpected control character in model output")
    return {
        "translation": translation,
        "source_language": "te",
        "target_language": target_language,
        "model_id": MODELS[key].model_id,
        "inference_s": round(inference_s, 3),
        "segment_count": 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "identity": False,
    }


def main() -> None:
    log("worker started")
    for raw in sys.stdin:
        request_id = "unknown"
        try:
            message = decode(raw)
            request_id = message["id"]
            kind, payload = validate_request(message)
        except ProtocolError as exc:
            send(error_response(request_id, "INVALID_REQUEST", str(exc)))
            continue
        try:
            if kind == "shutdown":
                unload_model()
                send(ok_response(request_id, {"shutdown": True}))
                break
            if kind == "init":
                path = verify_artifacts(payload["model"])
                send(ok_response(request_id, {
                    "model": payload["model"], "revision": MODELS[payload["model"]].revision,
                    "verified": True, "loaded": False, "path": str(path),
                }))
                continue
            send(ok_response(request_id, translate(payload)))
        except TokenLimitExceeded as exc:
            log(f"request {request_id} rejected: {exc}")
            send(error_response(request_id, "INVALID_REQUEST", str(exc)))
        except Exception as exc:  # noqa: BLE001 - never leak a traceback to stdout
            log(f"request {request_id} failed: {type(exc).__name__}: {exc}")
            send(error_response(request_id, "INFERENCE_FAILED", f"{type(exc).__name__}: {exc}"))
    unload_model()
    log("worker stopped")


if __name__ == "__main__":
    main()

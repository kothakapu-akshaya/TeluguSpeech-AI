"""Bounded JSON-over-stdio protocol shared by the parent service and worker.

Standard library only: importing this module must never pull in ASR or
translation dependencies into either environment.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

MAX_LINE_BYTES = 64 * 1024


class ProtocolError(ValueError):
    """A protocol message is missing, malformed, or unexpected."""


class TokenLimitExceeded(ProtocolError):
    """Translation input exceeds the pinned model's source-position limit."""


def validate_token_limit(input_tokens: int, max_input_tokens: int) -> None:
    if input_tokens > max_input_tokens:
        raise TokenLimitExceeded(
            "input exceeds model position limit; shorten the text and try again"
        )


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    revision: str
    weight_sha256: str  # authoritative HF LFS SHA-256

    @property
    def directory_name(self) -> str:
        return self.revision


MODELS: dict[str, ModelSpec] = {
    "indic-en": ModelSpec(
        key="indic-en",
        model_id="ai4bharat/indictrans2-indic-en-dist-200M",
        revision="d66a2122ad6d28184f3dc3797b652bd80ae3f65f",
        weight_sha256="a9bff20ae94712db41c8dc99d2e381eb456ddccbcd48cb2c7cf077ccc5bc58d8",
    ),
    "indic-indic": ModelSpec(
        key="indic-indic",
        model_id="ai4bharat/indictrans2-indic-indic-dist-320M",
        revision="ffb7582b6d43791f1fb26b2153fc065f2e9ea575",
        weight_sha256="3d1b4fc8060f43405031d3f5730e760375591cfdb9bc600755b8773229219f86",
    ),
}

# Only Telugu is an accepted source; these are the F4-validated targets.
SUPPORTED_SOURCE = "te"
ENABLED_TARGETS = frozenset({
    "en", "hi", "ta", "kn", "ur", "mr", "bn", "ml", "te",
    "as", "brx", "doi", "gu", "ks-arab", "kok", "mai", "mni-mtei",
    "ne", "or", "pa", "sa", "sat", "sd-arab", "sd-deva",
})
INDIC_TARGETS = frozenset({"hi", "ta", "kn", "ur", "mr", "bn", "ml"})

# Official IndicTrans2 tags from the pinned model tokenizer files.
SOURCE_TAG = "tel_Telu"
# All tags present in the reviewed local tokenizer. ENABLED_TARGETS (below)
# controls what the API actually allows; adding a tag here does not enable it.
TARGET_TAGS = {
    "en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml", "kn": "kan_Knda",
    "ur": "urd_Arab", "mr": "mar_Deva", "bn": "ben_Beng", "ml": "mal_Mlym",
    "te": "tel_Telu",
    "as": "asm_Beng", "brx": "brx_Deva", "doi": "doi_Deva", "gu": "guj_Gujr",
    "ks-arab": "kas_Arab", "ks-deva": "kas_Deva", "kok": "gom_Deva",
    "mai": "mai_Deva", "mni-beng": "mni_Beng", "mni-mtei": "mni_Mtei",
    "ne": "npi_Deva", "or": "ory_Orya", "pa": "pan_Guru", "sa": "san_Deva",
    "sat": "sat_Olck", "sd-arab": "snd_Arab", "sd-deva": "snd_Deva",
}


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def encode(message: dict) -> str:
    line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    if len(line.encode("utf-8")) > MAX_LINE_BYTES:
        raise ProtocolError("protocol line exceeds size limit")
    return line + "\n"


def decode(line: str) -> dict:
    if len(line.encode("utf-8")) > MAX_LINE_BYTES:
        raise ProtocolError("protocol line exceeds size limit")
    try:
        value = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise ProtocolError("invalid JSON protocol line") from exc
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        raise ProtocolError("protocol message must be an object with string id")
    return value


def validate_request(message: dict) -> tuple[str, dict]:
    """Validate a parent->worker request. Returns (kind, payload)."""
    kind = message.get("type")
    if kind == "init":
        model = message.get("model")
        if model not in MODELS:
            raise ProtocolError("unknown model key")
        return kind, {"model": model, "revision": MODELS[model].revision}
    if kind == "translate":
        text = message.get("text")
        src = message.get("source_tag")
        tgt = message.get("target_tag")
        target_language = message.get("target_language")
        if not isinstance(text, str) or not text.strip():
            raise ProtocolError("empty translation text")
        if src != SOURCE_TAG or tgt not in TARGET_TAGS.values():
            raise ProtocolError("unsupported language tag")
        # Protocol-level tag validity only. API whitelisting is the parent's job.
        if target_language not in TARGET_TAGS:
            raise ProtocolError("unsupported target language")
        return kind, {
            "text": text,
            "source_tag": src,
            "target_tag": tgt,
            "target_language": target_language,
        }
    if kind == "shutdown":
        return kind, {}
    raise ProtocolError("unknown request type")


def validate_response(message: dict, expected_id: str) -> dict:
    """Validate a worker->parent response for a specific request id."""
    if message.get("id") != expected_id:
        raise ProtocolError("response id mismatch")
    if not isinstance(message.get("ok"), bool):
        raise ProtocolError("response ok flag must be boolean")
    if message["ok"]:
        result = message.get("result")
        if not isinstance(result, dict):
            raise ProtocolError("malformed success result")
        # Presence of a translation string is enforced by the caller for
        # translate responses; init/shutdown results have different shapes.
        return result
    error = message.get("error")
    if not isinstance(error, dict) or not isinstance(error.get("code"), str):
        raise ProtocolError("malformed error result")
    return error


def ok_response(request_id: str, result: dict) -> dict:
    return {"id": request_id, "ok": True, "result": result}


def error_response(request_id: str, code: str, message: str) -> dict:
    return {"id": request_id, "ok": False, "error": {"code": code, "message": message}}


__all__ = [
    "ProtocolError", "TokenLimitExceeded", "validate_token_limit",
    "MODELS", "SUPPORTED_SOURCE", "ENABLED_TARGETS",
    "INDIC_TARGETS", "SOURCE_TAG", "TARGET_TAGS", "new_request_id",
    "encode", "decode", "validate_request", "validate_response",
    "ok_response", "error_response",
]

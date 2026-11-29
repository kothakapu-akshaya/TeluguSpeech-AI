"""Typed error -> HTTP mapping with stable error codes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WebError(Exception):
    code: str
    message: str
    status: int


class UnsupportedFormat(WebError):
    def __init__(self, message: str = "unsupported or undecodable audio format"):
        super().__init__("UNSUPPORTED_FORMAT", message, 400)


class TooLarge(WebError):
    def __init__(self, message: str = "uploaded file is too large"):
        super().__init__("TOO_LARGE", message, 413)


class DecodeFailed(WebError):
    def __init__(self, message: str = "could not decode audio"):
        super().__init__("DECODE_FAILED", message, 400)


class Busy(WebError):
    def __init__(self, message: str = "server is busy; retry shortly"):
        super().__init__("BUSY", message, 429)


class InferenceTimeout(WebError):
    def __init__(self, message: str = "inference timed out"):
        super().__init__("INFERENCE_TIMEOUT", message, 504)


class InferenceFailed(WebError):
    def __init__(self, message: str = "inference failed"):
        super().__init__("INFERENCE_FAILED", message, 500)


class TooLong(WebError):
    def __init__(self, message: str = "audio exceeds the duration limit"):
        super().__init__("TOO_LONG", message, 400)


class ModelUnavailable(WebError):
    def __init__(self, message: str = "model is not loaded"):
        super().__init__("MODEL_UNAVAILABLE", message, 503)


class TranslationInvalidInput(WebError):
    def __init__(self, message: str = "invalid translation request"):
        super().__init__("INVALID_TRANSLATION_INPUT", message, 400)


class TranslationUnsupportedLanguage(WebError):
    def __init__(self, message: str = "unsupported language pair"):
        super().__init__("UNSUPPORTED_LANGUAGE", message, 400)


class TranslationUnavailable(WebError):
    def __init__(self, message: str = "translation service is unavailable"):
        super().__init__("TRANSLATION_UNAVAILABLE", message, 503)


class TranslationBusy(WebError):
    def __init__(self, message: str = "translation service is busy"):
        super().__init__("TRANSLATION_BUSY", message, 429)


class TranslationTimeout(WebError):
    def __init__(self, message: str = "translation timed out"):
        super().__init__("TRANSLATION_TIMEOUT", message, 504)


class TranslationFailed(WebError):
    def __init__(self, message: str = "translation failed"):
        super().__init__("TRANSLATION_FAILED", message, 500)


class TranslationMalformedResponse(WebError):
    def __init__(self, message: str = "malformed worker response"):
        super().__init__("MALFORMED_RESPONSE", message, 500)


def error_response(code: str, message: str, request_id: str, status: int):
    from starlette.responses import JSONResponse

    return JSONResponse(
        {"error_code": code, "message": message, "request_id": request_id},
        status_code=status,
    )

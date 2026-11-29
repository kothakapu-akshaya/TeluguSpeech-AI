"""Route builders for the TeluguSpeech web app."""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.templating import Jinja2Templates

from teluguspeech.languages import languages_response

from .config import MAX_DURATION_S, MAX_UPLOAD_BYTES

_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATES = Jinja2Templates(directory=str(_ROOT / "templates"))

log = logging.getLogger("teluguspeech.web.routes")

# error class -> (code, status) mapping
_ERROR_MAP = None


def _err_map():
    global _ERROR_MAP
    if _ERROR_MAP is None:
        from teluguspeech.translation import (
            TranslationBusy,
            TranslationInferenceFailed,
            TranslationInvalidInput,
            TranslationMalformedResponse,
            TranslationTimeout,
            TranslationUnavailable,
            TranslationUnsupportedLanguage,
        )

        from .errors import (
            Busy as BusyWebError,
        )
        from .errors import (
            DecodeFailed,
            TooLarge,
            UnsupportedFormat,
        )
        from .errors import (
            InferenceFailed as InferenceFailedWebError,
        )
        from .errors import (
            InferenceTimeout as InferenceTimeoutWebError,
        )
        from .errors import (
            ModelUnavailable as ModelUnavailableWebError,
        )
        from .errors import (
            TooLong as TooLongWebError,
        )
        from .errors import (
            TranslationBusy as TranslationBusyWebError,
        )
        from .errors import (
            TranslationFailed as TranslationFailedWebError,
        )
        from .errors import (
            TranslationInvalidInput as TranslationInvalidInputWebError,
        )
        from .errors import (
            TranslationMalformedResponse as TranslationMalformedResponseWebError,
        )
        from .errors import (
            TranslationTimeout as TranslationTimeoutWebError,
        )
        from .errors import (
            TranslationUnavailable as TranslationUnavailableWebError,
        )
        from .errors import (
            TranslationUnsupportedLanguage as TranslationUnsupportedLanguageWebError,
        )
        from .service import (
            BusyError,
            DecodeFailedError,
            InferenceFailedError,
            ModelUnavailableError,
            TimeoutExpiredError,
            TooLongError,
        )
        _ERROR_MAP = {
            BusyError: ("BUSY", 429),
            ModelUnavailableError: ("MODEL_UNAVAILABLE", 503),
            TimeoutExpiredError: ("INFERENCE_TIMEOUT", 504),
            DecodeFailedError: ("DECODE_FAILED", 400),
            TooLongError: ("TOO_LONG", 400),
            InferenceFailedError: ("INFERENCE_FAILED", 500),
            TooLarge: ("TOO_LARGE", 413),
            UnsupportedFormat: ("UNSUPPORTED_FORMAT", 400),
            DecodeFailed: ("DECODE_FAILED", 400),
            TooLongWebError: ("TOO_LONG", 400),
            BusyWebError: ("BUSY", 429),
            ModelUnavailableWebError: ("MODEL_UNAVAILABLE", 503),
            InferenceTimeoutWebError: ("INFERENCE_TIMEOUT", 504),
            InferenceFailedWebError: ("INFERENCE_FAILED", 500),
            TranslationUnavailable: ("TRANSLATION_UNAVAILABLE", 503),
            TranslationInvalidInput: ("INVALID_TRANSLATION_INPUT", 400),
            TranslationUnsupportedLanguage: ("UNSUPPORTED_LANGUAGE", 400),
            TranslationBusy: ("TRANSLATION_BUSY", 429),
            TranslationTimeout: ("TRANSLATION_TIMEOUT", 504),
            TranslationInferenceFailed: ("TRANSLATION_FAILED", 500),
            TranslationMalformedResponse: ("MALFORMED_RESPONSE", 500),
            TranslationUnavailableWebError: ("TRANSLATION_UNAVAILABLE", 503),
            TranslationInvalidInputWebError: ("INVALID_TRANSLATION_INPUT", 400),
            TranslationUnsupportedLanguageWebError: ("UNSUPPORTED_LANGUAGE", 400),
            TranslationBusyWebError: ("TRANSLATION_BUSY", 429),
            TranslationTimeoutWebError: ("TRANSLATION_TIMEOUT", 504),
            TranslationFailedWebError: ("TRANSLATION_FAILED", 500),
            TranslationMalformedResponseWebError: ("MALFORMED_RESPONSE", 500),
        }
    return _ERROR_MAP


def _rid() -> str:
    return uuid.uuid4().hex[:12]


def _json_error(code: str, message: str, rid: str, status: int):
    from .errors import error_response

    return error_response(code, message, rid, status)


async def _transcribe_until_disconnect(request: Request, service, path: str,
                                       filename: str, request_id: str) -> dict:
    task = asyncio.create_task(service.transcribe_upload(path, filename, request_id))
    try:
        while not task.done():
            if await request.is_disconnected():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise asyncio.CancelledError
            await asyncio.sleep(0.1)
        return await task
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise


def homepage(request: Request):
    mode = getattr(request.app.state, "frontend_mode", "auto")
    dist = getattr(request.app.state, "frontend_dist", None)
    if mode in ("auto", "spa") and dist is not None and (dist / "index.html").is_file():
        from starlette.responses import FileResponse

        return FileResponse(str(dist / "index.html"))
    return _TEMPLATES.TemplateResponse(request, "index.html", {})


def classic(request: Request):
    return _TEMPLATES.TemplateResponse(request, "index.html", {})


async def health(request: Request):
    app = request.app
    service = getattr(app.state, "service", None)
    ffmpeg = getattr(app.state, "ffmpeg", False)
    translation_service = getattr(app.state, "translation_service", None)
    translation = (
        translation_service.status()
        if translation_service is not None
        else {"environment_available": False, "artifacts_available": False,
              "worker_running": False, "loaded_checkpoint": None,
              "available_targets": [], "busy": False}
    )
    return JSONResponse({
        "status": "ok" if service is not None else "degraded",
        "model_loaded": service is not None,
        "load_error": getattr(app.state, "load_error", None),
        "ffmpeg_available": bool(ffmpeg),
        "soundfile_formats": getattr(app.state, "soundfile_formats", []),
        "inflight": service.inflight if service is not None else 0,
        "rejected_busy": service.rejected_busy if service is not None else 0,
        "translation": translation,
    })


async def formats(request: Request):
    app = request.app
    return JSONResponse({
        "soundfile": getattr(app.state, "soundfile_formats", []),
        "ffmpeg_available": bool(getattr(app.state, "ffmpeg", False)),
    })


async def api_languages(request: Request):
    """Additive language-discovery endpoint: metadata only, no model or network access."""
    payload = languages_response()
    translation_service = getattr(request.app.state, "translation_service", None)
    status = translation_service.status() if translation_service is not None else None
    payload["translation_runtime"] = {
        "available": bool(status and status["environment_available"]
                          and status["artifacts_available"] and status["available_targets"]),
        "available_targets": status["available_targets"] if status else [],
        "loaded_checkpoint": status["loaded_checkpoint"] if status else None,
        "worker_running": status["worker_running"] if status else False,
    }
    return JSONResponse(payload)


async def api_translate(request: Request):
    """Explicit translation endpoint; no model access until a valid request arrives."""
    from teluguspeech.translation import TranslationInvalidInput

    rid = _rid()
    service = getattr(request.app.state, "translation_service", None)
    if service is None:
        return _json_error("TRANSLATION_UNAVAILABLE", "translation service is unavailable",
                           rid, 503)
    import json as route_json

    # Translation-specific body limit, independent of the audio upload limit.
    raw = await request.body()
    limit = service.config.max_body_bytes
    if len(raw) > limit:
        return _json_error("TOO_LARGE", f"translation request exceeds {limit} bytes", rid, 413)
    try:
        body = route_json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _json_error("INVALID_TRANSLATION_INPUT", "request body must be valid JSON",
                           rid, 400)
    expected = {"text", "source_language", "target_language"}
    if not isinstance(body, dict) or set(body) != expected:
        return _json_error("INVALID_TRANSLATION_INPUT",
                           "request must contain exactly text, source_language and target_language",
                           rid, 400)
    text = body["text"]
    source = body["source_language"]
    target = body["target_language"]
    if not all(isinstance(value, str) for value in (text, source, target)):
        return _json_error("INVALID_TRANSLATION_INPUT",
                           "text, source_language and target_language must be strings",
                           rid, 400)
    try:
        result = await service.translate(text, source, target, rid)
        return JSONResponse(result)
    except TranslationInvalidInput as exc:
        return _json_error("INVALID_TRANSLATION_INPUT", str(exc), rid, 400)
    except Exception as exc:  # noqa: BLE001 - mapped through the shared taxonomy
        mapped = _err_map().get(type(exc))
        if mapped is not None:
            return _json_error(mapped[0], str(exc), rid, mapped[1])
        log.exception("unhandled error in translate")
        return _json_error("TRANSLATION_FAILED", "translation failed", rid, 500)


async def _handle_transcribe(request: Request):
    rid = _rid()
    app = request.app
    service = getattr(app.state, "service", None)
    if service is None:
        return _json_error("MODEL_UNAVAILABLE",
                           getattr(app.state, "load_error", "model is not loaded"),
                           rid, 503)

    from .uploads import materialise_upload

    tmp_path = None
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        return _json_error("DECODE_FAILED", f"could not parse upload: {exc}", rid, 400)

    upload = form.get("audio")
    if upload is None or not getattr(upload, "filename", None):
        return _json_error("DECODE_FAILED", "no audio file provided", rid, 400)

    try:
        tmp_path, filename = await materialise_upload(
            upload, MAX_UPLOAD_BYTES, MAX_DURATION_S
        )
    except Exception as exc:  # noqa: BLE001
        m = _err_map().get(type(exc))
        if m is not None:
            return _json_error(m[0], str(exc), rid, m[1])
        return _json_error("DECODE_FAILED", str(exc), rid, 400)

    try:
        result = await _transcribe_until_disconnect(request, service, tmp_path, filename, rid)
        result = dict(result)
        result["request_id"] = rid
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        m = _err_map().get(type(exc))
        if m is not None:
            return _json_error(m[0], str(exc), rid, m[1])
        log.exception("unhandled error in transcribe")
        return _json_error("INFERENCE_FAILED", "inference failed", rid, 500)
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


async def transcribe(request: Request):
    return await _handle_transcribe(request)


async def api_transcribe(request: Request):
    return await _handle_transcribe(request)


def build_routes():
    return [
        Route("/", homepage, methods=["GET"]),
        Route("/classic", classic, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/formats", formats, methods=["GET"]),
        Route("/api/formats", formats, methods=["GET"]),
        Route("/api/languages", api_languages, methods=["GET"]),
        Route("/api/translate", api_translate, methods=["POST"]),
        Route("/transcribe", transcribe, methods=["POST"]),
        Route("/api/transcribe", api_transcribe, methods=["POST"]),
    ]

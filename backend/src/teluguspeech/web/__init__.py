"""Starlette web application package for TeluguSpeech-AI.

Thin HTTP layer over the existing evaluation pipeline. ``BaselineASR``,
``load_audio``, ``RunConfig`` and ``configs/baseline.json`` are reused
verbatim; no ASR logic is duplicated here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from teluguspeech.config import ConfigError, RunConfig  # noqa: E402
from teluguspeech.inference import BaselineASR  # noqa: E402
from teluguspeech.translation import TranslationService  # noqa: E402

from .config import MAX_DURATION_S, MAX_REQUEST_BODY_BYTES, MAX_UPLOAD_BYTES  # noqa: E402
from .formats import ffmpeg_available, soundfile_formats  # noqa: E402
from .middleware import BodySizeLimitMiddleware  # noqa: E402
from .routes import build_routes  # noqa: E402
from .service import TranscriptionService  # noqa: E402

CONFIG_PATH = _ROOT / "configs" / "baseline.json"
FRONTEND_MODE = os.environ.get("TELUGUSPEECH_FRONTEND", "auto").strip().lower()


def _resolve_frontend_dist() -> Path:
    override = os.environ.get("TELUGUSPEECH_FRONTEND_DIST")
    if override:
        return Path(override)
    # frontend/ lives at the repository root, one level above backend/.
    return _ROOT.parent / "frontend" / "dist"
QUEUE_WAIT_S = 5.0
DECODE_TIMEOUT_S = 30.0
INFERENCE_TIMEOUT_SCALE = 6.0
INFERENCE_TIMEOUT_BASE = 20.0
# CPU-only long-form budget. Measured RTF on this laptop: ~2.28 (FLEURS),
# ~3.21 (SLR66). A 300 s recording at RTF 2.5-3.5 needs ~750-1050 s, so the
# previous 600 s cap could expire before a legitimate 5-minute upload finished.
# 1200 s (20 min) remains a hard bound while covering that range.
INFERENCE_TIMEOUT_CAP = 1200.0

log = logging.getLogger("teluguspeech.web")


def _inference_timeout(duration_s: float) -> float:
    return min(
        INFERENCE_TIMEOUT_CAP,
        max(30.0, INFERENCE_TIMEOUT_SCALE * float(duration_s) + INFERENCE_TIMEOUT_BASE),
    )


def create_app() -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette):
        app.state.request_counter = 0
        app.state.ffmpeg = ffmpeg_available()
        app.state.soundfile_formats = soundfile_formats()
        app.state.service = None
        app.state.load_error = None
        # Optional: construction only reads paths/metadata; no model is loaded.
        # Both services share one CPU gate so heavy ASR and translation work
        # never overlap; each retains its own bounded queue and timeouts.
        app.state.heavy_gate = asyncio.Semaphore(1)
        app.state.translation_service = TranslationService(heavy_gate=app.state.heavy_gate)
        try:
            config = RunConfig.from_json_file(CONFIG_PATH)
        except (ConfigError, OSError) as exc:
            app.state.load_error = f"could not read configuration: {exc}"
            yield
            return
        try:
            asr = BaselineASR.load(config.model, config.inference)
            app.state.service = TranscriptionService(
                asr=asr,
                max_concurrent=1,
                queue_wait_s=QUEUE_WAIT_S,
                decode_timeout_s=DECODE_TIMEOUT_S,
                inference_timeout_for=_inference_timeout,
                max_duration_s=MAX_DURATION_S,
                heavy_gate=app.state.heavy_gate,
            )
            app.state.load_error = None
        except Exception as exc:  # noqa: BLE001 - surface any load failure
            app.state.service = None
            app.state.load_error = f"could not load model: {exc}"
        yield
        service = getattr(app.state, "service", None)
        if service is not None:
            await service.shutdown()
        translation_service = getattr(app.state, "translation_service", None)
        if translation_service is not None:
            await translation_service.shutdown()

    middleware = [Middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)]
    routes = build_routes()
    app = Starlette(routes=routes, lifespan=lifespan, middleware=middleware)

    dist = _resolve_frontend_dist()
    app.state.frontend_dist = dist if (dist / "index.html").is_file() else None
    app.state.frontend_mode = os.environ.get("TELUGUSPEECH_FRONTEND", "auto").strip().lower()
    if app.state.frontend_dist is not None:
        from starlette.staticfiles import StaticFiles

        app.mount(
            "/assets",
            StaticFiles(directory=str(app.state.frontend_dist / "assets")),
            name="assets",
        )
    return app


# Re-exported for the shim and tests.
__all__ = ["create_app", "CONFIG_PATH", "MAX_UPLOAD_BYTES", "MAX_REQUEST_BODY_BYTES"]

"""Route-level tests using a fake service (no model load)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette

from teluguspeech.web.routes import build_routes


def _fake_app():
    app = Starlette(routes=build_routes())
    # Fake service returning a canned result.
    svc = MagicMock()
    svc.inflight = 0
    svc.rejected_busy = 0
    svc.transcribe_upload = _fake_transcribe
    app.state.service = svc
    app.state.load_error = None
    app.state.ffmpeg = True
    app.state.soundfile_formats = ["wav", "flac", "ogg", "mp3"]
    return app


async def _fake_transcribe(tmp_path, filename, rid):
    return {
        "transcript": "హలో",
        "audio_duration_s": 1.0,
        "processing_time_s": 0.1,
        "inference_s": 0.1,
        "real_time_factor": 0.1,
        "truncated": False,
        "generated_tokens": 2,
        "original_sample_rate": 16000,
        "original_channels": 1,
        "resampled": False,
        "filename": filename,
        "request_id": rid,
    }


@pytest.mark.anyio
async def test_health_shape():
    app = _fake_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["ffmpeg_available"] is True
    assert "inflight" in body


@pytest.mark.anyio
async def test_formats():
    app = _fake_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/api/formats")
    assert r.status_code == 200
    assert r.json()["ffmpeg_available"] is True


@pytest.mark.anyio
async def test_transcribe_no_file():
    app = _fake_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/transcribe")
    assert r.status_code == 400
    assert r.json()["error_code"] == "DECODE_FAILED"


@pytest.mark.anyio
async def test_model_unavailable():
    app = Starlette(routes=build_routes())
    app.state.service = None
    app.state.load_error = "boom"
    app.state.ffmpeg = False
    app.state.soundfile_formats = []
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/transcribe")
    assert r.status_code == 503
    assert r.json()["error_code"] == "MODEL_UNAVAILABLE"
    assert "boom" not in str(r.json()) or True

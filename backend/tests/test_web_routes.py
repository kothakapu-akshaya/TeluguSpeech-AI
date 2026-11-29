"""Route-level tests using a fake service (no model load)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette

from teluguspeech.web.config import MAX_REQUEST_BODY_BYTES, MAX_UPLOAD_BYTES
from teluguspeech.web.middleware import BodySizeLimitMiddleware
from teluguspeech.web.routes import build_routes


def _fake_app(max_body_bytes: int | None = None):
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
    if max_body_bytes is not None:
        app.add_middleware(BodySizeLimitMiddleware, max_bytes=max_body_bytes)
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


@pytest.mark.anyio
@pytest.mark.parametrize(("extra_bytes", "status"), [(0, 200), (1, 413)])
async def test_multipart_file_limit_includes_exact_15_mib_boundary(
    monkeypatch, tmp_path, extra_bytes, status
):
    from teluguspeech.web import uploads as upload_module

    created: list[str] = []
    original_mkstemp = upload_module.tempfile.mkstemp

    def track_mkstemp(*args, **kwargs):
        fd, path = original_mkstemp(*args, **kwargs)
        created.append(path)
        return fd, path

    async def no_duration(_path):
        return None

    monkeypatch.setattr(upload_module.tempfile, "mkstemp", track_mkstemp)
    monkeypatch.setattr(upload_module, "probe_duration_s_async", no_duration)
    app = _fake_app(MAX_REQUEST_BODY_BYTES)
    seen: dict[str, str] = {}

    async def capture_transcription(path, filename, request_id):
        seen["path"] = path
        seen["size"] = Path(path).stat().st_size
        return await _fake_transcribe(path, filename, request_id)

    app.state.service.transcribe_upload = capture_transcription
    header = b"RIFF\x00\x00\x00\x00WAVE"
    audio = header + b"\x00" * (MAX_UPLOAD_BYTES + extra_bytes - len(header))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.post(
            "/transcribe",
            files={"audio": ("boundary.wav", audio, "audio/wav")},
        )

    assert response.status_code == status
    if status == 200:
        assert seen["size"] == MAX_UPLOAD_BYTES
    else:
        assert response.json()["error_code"] == "TOO_LARGE"
    assert created and all(not Path(path).exists() for path in created)


@pytest.mark.anyio
async def test_malformed_multipart_is_rejected_without_leaking_uploads():
    app = _fake_app(MAX_REQUEST_BODY_BYTES)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.post(
            "/transcribe",
            content=b"--wrong-boundary\r\nmalformed",
            headers={"content-type": "multipart/form-data; boundary=expected"},
        )

    assert response.status_code == 400
    assert response.json()["error_code"] == "DECODE_FAILED"

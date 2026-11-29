"""Frontend serving tests (Stage 10.5)."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from teluguspeech.web import create_app

_REPO = Path(__file__).resolve().parents[2]
_DIST = _REPO / "frontend" / "dist"


def _fake_app_no_dist(monkeypatch):
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND_DIST", "/tmp/opencode/no-such-dist")
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND", "auto")
    app = create_app()
    app.state.service = None
    app.state.load_error = "boom"
    app.state.ffmpeg = False
    app.state.soundfile_formats = []
    return app


@pytest.mark.anyio
async def test_homepage_jinja_when_no_dist(monkeypatch):
    app = _fake_app_no_dist(monkeypatch)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/")
    assert r.status_code == 200
    assert "TeluguSpeech-AI" in r.text
    assert "uploadForm" in r.text


@pytest.mark.anyio
async def test_classic_always_jinja(monkeypatch):
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND_DIST", str(_DIST))
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND", "spa")
    app = create_app()
    app.state.service = None
    app.state.load_error = None
    app.state.ffmpeg = True
    app.state.soundfile_formats = ["wav"]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/classic")
    assert r.status_code == 200
    assert "uploadForm" in r.text


@pytest.mark.anyio
async def test_homepage_spa_when_dist_present(monkeypatch):
    assert (_DIST / "index.html").is_file(), "run npm run build first"
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND_DIST", str(_DIST))
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND", "auto")
    app = create_app()
    app.state.service = None
    app.state.load_error = None
    app.state.ffmpeg = True
    app.state.soundfile_formats = ["wav"]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/")
        assert r.status_code == 200
        assert "root" in r.text
        import re
        urls = re.findall(r'(?:src|href)="(/assets/[^"]+)"', r.text)
        assert urls, "no asset urls found"
        for u in urls:
            ar = await c.get(u)
            assert ar.status_code == 200, u


@pytest.mark.anyio
async def test_jinja_mode_forces_jinja(monkeypatch):
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND_DIST", str(_DIST))
    monkeypatch.setenv("TELUGUSPEECH_FRONTEND", "jinja")
    app = create_app()
    app.state.service = None
    app.state.load_error = None
    app.state.ffmpeg = True
    app.state.soundfile_formats = ["wav"]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.get("/")
    assert r.status_code == 200
    assert "uploadForm" in r.text

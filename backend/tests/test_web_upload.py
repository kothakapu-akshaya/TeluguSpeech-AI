"""Upload size bounding and middleware tests."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from teluguspeech.web.middleware import BodySizeLimitMiddleware


def _app():
    async def echo(request):
        body = await request.body()
        return JSONResponse({"len": len(body)})

    app = Starlette(routes=[Route("/echo", echo, methods=["POST"])])
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=100)
    return app


@pytest.mark.anyio
async def test_small_body_passes():
    app = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/echo", content=b"x" * 50)
    assert r.status_code == 200
    assert r.json()["len"] == 50


@pytest.mark.anyio
async def test_oversized_body_rejected():
    app = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/echo", content=b"x" * 200)
    assert r.status_code == 413
    assert r.json()["error_code"] == "TOO_LARGE"


@pytest.mark.anyio
async def test_content_length_lie_rejected():
    app = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/echo", content=b"x" * 200, headers={"content-length": "10"})
    assert r.status_code == 413



@pytest.mark.anyio
async def test_exact_boundary_passes():
    app = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/echo", content=b"x" * 100)
    assert r.status_code == 200
    assert r.json()["len"] == 100


@pytest.mark.anyio
async def test_one_over_boundary_rejected():
    app = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/echo", content=b"x" * 101)
    assert r.status_code == 413
    assert r.json()["error_code"] == "TOO_LARGE"

"""Pure-ASGI middleware bounding request body size."""

from __future__ import annotations

import json


class BodySizeLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fast path: honour an honest Content-Length.
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        cl = headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > self.max_bytes:
                    await self._reject(send, "request body too large")
                    return
            except ValueError:
                pass

        received = 0
        limited = False

        async def limited_receive():
            nonlocal received, limited
            if limited:
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body", b"")
                received += len(body)
                if received > self.max_bytes:
                    limited = True
                    return {"type": "http.disconnect"}
            return msg

        async def limited_send(message):
            if not limited:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except Exception:  # noqa: BLE001
            if not limited:
                raise
        if limited:
            await self._reject(send, "request body too large")

    @staticmethod
    async def _reject(send, message: str):
        body = json.dumps({"error_code": "TOO_LARGE", "message": message}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

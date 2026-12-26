"""HTTP hardening: security headers, a request-size cap and errors that don't leak internals."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 * 1024  # the largest valid request (a 4,000-character message) is far smaller

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}
API_ONLY_HEADERS = {"Cache-Control": "no-store"}  # answers carry account details


class HardeningMiddleware:
    """Plain ASGI middleware, so streamed chat responses pass through untouched."""

    def __init__(self, app: ASGIApp, max_body: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None and (not length.isdigit() or int(length) > self.max_body):
            response = JSONResponse({"detail": "Request too large."}, status_code=413)
            await response(scope, receive, _with_headers(send))
            return

        received = 0
        refused = False
        send_with_headers = _with_headers(send)

        async def limited_receive() -> Message:
            nonlocal received, refused
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body and not refused:
                    # Answer 413 now and tell the app the client went away.
                    refused = True
                    response = JSONResponse({"detail": "Request too large."}, status_code=413)
                    await response(scope, receive, send_with_headers)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            if not refused:
                await send_with_headers(message)

        await self.app(scope, limited_receive, guarded_send)


def _with_headers(send: Send) -> Send:
    async def wrapped(message: Message) -> None:
        if message["type"] == "http.response.start":
            existing = {k.lower() for k, _ in message.get("headers", [])}
            extra = {**SECURITY_HEADERS, **API_ONLY_HEADERS}
            message["headers"] = list(message.get("headers", [])) + [
                (k.lower().encode(), v.encode()) for k, v in extra.items()
                if k.lower().encode() not in existing
            ]
        await send(message)

    return wrapped


def install(app: FastAPI) -> None:
    app.add_middleware(HardeningMiddleware)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "Something went wrong on our side. Please try again."},
                            status_code=500)

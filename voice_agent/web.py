"""Canonical FastAPI transport for Plug-Play Studio."""

import asyncio
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .core import Chat, Options, Studio
from .errors import StudioError

ASSETS = Path(__file__).parent / "assets"
CONTENT_POLICY = (
    b"default-src 'self'; script-src 'self'; style-src 'self'; "
    b"media-src 'self' blob: data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


def failure(code, message, status):
    return JSONResponse({"error": {"code": code, "message": message}}, status)


class Boundary:
    def __init__(self, app, maximum, requests_per_minute, uploads):
        self.app, self.maximum, self.limit = app, maximum, requests_per_minute
        self.lock = threading.Lock()
        self.uploads = threading.BoundedSemaphore(uploads)
        self.minute = deque()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        identifier = secrets.token_hex(8)
        origin = headers.get(b"origin")
        expected = scope["scheme"].encode() + b"://" + headers.get(b"host", b"")
        method = scope["method"]
        started = False

        async def with_headers(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                message["headers"] += [
                    (b"x-request-id", identifier.encode()),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"content-security-policy", CONTENT_POLICY),
                ]
            await send(message)

        async def dispatch(source):
            try:
                await self.app(scope, source, with_headers)
            except Exception:  # noqa: BLE001 - transport boundary redacts unexpected failures.
                if started:
                    raise RuntimeError("Streaming response interrupted.") from None
                await failure("internal", "Processing failed. Check local configuration.", 500)(
                    scope, source, with_headers
                )

        if origin and origin != expected:
            return await failure("origin", "Cross-origin requests are disabled.", 403)(
                scope, receive, with_headers
            )
        if scope["path"].startswith("/v1/"):
            now = time.monotonic()
            with self.lock:
                while self.minute and now - self.minute[0] >= 60:
                    self.minute.popleft()
                limited = len(self.minute) >= self.limit
                if not limited:
                    self.minute.append(now)
            if limited:
                return await failure("rate_limit", "Request rate exceeded.", 429)(
                    scope, receive, with_headers
                )

        if method not in ("POST", "PUT", "PATCH"):
            return await dispatch(receive)

        if not self.uploads.acquire(blocking=False):
            return await failure("busy", "Too many concurrent requests.", 429)(
                scope, receive, with_headers
            )
        try:
            body = bytearray()
            deadline = time.monotonic() + 15
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    part = await asyncio.wait_for(receive(), timeout=remaining)
                except TimeoutError:
                    return await failure("upload_timeout", "Request upload timed out.", 408)(
                        scope, receive, with_headers
                    )
                if part["type"] == "http.disconnect":
                    return
                body.extend(part.get("body", b""))
                if len(body) > self.maximum:
                    return await failure("upload_limit", "Request body is too large.", 413)(
                        scope, receive, with_headers
                    )
                if not part.get("more_body"):
                    break

            async def buffered():
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await dispatch(buffered)
        finally:
            self.uploads.release()


def create_app(settings=None, studio=None):
    settings = settings or Settings.from_env()
    service = studio or Studio(settings)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        service.close()

    app = FastAPI(
        title="Plug-Play Studio",
        version="2.1.0",
        debug=False,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(
        Boundary,
        maximum=settings.max_upload_bytes + 64_000,
        requests_per_minute=settings.rate_per_minute,
        uploads=settings.max_workers + 2,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(StudioError)
    async def known(_request: Request, exc: StudioError):
        return failure(exc.code, str(exc), exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, _exc: RequestValidationError):
        return failure("validation", "Request fields are invalid.", 422)

    def token(auth: str | None):
        if not auth or not auth.startswith("Bearer ") or len(auth) != 50:
            raise StudioError(401, "authorization", "A session bearer token is required.")
        return auth[7:]

    def parse_options(value: str):
        try:
            return Options.model_validate_json(value)
        except ValidationError as exc:
            raise StudioError(422, "validation", "Provider options are invalid.") from exc

    def upload_data(file: UploadFile):
        try:
            return file.file.read(settings.max_upload_bytes + 1)
        finally:
            file.file.close()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ASSETS / "index.html", media_type="text/html")

    @app.get("/studio.js", include_in_schema=False)
    def js():
        return FileResponse(ASSETS / "studio.js", media_type="text/javascript")

    @app.get("/studio.css", include_in_schema=False)
    def css():
        return FileResponse(ASSETS / "studio.css", media_type="text/css")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        return {"status": "ready", "mode": "local"}

    @app.get("/v1/providers")
    def providers():
        return {**service.providers.capabilities(), "max_audio_seconds": settings.max_audio_seconds}

    @app.get("/v1/models")
    def models():
        return service.providers.models

    @app.post("/v1/sessions", status_code=201)
    def create_session():
        return {"token": service.sessions.create()}

    @app.delete("/v1/sessions")
    def remove_session(authorization: str | None = Header(None)):
        with service.sessions.use(token(authorization), delete=True):
            return {"deleted": True}

    @app.get("/v1/session/progress")
    def progress(authorization: str | None = Header(None)):
        return service.sessions.progress(token(authorization))

    @app.post("/v1/session/cancel")
    def cancel(authorization: str | None = Header(None)):
        return service.sessions.progress(token(authorization), cancel=True)

    @app.get("/v1/session")
    def history(authorization: str | None = Header(None)):
        return service.snapshot(token(authorization))

    @app.post("/v1/chat")
    def chat(data: Chat, authorization: str | None = Header(None)):
        opts = Options.model_validate(data.model_dump(exclude={"text", "speak"}))
        return service.process(token(authorization), opts, text=data.text, speak=data.speak)

    @app.post("/v1/synthesize")
    def synthesize(data: Chat, authorization: str | None = Header(None)):
        with service.sessions.use(token(authorization)):
            return service.synthesize(
                data.text, Options.model_validate(data.model_dump(exclude={"text", "speak"}))
            )

    @app.post("/v1/transcribe")
    def transcribe(
        file: Annotated[UploadFile, File()],
        options: str = Form("{}"),
        authorization: str | None = Header(None),
    ):
        with service.sessions.use(token(authorization)):
            return service.transcribe(upload_data(file), parse_options(options))

    @app.post("/v1/voice/process")
    def voice(
        file: Annotated[UploadFile, File()],
        options: str = Form("{}"),
        authorization: str | None = Header(None),
    ):
        return service.process(token(authorization), parse_options(options), audio=upload_data(file))

    @app.post("/v1/context/upload")
    def upload(file: Annotated[UploadFile, File()], authorization: str | None = Header(None)):
        return service.attach(token(authorization), upload_data(file), file.filename or "")

    @app.get("/v1/context")
    def context(authorization: str | None = Header(None)):
        state = service.snapshot(token(authorization))
        return {k: v for k, v in state.items() if k != "history"}

    @app.delete("/v1/context")
    def clear(authorization: str | None = Header(None)):
        service.clear_context(token(authorization))
        return {"deleted": True}

    @app.get("/v1/metrics")
    def metrics(authorization: str | None = Header(None)):
        with service.sessions.use(token(authorization)):
            return service.metrics()

    return app

"""FastAPI application: public realtime WS, settings API, static test page."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path

from . import __version__

logger = logging.getLogger("realtimevoice")
from typing import Any, Callable

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .auth import extract_openai_ws_token, extract_ws_token, require_ws_auth, ws_subprotocol_to_accept
from .backends.base import Backends
from .backends.openai_http import build_backends
from .config import Settings, SettingsLoadError, SettingsStore, WebRtcConfig
from .errors import BackendError
from .ephemeral import EphemeralStore
from .transport import TransportRefusal, close_opened, open_session, pump_events

WEB_DIR = Path(__file__).parent / "web"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_WS_CLOSE_REASON_MAX = 100

# Build identity injected by the container image (Dockerfile ARG REVISION ->
# ENV REALTIMEVOICE_REVISION). A container has no .git checkout, so this is the
# only way ``/api/version`` can report the deployed revision. Restricted to a
# conservative character class so arbitrary env content is never echoed back.
_REVISION_ENV = "REALTIMEVOICE_REVISION"
_REVISION_RE = re.compile(r"[0-9A-Za-z._-]{1,64}")


def detect_revision(repo_root: Path = _REPO_ROOT) -> str:
    """Build identity of the served checkout, ``"unknown"`` on any failure.

    The ``REALTIMEVOICE_REVISION`` env var (set from the image build arg) is
    authoritative when present and valid. Otherwise the short git revision of
    the served checkout is used. Determined once at startup and never allowed
    to abort it: a missing git, a non-repo checkout or a dirty tree all fall
    back to ``"unknown"``.
    """
    env_revision = os.environ.get(_REVISION_ENV, "").strip()
    if _REVISION_RE.fullmatch(env_revision):
        return env_revision
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return "unknown"
    revision = result.stdout.strip()
    if result.returncode != 0 or not revision:
        return "unknown"
    return revision


class NoCacheStaticFiles(StaticFiles):
    """Static web assets that always revalidate.

    Browsers apply heuristic freshness to static responses that lack an
    explicit ``Cache-Control`` and then reuse ES modules from the disk cache
    without asking the server — a human retest can silently run pre-deploy
    client code. ``no-cache`` forces a conditional request on every load; the
    ``ETag`` / ``Last-Modified`` response stays a cheap 304 when unchanged.
    API responses are not served here and keep their own headers.
    """

    async def get_response(self, path: str, scope) -> object:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def sanitize_close_reason(text: str) -> str:
    """WS close reasons are limited (~100 bytes) and must not leak secrets."""
    from .logfilter import sanitize_error_text

    reason = sanitize_error_text(text)
    return reason.encode("utf-8")[:_WS_CLOSE_REASON_MAX].decode("utf-8", "ignore")


def default_backend_factory(settings: Settings, client: httpx.AsyncClient | None = None) -> Backends:
    stt, llm, tts = build_backends(settings.stt, settings.llm, settings.tts, client)
    return Backends(stt=stt, llm=llm, tts=tts)


BackendFactory = Callable[[Settings, httpx.AsyncClient | None], Backends]


async def _refuse(websocket: WebSocket, status: int, code: str, message: str, *, close_code: int) -> None:
    """Refuse a realtime connection before it is accepted, so the client can
    tell why: an HTTP status with an OpenAI-style error body where the server
    supports it (a close before accept reaches clients as a bare 403), the
    close code and reason otherwise."""
    if "websocket.http.response" in (websocket.scope.get("extensions") or {}):
        body = {"error": {"type": "invalid_request_error", "code": code, "message": message}}
        await websocket.send_denial_response(JSONResponse(status_code=status, content=body))
        return
    await websocket.close(code=close_code, reason=message)


def create_app(
    *,
    settings_store: SettingsStore | None = None,
    backend_factory: BackendFactory | None = None,
    auth_token: str = "",
    web_dir: Path | None = None,
    webrtc: WebRtcConfig | None = None,
) -> FastAPI:
    store = settings_store or SettingsStore()
    factory = backend_factory or default_backend_factory
    web = web_dir or WEB_DIR
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        # One HTTP client for every backend call; open sessions are closed
        # and the client with them when the server stops.
        app.state.http_client = httpx.AsyncClient(timeout=60.0)
        try:
            yield
        finally:
            await app.state.webrtc_calls.close_all()
            for session in list(app.state.sessions.values()):
                session.close()
            await app.state.http_client.aclose()

    app = FastAPI(title="somora_realtimevoice", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.settings_store = store
    app.state.backend_factory = factory
    app.state.auth_token = auth_token
    app.state.revision = detect_revision()
    app.state.sessions = {}
    app.state.http_client = None
    app.state.webrtc_config = webrtc or WebRtcConfig()
    app.state.ephemeral = EphemeralStore()
    from .profiles import Base64LRU, ProfileTestStore
    from .voices import SampleStore

    app.state.sample_store = SampleStore(store.data_dir)
    app.state.b64_cache = Base64LRU()
    app.state.profile_tests = ProfileTestStore()
    @app.exception_handler(ValueError)
    async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        status_code = getattr(exc, "status_code", None) or 422
        # content-safe detail: a raw pydantic ValidationError embeds the
        # submitted input values (credentials / reference material must
        # never be echoed back in the error body)
        from .logfilter import sanitize_error_text

        detail = sanitize_error_text(str(exc))
        content: dict[str, Any] = {"detail": detail, "code": getattr(exc, "code", None)}
        issues = getattr(exc, "issues", None)
        if issues is not None:
            content["issues"] = issues
        probes = getattr(exc, "probes", None)
        if probes is not None:
            content["probes"] = probes
        return JSONResponse(status_code=status_code, content=content)

    @app.exception_handler(SettingsLoadError)
    async def _settings_load_error_handler(_request: Request, exc: SettingsLoadError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc), "code": "settings_unavailable"})

    @app.exception_handler(BackendError)
    async def _backend_error_handler(_request: Request, exc: BackendError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": exc.message, "code": exc.code})

    from .routes_settings import register_settings_routes
    from .routes_catalog import register_catalog_routes
    from .routes_profiles import register_profile_routes

    from .routes_realtime import register_realtime_routes
    from .webrtc import CallRegistry

    app.state.webrtc_calls = CallRegistry(app.state.webrtc_config.max_calls)
    register_settings_routes(app)
    register_catalog_routes(app)
    register_profile_routes(app)
    register_realtime_routes(app)

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict:
        from .auth import require_http_auth

        require_http_auth(request)
        try:
            settings = await store.get()
        except SettingsLoadError as exc:
            from fastapi import HTTPException

            raise HTTPException(status_code=503, detail=str(exc))
        data: list[dict] = []
        for pid, profile in sorted(settings.conversation_profiles.items()):
            if not profile.enabled:
                continue
            data.append(
                {
                    "id": f"profile:{pid}",
                    "object": "model",
                    "owned_by": "realtimevoice",
                    "x_realtimevoice": {
                        "display_name": profile.display_name,
                        "language": profile.spec.language,
                        "default": pid == settings.default_set,
                    },
                }
            )
        data.append(
            {
                "id": "voice-route:auto",
                "object": "model",
                "owned_by": "realtimevoice",
                "x_realtimevoice": {
                    "display_name": "The set named by the call's voice",
                    "language": "",
                    "default": False,
                },
            }
        )
        return {"object": "list", "data": data}

    @app.websocket("/v1/realtime")
    async def realtime_endpoint(websocket: WebSocket, model: str = "") -> None:
        initial_session: dict | None = None
        warnings: list[str] = []
        compat = None
        if not require_ws_auth(websocket, app.state.auth_token):
            # an ephemeral token (client_secrets) is the other way in: single
            # use, and it carries the session the client asked for
            entry = app.state.ephemeral.consume(
                extract_ws_token(websocket) or extract_openai_ws_token(websocket) or ""
            )
            if entry is None:
                await _refuse(websocket, 401, "invalid_token", "invalid or missing token", close_code=4401)
                return
            stored_model = (entry.get("model") or "") if isinstance(entry.get("model"), str) else ""
            if stored_model and stored_model != model:
                await _refuse(
                    websocket, 403, "model_mismatch", "the token was issued for another model", close_code=4403
                )
                return
            from .webrtc import AppCompat

            # a client that got its token from client_secrets is the app's
            # Realtime client: the same compatibility rules as on its data channel
            compat = AppCompat("websocket")
            initial_session = compat.initial(entry, warnings)
        try:
            opened = await open_session(
                app, model, initial_session=initial_session or None, warnings=warnings
            )
        except TransportRefusal as exc:
            await _refuse(websocket, exc.status, exc.code, exc.message, close_code=exc.close_code)
            return
        session = opened.session
        try:
            await websocket.accept(subprotocol=ws_subprotocol_to_accept(websocket))

            async def send(event: dict) -> None:
                await websocket.send_json(compat.outbound(event) if compat is not None else event)

            opened.sender_task = asyncio.get_running_loop().create_task(pump_events(session, send))
            try:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    text = message.get("text")
                    if text is None:
                        session._emit_error(
                            "binary frames are not supported; send JSON events",
                            code="binary_frame_not_supported",
                        )
                        continue
                    try:
                        event = json.loads(text)
                    except ValueError:
                        session._emit_error("invalid JSON frame", code="invalid_json")
                        continue
                    if isinstance(event, dict):
                        session.handle_event(compat.inbound(event) if compat is not None else event)
                    else:
                        session._emit_error("event must be a JSON object", code="invalid_json")
            except WebSocketDisconnect:
                pass
        finally:
            await close_opened(opened)

    if web and web.exists():
        # `/` leads to the management UI; the static mount below also serves
        # the shared audio worklet the UI loads
        @app.get("/", include_in_schema=False)
        async def _root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/ui/", status_code=307)

        app.mount("/", NoCacheStaticFiles(directory=str(web), html=True), name="web")

    return app

"""HTTP side of the realtime transports: WebRTC calls (OpenAI Realtime and
GPT-Live dialects), their hangup, and ephemeral client secrets.

Errors always read `{"error": {"type", "code", "message"}}`, like the WebSocket
refusal, never FastAPI's `detail`."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.formparsers import MultiPartParser
from starlette.datastructures import UploadFile

from .auth import extract_bearer, token_ok
from .ephemeral import EphemeralStore, clamp_ttl
from .live import LiveDialect, input_items, new_live_id, parse_options
from .transport import TransportRefusal
from .webrtc import (
    AppCompat,
    CallLimitError,
    InvalidOffer,
    WebRtcCall,
    parse_dcid,
)

logger = logging.getLogger("realtimevoice.webrtc")

MAX_BODY_BYTES = 256 * 1024
MAX_SDP_BYTES = 64 * 1024
MAX_SESSION_BYTES = 128 * 1024


class _Reject(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return JSONResponse(
        status_code=status,
        content={"error": {"type": kind, "code": code, "message": message}},
        headers=headers,
    )


def _reject_response(exc: _Reject) -> JSONResponse:
    return _error(exc.status, exc.code, exc.message, exc.headers)


async def _read_body(request: Request, limit: int = MAX_BODY_BYTES) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise _Reject(413, "too_large", f"request body exceeds {limit} bytes")
        except ValueError:
            raise _Reject(400, "invalid_request", "invalid Content-Length") from None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise _Reject(413, "too_large", f"request body exceeds {limit} bytes")
    return bytes(body)


def _authenticate(request: Request, *, allow_ephemeral: bool) -> str | None:
    """None for the instance token, else the ephemeral token (peeked, not yet
    used). Raises _Reject 401. Header only: a token never rides in a URL."""
    token = extract_bearer(request)
    if token_ok(token, request.app.state.auth_token):
        return None
    if allow_ephemeral and token and request.app.state.ephemeral.peek(token) is not None:
        return token
    raise _Reject(401, "invalid_token", "invalid or missing token", {"WWW-Authenticate": "Bearer"})


def _check_enabled(app: FastAPI) -> None:
    if not app.state.webrtc_config.enabled:
        raise _Reject(503, "webrtc_disabled", "WebRTC is disabled on this server")


def _json_object(raw: Any, what: str, limit: int = MAX_SESSION_BYTES) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > limit:
            raise _Reject(413, "too_large", f"{what} exceeds {limit} bytes")
        raw = bytes(raw).decode("utf-8", "replace")
    if isinstance(raw, str):
        if len(raw.encode("utf-8")) > limit:
            raise _Reject(413, "too_large", f"{what} exceeds {limit} bytes")
        try:
            raw = json.loads(raw)
        except ValueError:
            raise _Reject(400, "invalid_session", f"{what} is not valid JSON") from None
    if not isinstance(raw, dict):
        raise _Reject(400, "invalid_session", f"{what} must be a JSON object")
    return raw


def _check_sdp(sdp: Any) -> str:
    if not isinstance(sdp, str) or not sdp.startswith("v=0"):
        raise _Reject(400, "invalid_sdp", "sdp must be an SDP offer starting with v=0")
    if len(sdp.encode("utf-8")) > MAX_SDP_BYTES:
        raise _Reject(413, "too_large", f"sdp exceeds {MAX_SDP_BYTES} bytes")
    return sdp


def _dcid(raw: str | None) -> int | None:
    try:
        return parse_dcid(raw)
    except ValueError as exc:
        raise _Reject(400, "invalid_dcid", str(exc)) from None


async def _one_shot(body: bytes) -> AsyncIterator[bytes]:
    yield body


async def _parse_multipart(request: Request, body: bytes) -> tuple[str | None, str | None]:
    try:
        form = await MultiPartParser(request.headers, _one_shot(body), max_files=2, max_fields=8).parse()
    except Exception:  # noqa: BLE001 - any malformed multipart is the client's
        raise _Reject(400, "invalid_request", "malformed multipart/form-data body") from None

    async def text(name: str) -> str | None:
        value = form.get(name)
        if isinstance(value, UploadFile):
            return (await value.read()).decode("utf-8", "replace")
        return value

    return await text("sdp"), await text("session")


async def _start_call(
    request: Request,
    *,
    model: str,
    offer: str,
    dcid: int | None,
    initial: dict[str, Any],
    warnings: list[str],
    call_id: str | None = None,
    live: LiveDialect | None = None,
    compat: AppCompat | None = None,
    idle_timeout_s: float | None = None,
    items: list[dict[str, Any]] | None = None,
) -> tuple[WebRtcCall, str]:
    """Open the session, negotiate, register. Raises _Reject."""
    app = request.app
    call = WebRtcCall(
        app, app.state.webrtc_calls, app.state.webrtc_config,
        call_id=call_id, live=live, compat=compat, idle_timeout_s=idle_timeout_s,
    )
    try:
        app.state.webrtc_calls.add(call)  # the slot is taken before any await
    except CallLimitError:
        raise _Reject(
            429, "concurrency_limit", "too many calls are open; try again shortly", {"Retry-After": "5"}
        ) from None
    try:
        await call.open(model, initial_session=initial or None, warnings=warnings)
        if live is not None:
            live.attach(call.session)
        for item in items or []:
            call.session.handle_event({"type": "conversation.item.create", "item": item})
        answer = await call.start(offer, dcid)
    except TransportRefusal as exc:
        await call.close("setup_failed")
        raise _Reject(exc.status, exc.code, exc.message) from None
    except InvalidOffer:
        await call.close("setup_failed")
        raise _Reject(400, "invalid_sdp", "the SDP offer was not accepted") from None
    except BaseException as exc:
        await call.close("setup_failed")
        if isinstance(exc, Exception):
            logger.error("call_setup_failed id=%s reason=%s", call.id, type(exc).__name__)
            raise _Reject(500, "internal_error", "could not set up the call") from None
        raise
    return call, answer


def register_realtime_routes(app: FastAPI) -> None:
    @app.post("/v1/realtime/calls")
    async def create_call(request: Request) -> Response:
        try:
            ephemeral = _authenticate(request, allow_ephemeral=True)
            _check_enabled(request.app)
            dcid = _dcid(request.query_params.get("dcid"))
            ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if ctype not in ("multipart/form-data", "application/sdp"):
                raise _Reject(415, "unsupported_media_type", "send multipart/form-data or application/sdp")
            body = await _read_body(request)
            posted: dict[str, Any] = {}
            if ctype == "multipart/form-data":
                sdp, raw_session = await _parse_multipart(request, body)
                if raw_session:
                    posted = _json_object(raw_session, "session")
            else:
                sdp = body.decode("utf-8", "replace")
            offer = _check_sdp(sdp)
            store: EphemeralStore = request.app.state.ephemeral
            stored = store.peek(ephemeral) if ephemeral else None
            query_model = request.query_params.get("model", "")
            session = {**(stored or {}), **posted}
            posted_model = posted.get("model") if isinstance(posted.get("model"), str) else ""
            model = posted_model or query_model
            stored_model = ""
            if stored is not None and isinstance(stored.get("model"), str):
                stored_model = stored["model"]
            if stored_model:
                # the token pins the model: the call may not name another one
                if model and model != stored_model:
                    raise _Reject(403, "model_mismatch", "the token was issued for another model")
                model = stored_model
            elif not model and isinstance(session.get("model"), str):
                model = session["model"]
            warnings: list[str] = []
            compat = AppCompat("webrtc")
            initial = compat.initial(session, warnings)
            if len(request.app.state.webrtc_calls) >= request.app.state.webrtc_config.max_calls:
                raise _Reject(429, "concurrency_limit", "too many calls are open; try again shortly", {"Retry-After": "5"})
            if ephemeral and store.consume(ephemeral) is None:
                raise _Reject(401, "invalid_token", "invalid or missing token", {"WWW-Authenticate": "Bearer"})
            call, answer = await _start_call(
                request, model=model, offer=offer, dcid=dcid, initial=initial, warnings=warnings, compat=compat
            )
        except _Reject as exc:
            return _reject_response(exc)
        return Response(
            content=answer,
            status_code=201,
            media_type="application/sdp",
            headers={"Location": f"/v1/realtime/calls/{call.id}"},
        )

    @app.post("/v1/realtime/calls/{call_id}/hangup")
    async def hangup_call(call_id: str, request: Request) -> Response:
        try:
            _authenticate(request, allow_ephemeral=False)
        except _Reject as exc:
            return _reject_response(exc)
        call = request.app.state.webrtc_calls.get(call_id)
        if call is None:
            return _error(404, "call_not_found", "no such call")
        await call.close("hangup")
        return JSONResponse(content={})

    @app.post("/v1/realtime/client_secrets")
    async def client_secrets(request: Request) -> Response:
        try:
            _authenticate(request, allow_ephemeral=False)
            raw_body = await _read_body(request)
            body = _json_object(raw_body, "request body", MAX_BODY_BYTES) if raw_body.strip() else {}
            session = _json_object(body.get("session") or {}, "session")
            if len(json.dumps(session)) > MAX_SESSION_BYTES:
                raise _Reject(413, "too_large", f"session exceeds {MAX_SESSION_BYTES} bytes")
            expires = body.get("expires_after")
            seconds = expires.get("seconds") if isinstance(expires, dict) else None
        except _Reject as exc:
            return _reject_response(exc)
        value, expires_at = request.app.state.ephemeral.create(session, clamp_ttl(seconds))
        return JSONResponse(content={"value": value, "expires_at": expires_at, "session": session})

    @app.post("/v1/live/sessions")
    async def create_live_session(request: Request) -> Response:
        try:
            _authenticate(request, allow_ephemeral=False)
            _check_enabled(request.app)
            body = _json_object(await _read_body(request), "request body", MAX_BODY_BYTES)
            session = body.get("session")
            transport = body.get("transport")
            if not isinstance(session, dict) or not isinstance(transport, dict):
                raise _Reject(400, "invalid_request", "session and transport objects are required")
            if transport.get("type") != "webrtc":
                raise _Reject(400, "invalid_transport", "transport.type must be 'webrtc'")
            offer = _check_sdp(transport.get("sdp"))
            raw_dcid = transport.get("dcid")
            dcid = None if raw_dcid is None else _dcid(str(raw_dcid))
            model = session.get("model") if isinstance(session.get("model"), str) else ""
            try:
                options = parse_options(session)
            except ValueError as exc:
                raise _Reject(400, "invalid_session", str(exc)) from None
            live_id = new_live_id()
            dialect = LiveDialect(
                live_id, model,
                allowed_client=options["allowed_client"], allowed_server=options["allowed_server"],
                max_call_s=request.app.state.webrtc_config.max_call_s,
            )
            call, answer = await _start_call(
                request,
                model=model,
                offer=offer,
                dcid=dcid,
                initial=dialect.map_session(session),
                warnings=[],
                call_id=live_id,
                live=dialect,
                idle_timeout_s=options["idle_timeout_s"],
                items=input_items(session.get("input")),
            )
        except _Reject as exc:
            return _reject_response(exc)
        return JSONResponse(
            status_code=201,
            content={
                "session": {"id": call.id, "model": call.session.model},
                "transport": {"type": "webrtc", "sdp": answer},
            },
        )

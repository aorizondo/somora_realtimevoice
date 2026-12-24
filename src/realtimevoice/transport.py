"""What every realtime transport shares: model resolution, session creation,
event pumping and teardown. The WebSocket endpoint and the WebRTC calls only
differ in how events and audio travel."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from fastapi import FastAPI

from .audio import AudioSink
from .backends.base import Backends
from .catalog import ResolvedSelection, SelectionError
from .config import SettingsLoadError
from .profiles import (
    PROFILE_PREFIX,
    PROFILE_TEST_PREFIX,
    VOICE_ROUTE_PREFIX,
    TestTicketError,
    pending_selection,
    resolve_default_set,
    resolve_profile,
    resolve_test,
    resolve_voice_route_full,
)
from .session import RealtimeSession, SessionConfigError

logger = logging.getLogger("realtimevoice")


class TransportRefusal(Exception):
    """A connection that must be refused before it starts: an HTTP status plus
    an OpenAI-style error code, and the WebSocket close code for the same."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    @property
    def close_code(self) -> int:
        return 1011 if self.status >= 500 else 4000 + self.status


@dataclass
class Opened:
    """A session with its backends, registered in `app.state.sessions`."""

    session: RealtimeSession
    backends: Backends
    # the task pumping session events out; close_opened() cancels it first
    sender_task: asyncio.Task | None = None


async def open_session(
    app: FastAPI,
    model: str,
    *,
    initial_session: dict[str, Any] | None = None,
    audio_sink: AudioSink | None = None,
    warnings: list[str] | None = None,
    on_closed: Callable[[], None] | None = None,
) -> Opened:
    """Resolve `model` to a frozen snapshot BEFORE any backend exists (an
    unknown set is refused explicitly, no silent default), then build the
    session. Raises TransportRefusal."""
    from .app import sanitize_close_reason

    store = app.state.settings_store
    factory = app.state.backend_factory
    try:
        settings = await store.get()
    except SettingsLoadError as exc:
        raise TransportRefusal(503, "settings_unavailable", sanitize_close_reason(str(exc))) from exc
    voice_route: dict | None = None
    route_pending = False
    route_resolver = None
    selection: ResolvedSelection | None = None
    connect_warnings: list[str] = warnings if warnings is not None else []
    try:
        if model.startswith(PROFILE_TEST_PREFIX):
            ticket = model[len(PROFILE_TEST_PREFIX):]
            entry = app.state.profile_tests.get(ticket)
            if entry is None:
                raise TestTicketError(ticket)
            pid, _expires = entry
            selection, voice_route = resolve_test(
                settings, pid,
                sample_store=app.state.sample_store, b64_cache=app.state.b64_cache,
                # F10: the unsaved editor selection captured with the ticket
                spec_override=app.state.profile_tests.spec_for(ticket),
            )
            voice_route = dict(voice_route)
        elif model.startswith(PROFILE_PREFIX):
            pid = model[len(PROFILE_PREFIX):]
            selection, voice_route = resolve_profile(
                settings, pid,
                sample_store=app.state.sample_store, b64_cache=app.state.b64_cache,
            )
            voice_route = dict(voice_route)
        elif model.startswith(VOICE_ROUTE_PREFIX):
            target = model[len(VOICE_ROUTE_PREFIX):]
            if target == "auto" or not target:
                # late binding: accept, no backends bound until the first
                # voice-carrying session.update resolves the full profile
                selection = pending_selection(settings)
                route_pending = True
                voice_route = {
                    "mode": "auto",
                    "requested": "",
                    "profile": "",
                    "revision": 0,
                }

                def _resolver(voice: str, _settings=settings):
                    return resolve_voice_route_full(
                        _settings, voice,
                        sample_store=app.state.sample_store, b64_cache=app.state.b64_cache,
                    )

                route_resolver = _resolver
            else:
                selection, voice_route = resolve_voice_route_full(
                    settings, target,
                    sample_store=app.state.sample_store, b64_cache=app.state.b64_cache,
                )
                voice_route = dict(voice_route)
        else:
            # a client naming no set: the set for other apps
            selection, voice_route = resolve_default_set(
                settings, sample_store=app.state.sample_store, b64_cache=app.state.b64_cache,
            )
            voice_route = dict(voice_route)
            voice_route["requested"] = model
    except SelectionError as exc:
        reason = sanitize_close_reason(str(exc))
        raise TransportRefusal(404, getattr(exc, "code", None) or "unknown_model", reason) from exc
    assert selection is not None
    if route_pending:
        # no STT/LLM/TTS backend may be bound before the route resolves
        backends = Backends()
    else:
        backends = factory(selection.settings, app.state.http_client)
    profile_mode = bool(voice_route and voice_route.get("mode") == "profile")

    def _closed(session_id: str) -> None:
        app.state.sessions.pop(session_id, None)
        if on_closed is not None:
            on_closed()

    try:
        session = RealtimeSession(
            backends=backends,
            settings=selection.settings,
            model=model,
            voice_frozen=profile_mode,
            resolved_info=None if route_pending else selection.info(),
            voice_route=voice_route if not route_pending else None,
            route_pending=route_pending,
            route_resolver=route_resolver,
            full_backend_factory=(
                (lambda s: factory(s, app.state.http_client)) if route_pending else None
            ),
            closed_cb=_closed,
            warnings=connect_warnings,
            initial_session=initial_session,
            audio_sink=audio_sink,
        )
    except SessionConfigError as exc:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(backends.aclose())
        raise TransportRefusal(400, "invalid_session", sanitize_close_reason(str(exc))) from exc
    except BaseException:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(backends.aclose())
        raise
    app.state.sessions[session.id] = session
    return Opened(session=session, backends=backends)


async def pump_events(session: RealtimeSession, send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
    """Hand every session event to `send` until the session ends."""
    async for event in session.events():
        await send(event)


async def close_opened(opened: Opened) -> None:
    """External teardown (TestClient, server shutdown) may cancel the task
    mid-cleanup; keep the cleanup itself running shielded so no task or async
    generator is destroyed while pending."""
    task = opened.sender_task
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    try:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(opened.session.aclose())
    finally:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(opened.backends.aclose())

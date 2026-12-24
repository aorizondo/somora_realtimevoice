"""Short-lived, single-use client tokens (`POST /v1/realtime/client_secrets`).

A token stands for one realtime session the instance-token holder prepared:
the app that receives it never sees the instance token. In memory only, so a
restart invalidates every token; the store keeps a digest, never the token."""

from __future__ import annotations

import collections
import hashlib
import math
import secrets
import time
from typing import Any, Callable

TOKEN_PREFIX = "ek_rtv_"
DEFAULT_TTL_S = 60
MIN_TTL_S = 10
MAX_TTL_S = 600
MAX_TOKENS = 256


def clamp_ttl(seconds: Any) -> int:
    """The requested lifetime, bounded; anything unusable means the default."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return DEFAULT_TTL_S
    # An int is always finite; math.isfinite would overflow on a huge JSON integer.
    if isinstance(seconds, float) and not math.isfinite(seconds):
        return DEFAULT_TTL_S
    return max(MIN_TTL_S, min(MAX_TTL_S, int(seconds)))


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class EphemeralStore:
    def __init__(self, *, max_tokens: int = MAX_TOKENS, clock: Callable[[], float] = time.time):
        self._max = max_tokens
        self._clock = clock
        # digest -> (expires_at, session); insertion order = age
        self._entries: collections.OrderedDict[str, tuple[float, dict[str, Any]]] = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def create(self, session: dict[str, Any], ttl_s: int) -> tuple[str, int]:
        """A new token for `session`; returns (token, expires_at epoch seconds)."""
        self._sweep()
        while len(self._entries) >= self._max:
            self._entries.popitem(last=False)  # the oldest gives way
        token = TOKEN_PREFIX + secrets.token_urlsafe(32)
        expires_at = self._clock() + ttl_s
        self._entries[_digest(token)] = (expires_at, dict(session))
        return token, int(expires_at)

    def peek(self, token: str) -> dict[str, Any] | None:
        entry = self._entries.get(_digest(token)) if token.startswith(TOKEN_PREFIX) else None
        if entry is None:
            return None
        if entry[0] <= self._clock():
            self._entries.pop(_digest(token), None)
            return None
        return entry[1]

    def consume(self, token: str) -> dict[str, Any] | None:
        """The session of a valid token, which is used up by this call."""
        session = self.peek(token)
        if session is not None:
            self._entries.pop(_digest(token), None)
        return session

    def _sweep(self) -> None:
        now = self._clock()
        for key in [k for k, (expires_at, _s) in self._entries.items() if expires_at <= now]:
            del self._entries[key]

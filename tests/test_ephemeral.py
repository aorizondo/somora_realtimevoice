"""Ephemeral client tokens: the store, POST /v1/realtime/client_secrets, and
where such a token is (and is not) accepted."""

import pytest
from fastapi.testclient import TestClient

from realtimevoice.ephemeral import MAX_TOKENS, EphemeralStore, clamp_ttl
from webrtc_peer import Peer, api_client, auth, make_app, post_call

TOKEN = "rtc-token"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ------------------------------------------------------------------- the store


@pytest.mark.parametrize(
    "seconds,expected",
    [(None, 60), ("x", 60), (True, 60), (1, 10), (10, 10), (45, 45), (9999, 600), (45.9, 45)],
)
def test_ttl_is_clamped(seconds, expected):
    assert clamp_ttl(seconds) == expected


def test_token_is_single_use_and_expires():
    clock = Clock()
    store = EphemeralStore(clock=clock)
    token, expires_at = store.create({"instructions": "x"}, 30)
    assert token.startswith("ek_rtv_") and expires_at == 1030
    assert store.peek(token) == {"instructions": "x"}
    assert store.consume(token) == {"instructions": "x"}
    assert store.consume(token) is None
    other, _ = store.create({}, 30)
    clock.now += 31
    assert store.consume(other) is None
    assert store.consume("ek_rtv_unknown") is None and store.consume("not-ours") is None


def test_store_is_capped_and_keeps_no_plain_token():
    store = EphemeralStore()
    first, _ = store.create({}, 60)
    for _ in range(MAX_TOKENS):
        store.create({}, 60)
    assert len(store) == MAX_TOKENS
    assert store.peek(first) is None  # the oldest gave way
    assert all(first not in key for key in store._entries)


# ---------------------------------------------------------------- the endpoint


async def _secret(client, body=None):
    return await client.post("/v1/realtime/client_secrets", json=body or {}, headers=auth())


async def test_client_secrets_shape_and_clamp(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        r = await _secret(client, {"expires_after": {"anchor": "created_at", "seconds": 5000}, "session": {"instructions": "Hi"}})
        assert r.status_code == 200
        body = r.json()
        assert body["value"].startswith("ek_rtv_") and body["session"] == {"instructions": "Hi"}
        assert 595 <= body["expires_at"] - int(__import__("time").time()) <= 601
        default = await client.post("/v1/realtime/client_secrets", headers=auth())
        assert default.status_code == 200 and default.json()["session"] == {}
        bad = await _secret(client, {"session": "nope"})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_session"
        denied = await client.post("/v1/realtime/client_secrets", json={}, headers=auth("wrong"))
        assert denied.status_code == 401 and denied.json()["error"]["code"] == "invalid_token"


async def test_an_ephemeral_token_cannot_mint_tokens_or_hang_up(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        ek = (await _secret(client)).json()["value"]
        assert (await client.post("/v1/realtime/client_secrets", json={}, headers=auth(ek))).status_code == 401
        assert (await client.post("/v1/realtime/calls/rtc_x/hangup", headers=auth(ek))).status_code == 401
        assert (await client.post("/v1/live/sessions", json={}, headers=auth(ek))).status_code == 401
        # still valid: none of the above used it up
        assert app.state.ephemeral.peek(ek) is not None


async def test_an_ephemeral_token_is_refused_on_management_routes(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        ek = (await _secret(client)).json()["value"]
        for path in ("/api/settings", "/api/voices", "/v1/models", "/api/version"):
            r = await client.get(path, headers=auth(ek))
            assert r.status_code in (401, 404), (path, r.status_code)
            if path != "/api/version":
                assert r.status_code == 401, path
        assert app.state.ephemeral.peek(ek) is not None


async def test_ephemeral_token_opens_one_call_with_its_session(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer()
    async with api_client(app) as client:
        ek = (await _secret(client, {"session": {"instructions": "Nur ein Wort."}})).json()["value"]
        offer = await peer.offer()
        r = await client.post(
            "/v1/realtime/calls", content=offer, headers={**auth(ek), "Content-Type": "application/sdp"}
        )
        assert r.status_code == 201
        await peer.accept(r.text)
        try:
            created = await peer.wait_for("session.created")
            assert created["session"]["instructions"] == "Nur ein Wort."
            again = await client.post(
                "/v1/realtime/calls", content=offer, headers={**auth(ek), "Content-Type": "application/sdp"}
            )
            assert again.status_code == 401
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_ephemeral_token_for_another_model_is_refused_on_calls(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        ek = (await _secret(client, {"session": {"model": "profile:a"}})).json()["value"]
        r = await client.post(
            "/v1/realtime/calls?model=profile:b",
            content="v=0\r\n",
            headers={**auth(ek), "Content-Type": "application/sdp"},
        )
        assert r.status_code == 403 and r.json()["error"]["code"] == "model_mismatch"


# ------------------------------------------------------------------ WebSocket


def _issue(app, session):
    token, _ = app.state.ephemeral.create(session, 60)
    return token


def test_ephemeral_token_is_accepted_on_the_websocket_once(tmp_path):
    app, _ = make_app(tmp_path)
    token = _issue(app, {"instructions": "Kurz bitte.", "model": ""})
    with TestClient(app) as tc:
        with tc.websocket_connect("/v1/realtime?model=", subprotocols=["rtv.bearer", f"rtv.bearer.{token}"]) as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["session"]["instructions"] == "Kurz bitte."
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime?model=", subprotocols=["rtv.bearer", f"rtv.bearer.{token}"]):
                pass


def test_ephemeral_token_for_another_model_is_refused_on_the_websocket(tmp_path):
    app, _ = make_app(tmp_path)
    token = _issue(app, {"model": "profile:a"})
    with TestClient(app) as tc:
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime?model=profile:b", subprotocols=["rtv.bearer", f"rtv.bearer.{token}"]):
                pass


def test_an_expired_or_made_up_token_is_refused_on_the_websocket(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as tc:
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime", subprotocols=["rtv.bearer", "rtv.bearer.ek_rtv_made-up"]):
                pass


def test_a_bad_stored_session_is_refused_on_the_websocket(tmp_path):
    app, _ = make_app(tmp_path)
    token = _issue(app, {"modalities": ["text"]})
    with TestClient(app) as tc:
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime", subprotocols=["rtv.bearer", f"rtv.bearer.{token}"]):
                pass
        assert not app.state.sessions


# ------------------------------------------------- review fixes: pinning, TTL, WS forms


async def test_a_token_pins_the_model_of_a_call(tmp_path):
    app, _ = make_app(tmp_path)
    pinned = "profile:test-set"
    async with api_client(app) as client:
        async def call_with(session, query=""):
            ek = (await _secret(client, {"session": {"model": pinned}})).json()["value"]
            peer = Peer()
            offer = await peer.offer()
            files = {"sdp": (None, offer)}
            if session is not None:
                files["session"] = (None, __import__("json").dumps(session))
            r = await client.post(f"/v1/realtime/calls{query}", files=files, headers=auth(ek))
            return r, peer

        r, peer = await call_with({"model": "profile:other"})
        assert r.status_code == 403 and r.json()["error"]["code"] == "model_mismatch"
        assert not app.state.sessions
        await peer.close()
        r, peer = await call_with({}, "?model=profile:other")
        assert r.status_code == 403
        await peer.close()
        for session, query in (({"model": pinned}, ""), ({}, ""), (None, f"?model={pinned}")):
            r, peer = await call_with(session, query)
            assert r.status_code == 201, (session, query, r.text)
            assert next(iter(app.state.sessions.values())).model == pinned
            await app.state.webrtc_calls.close_all()
            await peer.close()


def test_non_finite_ttl_is_the_default():
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert clamp_ttl(bad) == 60


def test_a_huge_integer_ttl_is_clamped_not_an_overflow():
    # json.loads turns a 400-digit literal into an int that no float can hold
    assert clamp_ttl(10**400) == 600
    assert clamp_ttl(-(10**400)) == 10


async def test_nan_ttl_is_a_200_not_a_500(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        for raw in ('NaN', 'Infinity', '-Infinity'):
            r = await client.post(
                "/v1/realtime/client_secrets",
                content='{"expires_after": {"seconds": %s}}' % raw,
                headers={**auth(), "Content-Type": "application/json"},
            )
            assert r.status_code == 200, raw
            assert 55 <= r.json()["expires_at"] - int(__import__("time").time()) <= 61


def test_openai_browser_subprotocol_accepts_ephemeral_tokens_only(tmp_path):
    app, _ = make_app(tmp_path)
    token = _issue(app, {"instructions": "Per Subprotokoll."})
    with TestClient(app) as tc:
        with tc.websocket_connect(
            "/v1/realtime", subprotocols=["realtime", f"openai-insecure-api-key.{token}", "openai-beta.realtime-v1"]
        ) as ws:
            assert ws.accepted_subprotocol == "realtime"
            assert ws.receive_json()["session"]["instructions"] == "Per Subprotokoll."
        # the instance token never authenticates this way
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime", subprotocols=["realtime", f"openai-insecure-api-key.{TOKEN}"]):
                pass
        # a used token is gone
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime", subprotocols=["realtime", f"openai-insecure-api-key.{token}"]):
                pass


def test_websocket_keeps_validating_audio_formats_of_a_stored_session(tmp_path):
    app, _ = make_app(tmp_path)
    token = _issue(app, {"type": "realtime", "audio": {"input": {"format": {"type": "audio/pcmu"}}}})
    with TestClient(app) as tc:
        with pytest.raises(Exception):
            with tc.websocket_connect("/v1/realtime", subprotocols=["rtv.bearer", f"rtv.bearer.{token}"]):
                pass
        assert not app.state.sessions
    ok = _issue(app, {"type": "realtime", "model": "", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}})
    with TestClient(app) as tc:
        with tc.websocket_connect("/v1/realtime", subprotocols=["rtv.bearer", f"rtv.bearer.{ok}"]) as ws:
            assert ws.receive_json()["type"] == "session.created"

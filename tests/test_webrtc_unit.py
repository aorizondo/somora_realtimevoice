"""WebRTC pieces without a media connection: the paced track, session
sanitising, SDP rewriting and the HTTP surface of POST /v1/realtime/calls."""

import json

import numpy as np
import pytest

from fake_backends import tone_pcm
from realtimevoice.config import SettingsStore, WebRtcConfig
from realtimevoice.app import create_app
from realtimevoice.webrtc import (
    AppCompat,
    PacedPcmTrack,
    cap_tool_output,
    parse_dcid,
    rewrite_candidates,
    sanitize_session,
    scrub_fatal_markers,
)
from webrtc_peer import Peer, api_client, auth, make_app, post_call

OFFER = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\n"


# ---------------------------------------------------------------- pure helpers


def test_sanitize_session_drops_transport_fields_and_keeps_the_rest():
    warnings: list[str] = []
    out = sanitize_session(
        {
            "type": "realtime",
            "model": "x",
            "instructions": "Be brief.",
            "tools": [{"type": "function", "name": "t"}],
            "audio": {
                "input": {"format": {"type": "audio/pcm"}, "turn_detection": {"type": "semantic_vad", "eagerness": "high"}},
                "output": {"format": {"type": "audio/pcmu"}, "speed": 1.2, "voice": "marin"},
            },
        },
        warnings,
    )
    assert "type" not in out and "model" not in out
    assert out["instructions"] == "Be brief." and out["tools"][0]["name"] == "t"
    assert out["audio"]["output"] == {"voice": "marin"}
    assert "format" not in out["audio"]["input"]
    assert out["audio"]["input"]["turn_detection"]["type"] == "server_vad"
    assert warnings == ["semantic_vad_mapped_to_server_vad"]


def test_sanitize_session_does_not_touch_its_input():
    source = {"audio": {"output": {"speed": 2}}}
    sanitize_session(source, [])
    assert source == {"audio": {"output": {"speed": 2}}}


@pytest.mark.parametrize("eagerness,expected", [("low", 800), ("high", 300), ("medium", None), ("auto", None), (None, None)])
def test_semantic_vad_eagerness_maps_to_silence(eagerness, expected):
    td = {"type": "semantic_vad", "create_response": True, "interrupt_response": False}
    if eagerness:
        td["eagerness"] = eagerness
    warnings: list[str] = []
    out = sanitize_session({"audio": {"input": {"turn_detection": td}}}, warnings, transport_fields=False)
    mapped = out["audio"]["input"]["turn_detection"]
    assert mapped["type"] == "server_vad" and "eagerness" not in mapped
    assert mapped.get("silence_duration_ms") == expected
    assert mapped["create_response"] is True and mapped["interrupt_response"] is False
    assert warnings == ["semantic_vad_mapped_to_server_vad"]


def test_eagerness_never_overrides_a_silence_the_client_set():
    td = {"type": "semantic_vad", "eagerness": "low", "silence_duration_ms": 500}
    out = sanitize_session({"turn_detection": td}, None)
    assert out["turn_detection"] == {"type": "server_vad", "silence_duration_ms": 500}


def test_websocket_mode_keeps_audio_formats_but_still_drops_type_and_model():
    session = {"type": "realtime", "model": "m", "audio": {"output": {"format": {"type": "audio/pcm"}, "speed": 1.1}}}
    out = sanitize_session(session, None, transport_fields=False)
    assert out == {"audio": {"output": {"format": {"type": "audio/pcm"}, "speed": 1.1}}}


def test_app_compat_records_the_voice_and_strips_a_repeat():
    compat = AppCompat("webrtc")
    initial = compat.initial({"audio": {"output": {"voice": "marin"}}, "instructions": "a"}, [])
    assert compat.client_voice == "marin" and initial["audio"]["output"]["voice"] == "marin"
    update = compat.inbound({"type": "session.update", "session": {
        "type": "realtime", "model": "m", "voice": "marin", "instructions": "b",
        "audio": {"output": {"voice": "marin"}, "input": {"turn_detection": {"type": "semantic_vad", "eagerness": "high"}}}}})
    session = update["session"]
    assert session["instructions"] == "b" and "voice" not in session and "voice" not in session["audio"]["output"]
    assert "type" not in session and "model" not in session
    assert session["audio"]["input"]["turn_detection"] == {"type": "server_vad", "silence_duration_ms": 300}
    other = compat.inbound({"type": "session.update", "session": {"audio": {"output": {"voice": "cedar"}}}})
    assert other["session"]["audio"]["output"]["voice"] == "cedar"
    # the first voice an update carries is recorded when the call began without one
    late = AppCompat("webrtc")
    assert late.initial({}, []) == {} and late.client_voice is None
    first = late.inbound({"type": "session.update", "session": {"voice": "marin"}})
    assert late.client_voice == "marin" and "voice" not in first["session"]


def test_app_compat_passes_other_events_unchanged():
    compat = AppCompat("webrtc")
    for event in (
        {"type": "conversation.item.truncate", "item_id": "i", "content_index": 0, "audio_end_ms": 5},
        {"type": "response.create"},
        {"type": "response.cancel"},
        {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": []}},
    ):
        assert compat.inbound(event) is event


def test_app_compat_outbound_renames_the_busy_code_and_scrubs():
    compat = AppCompat("webrtc")
    busy = compat.outbound({"type": "error", "error": {"type": "already_active_response", "code": "already_active_response", "message": "busy"}})
    assert busy["error"]["code"] == busy["error"]["type"] == "conversation_already_has_active_response"
    assert compat.outbound({"type": "response.done"}) == {"type": "response.done"}
    scrubbed = compat.outbound({"type": "error", "error": {"type": "x", "code": "llm_http_error", "message": "Permission denied"}})
    assert scrubbed["error"]["message"] == "access denied"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("invalid_api_key", "invalid_credential"),
        ("Insufficient_Quota", "usage_limit"),
        ("model_not_found", "unknown_model"),
        ("Incorrect API key provided", "Incorrect credential provided"),
        ("bad api_key", "bad credential"),
        ("api-key", "credential"),
        ("Authentication failed", "auth failed"),
        ("Permission denied", "access denied"),
        ("missing permissions", "missing access"),
        ("quota exceeded", "usage limit exceeded"),
        ("Billing hard limit", "usage limit hard limit"),
        ("all fine", "all fine"),
    ],
)
def test_scrub_fatal_markers_one_case_per_marker(text, expected):
    event = {"type": "error", "error": {"type": text, "code": text, "message": text, "fatal": False}}
    error = scrub_fatal_markers(event)["error"]
    assert error["type"] == error["code"] == error["message"] == expected and error["fatal"] is False
    assert event["error"]["message"] == text  # the input is not touched


def test_scrub_fatal_markers_leaves_other_events_alone():
    event = {"type": "response.done", "response": {"status": "permission"}}
    assert scrub_fatal_markers(event) is event


def test_cap_tool_output():
    small = {"type": "function_call_output", "call_id": "c", "output": "x" * 12_000}
    assert cap_tool_output(small) is small
    big = {"type": "function_call_output", "call_id": "c", "output": "y" * 12_005}
    capped = cap_tool_output(big)
    assert capped["output"] == "y" * 12_000 + "\n[output truncated: 5 more characters]"
    assert len(big["output"]) == 12_005 and capped["call_id"] == "c"
    message = {"type": "message", "output": "y" * 20_000}
    assert cap_tool_output(message) is message


@pytest.mark.parametrize("raw,expected", [(None, None), ("0", 0), ("7", 7), ("65534", 65534)])
def test_parse_dcid_accepts(raw, expected):
    assert parse_dcid(raw) == expected


@pytest.mark.parametrize("raw", ["", "-1", "65535", "123456", "7a", " 7", "1.5"])
def test_parse_dcid_rejects(raw):
    with pytest.raises(ValueError):
        parse_dcid(raw)


def test_rewrite_candidates_swaps_ipv4_host_and_drops_ipv6():
    sdp = "\r\n".join(
        [
            "m=audio 9 UDP/TLS/RTP/SAVPF 111",
            "a=candidate:1 1 udp 2130706431 172.17.0.2 50000 typ host",
            "a=candidate:2 1 udp 2130706431 172.18.0.2 50000 typ host",
            "a=candidate:3 1 udp 2130706431 fe80::1 50001 typ host",
            "a=candidate:4 1 udp 1694498815 203.0.113.9 50002 typ srflx raddr 0.0.0.0 rport 0",
            "a=end-of-candidates",
            "",
        ]
    )
    out = rewrite_candidates(sdp, "192.0.2.10")
    assert out.count("192.0.2.10 50000 typ host") == 1  # the duplicate collapses
    assert "172.17.0.2" not in out and "fe80" not in out
    assert "203.0.113.9 50002 typ srflx" in out
    assert rewrite_candidates(sdp, "") == sdp


def test_webrtc_config_from_env():
    cfg = WebRtcConfig.from_env(
        {
            "REALTIMEVOICE_WEBRTC_ENABLED": "0",
            "REALTIMEVOICE_WEBRTC_ICE_SERVERS": json.dumps([{"urls": "turn:t.example:3478", "username": "u", "credential": "c"}]),
            "REALTIMEVOICE_WEBRTC_MAX_CALLS": "2",
            "REALTIMEVOICE_WEBRTC_IDLE_TIMEOUT_S": "5",
        }
    )
    assert cfg.enabled is False and cfg.max_calls == 2 and cfg.idle_timeout_s == 5.0
    assert cfg.ice_servers == ({"urls": "turn:t.example:3478", "username": "u", "credential": "c"},)
    default = WebRtcConfig.from_env({})
    assert default.enabled and default.ice_servers == () and default.max_calls == 4
    with pytest.raises(ValueError) as bad:
        WebRtcConfig.from_env({"REALTIMEVOICE_WEBRTC_ICE_SERVERS": '{"secret": "hunter2"}'})
    assert "hunter2" not in str(bad.value)


# ------------------------------------------------------------------ the track


async def test_track_returns_silence_when_idle_and_paces_frames():
    import time

    track = PacedPcmTrack()
    start = time.monotonic()
    frames = [await track.recv() for _ in range(6)]
    elapsed = time.monotonic() - start
    assert 0.08 <= elapsed < 0.3  # 5 intervals of 20 ms
    assert [f.pts for f in frames] == [i * 480 for i in range(6)]
    assert frames[0].sample_rate == 24000 and frames[0].samples == 480
    assert not np.any(frames[0].to_ndarray())


async def test_track_plays_queued_audio_and_reports_playout():
    track = PacedPcmTrack()
    seen = []
    track.on_playout = lambda *args: seen.append(args)
    track.write("r1", "i1", tone_pcm(100))  # 5 frames
    track.end("r1")
    assert track.playing
    first = await track.recv()
    assert np.abs(first.to_ndarray()).max() > 1000
    assert seen[0][:3] == ("started", "r1", "i1")
    for _ in range(4):
        await track.recv()
    assert not track.playing
    assert [s[0] for s in seen] == ["started", "stopped"]
    assert seen[1][3] == pytest.approx(100.0)


async def test_track_flush_reports_played_and_dropped_ms():
    track = PacedPcmTrack()
    track.write("r1", "i1", tone_pcm(200))
    await track.recv()
    await track.recv()  # 40 ms played
    flushed = track.flush()
    assert len(flushed) == 1
    rid, item, played, dropped = flushed[0]
    assert (rid, item) == ("r1", "i1")
    assert played == pytest.approx(40.0) and dropped == pytest.approx(160.0)
    assert not track.playing and track.flush() == []
    silent = await track.recv()
    assert not np.any(silent.to_ndarray())


async def test_track_buffer_is_capped_and_the_oldest_audio_gives_way():
    track = PacedPcmTrack(max_buffer_ms=1000)
    for _ in range(15):
        track.write("r1", "i1", tone_pcm(100))
    assert track.overflow_dropped_ms == pytest.approx(500.0)
    assert track._buffered <= 1000 * 48


async def test_stopped_track_ends_recv():
    from aiortc.mediastreams import MediaStreamError

    track = PacedPcmTrack()
    track.stop()
    with pytest.raises(MediaStreamError):
        await track.recv()


# ---------------------------------------------------------------- HTTP surface


async def test_calls_require_the_instance_token(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        response = await post_call(client, OFFER, token="wrong")
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "invalid_token"
        assert set(response.json()["error"]) == {"type", "code", "message"}
        none = await client.post("/v1/realtime/calls", content=OFFER, headers={"Content-Type": "application/sdp"})
        assert none.status_code == 401
        # a token in the URL is not accepted for calls
        query = await client.post(
            "/v1/realtime/calls?token=rtc-token", content=OFFER, headers={"Content-Type": "application/sdp"}
        )
        assert query.status_code == 401


async def test_calls_content_type_sdp_and_dcid_checks(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        wrong = await client.post("/v1/realtime/calls", json={"sdp": OFFER}, headers=auth())
        assert wrong.status_code == 415 and wrong.json()["error"]["code"] == "unsupported_media_type"
        for bad in ("abc", "70000", "-1"):
            r = await post_call(client, OFFER, query=f"?dcid={bad}")
            assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_dcid", bad
        no_sdp = await client.post("/v1/realtime/calls", files={"session": (None, "{}")}, headers=auth())
        assert no_sdp.status_code == 400 and no_sdp.json()["error"]["code"] == "invalid_sdp"
        not_sdp = await post_call(client, "hello")
        assert not_sdp.status_code == 400 and not_sdp.json()["error"]["code"] == "invalid_sdp"
        bad_json = await client.post(
            "/v1/realtime/calls", files={"sdp": (None, OFFER), "session": (None, "{nope")}, headers=auth()
        )
        assert bad_json.status_code == 400 and bad_json.json()["error"]["code"] == "invalid_session"


async def test_calls_body_size_limits(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        big = "v=0\r\n" + "a=x\r\n" * 60_000
        declared = await client.post(
            "/v1/realtime/calls", content=big, headers={**auth(), "Content-Type": "application/sdp"}
        )
        assert declared.status_code == 413 and declared.json()["error"]["code"] == "too_large"

        async def chunks():
            for _ in range(80):
                yield b"v=0\r\n" + b"a" * 4096  # no Content-Length: counted while reading

        streamed = await client.post(
            "/v1/realtime/calls", content=chunks(), headers={**auth(), "Content-Type": "application/sdp"}
        )
        assert streamed.status_code == 413
        sdp_too_big = await post_call(client, "v=0\r\n" + "a" * 70_000)
        assert sdp_too_big.status_code == 413


async def test_calls_unknown_model_is_a_404_in_openai_shape(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        r = await post_call(client, OFFER, {"model": "profile:nope"})
        assert r.status_code == 404
        assert set(r.json()["error"]) == {"type", "code", "message"}
        assert "detail" not in r.json()
        assert not app.state.sessions and len(app.state.webrtc_calls) == 0
        via_query = await post_call(client, OFFER, query="?model=profile:nope")
        assert via_query.status_code == 404


async def test_calls_without_any_set_selected_are_refused(tmp_path):
    from realtimevoice.config import Settings

    app = create_app(
        settings_store=SettingsStore(data_dir=str(tmp_path), settings=Settings()),
        backend_factory=lambda s, c=None: None,
        auth_token="rtc-token",
    )
    async with api_client(app) as client:
        r = await post_call(client, OFFER)
        assert r.status_code == 404 and r.json()["error"]["code"] == "no_set_selected"


async def test_calls_bad_session_config_is_a_400(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        r = await post_call(client, OFFER, {"modalities": ["text"]})
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_session"
        assert not app.state.sessions


async def test_calls_an_offer_aiortc_rejects_is_a_400_and_leaves_nothing_behind(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        r = await post_call(client, "v=0\r\nthis is not sdp\r\n")
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_sdp"
        assert not app.state.sessions and len(app.state.webrtc_calls) == 0


async def test_calls_can_be_disabled(tmp_path):
    app, _ = make_app(tmp_path, webrtc=WebRtcConfig(enabled=False))
    async with api_client(app) as client:
        r = await post_call(client, OFFER)
        assert r.status_code == 503 and r.json()["error"]["code"] == "webrtc_disabled"


async def test_raw_sdp_with_model_query_and_hangup_needs_the_instance_token(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(with_channel=True)
    async with api_client(app) as client:
        offer = await peer.offer()
        r = await client.post(
            "/v1/realtime/calls?model=", content=offer, headers={**auth(), "Content-Type": "application/sdp"}
        )
        assert r.status_code == 201
        await peer.accept(r.text)
        try:
            await peer.wait_for("session.created")
            location = r.headers["location"]
            denied = await client.post(f"{location}/hangup", headers=auth("wrong"))
            assert denied.status_code == 401
            assert len(app.state.webrtc_calls) == 1
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()

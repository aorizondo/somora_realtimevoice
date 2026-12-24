"""The GPT-Live dialect (best effort): POST /v1/live/sessions end to end over
aiortc, and the event translation on its own."""

import json
import time

from fake_backends import FakeLLM, FakeTTS
from realtimevoice.live import BRIDGE, LiveDialect, input_items, parse_options
from webrtc_peer import Peer, api_client, auth, make_app, wait_until

TOOL = {"type": "function", "name": "lookup", "description": "Look something up", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}


async def _live(client, peer: Peer, session=None, **transport):
    body = {
        "session": {"model": "", **(session or {})},
        "transport": {"type": "webrtc", "sdp": await peer.offer(), **transport},
    }
    response = await client.post("/v1/live/sessions", json=body, headers=auth())
    assert response.status_code == 201, response.text
    await peer.accept(response.json()["transport"]["sdp"])
    return response.json()


def _only_session(app):
    return next(iter(app.state.sessions.values()))


# ------------------------------------------------------------------ pure pieces


def test_map_session_composes_front_bridge_and_delegate():
    d = LiveDialect("s", "m")
    mapped = d.map_session(
        {
            "model": "gpt-live-1.2",
            "instructions": "Hilf.",
            "audio": {"output": {"voice": "marin"}},
            "delegation": {"type": "responses", "responses": {"model": "x", "instructions": "SCREEN 1", "reasoning": {"effort": "low"}, "tools": [TOOL]}},
        }
    )
    assert mapped == {
        "instructions": "Hilf.\n\n" + BRIDGE + "\n\nSCREEN 1",
        "audio": {"output": {"voice": "marin"}},
        "tools": [TOOL],
    }
    assert BRIDGE.startswith("# Acting for the user\nYou are both the voice the user hears")
    # an update: only what changed; a missing tools key keeps the tools; the voice is the start's
    update = d.map_session({"audio": {"output": {"voice": "cedar"}}, "delegation": {"type": "responses", "responses": {"instructions": "SCREEN 2"}}})
    assert update == {"instructions": "Hilf.\n\n" + BRIDGE + "\n\nSCREEN 2"}
    assert d.map_session({"instructions": "Hilf."}) == {}
    assert d.map_session({"instructions": "Neu."})["instructions"].startswith("Neu.\n\n" + BRIDGE)


def test_map_session_without_responses_delegation_is_the_front_alone():
    # client delegation: the local model answers, no tools are taken, no bridge
    d = LiveDialect("s", "m")
    assert d.map_session({"delegation": {"type": "client"}}) == {}
    assert d.map_session({"instructions": "Nur vorn."}) == {"instructions": "Nur vorn."}
    assert d.composed == "Nur vorn."


def test_parse_options_clamps_and_reads_event_filters():
    options = parse_options(
        {"idle_timeout_s": 5000, "client": {"data_channel": {"allowed_client_events": ["session.close"], "allowed_server_events": "all"}}}
    )
    assert options["idle_timeout_s"] == 3600.0
    assert options["allowed_client"] == frozenset({"session.close"}) and options["allowed_server"] is None
    assert parse_options({"idle_timeout_s": 1})["idle_timeout_s"] == 5.0


def test_input_items():
    items = input_items(["hallo", {"role": "assistant", "content": "ja"}, {"content": [{"type": "input_text", "text": "x"}]}, 5, {"content": ""}])
    assert [i["role"] for i in items] == ["user", "assistant", "user"]
    assert items[1]["content"][0]["type"] == "output_text"
    assert input_items([{"role": "developer", "content": "Sei kurz."}])[0]["role"] == "system"


def test_outbound_translation():
    d = LiveDialect("sess_live_1", "m", max_call_s=600)
    now = time.time()
    started = d.outbound({"type": "session.created", "session": {"instructions": "i", "voice": "v"}})
    assert [e["type"] for e in started] == ["session.started"]
    session = started[0]["session"]
    assert now + 599 < session.pop("expires_at") < now + 601
    assert session == {"id": "sess_live_1", "model": "m", "instructions": "i", "audio": {"output": {"voice": "v"}}}
    transcript = d.outbound({"type": "conversation.item.input_audio_transcription.completed", "item_id": "a", "transcript": "t"})
    assert [e["type"] for e in transcript] == ["session.input_transcript.delta", "session.input_transcript.done"]
    delta = transcript[0]
    assert delta["item_id"] == "a" and delta["delta"] == "t"
    assert isinstance(delta["start_ms"], int) and isinstance(delta["end_ms"], int) and delta["start_ms"] <= delta["end_ms"]
    assert transcript[1] == {"type": "session.input_transcript.done", "item_id": "a", "transcript": "t"}
    spoken = d.outbound({"type": "response.output_audio_transcript.delta", "item_id": "a", "delta": "x"})[0]
    assert spoken["type"] == "session.output_transcript.delta" and spoken["start_ms"] == spoken["end_ms"]
    assert d.outbound({"type": "response.done"}) == [] and d.outbound({"type": "conversation.item.created"}) == []
    # text-only turns and tool calls outside a delegation round say nothing
    call = {"type": "response.output_item.done", "response_id": "r", "item": {"type": "function_call", "name": "n"}}
    assert d.outbound(call) == []
    assert d.outbound({"type": "response.output_item.done", "item": {"type": "message"}}) == []


def test_transcript_clock_uses_the_speech_span_of_the_item_and_never_goes_back():
    clock = [50.0]
    d = LiveDialect("s", "m", clock=lambda: clock[0])
    d.outbound({"type": "session.created", "session": {}})
    for item_id, (start, stop) in {"a": (1.0, 2.0), "b": (3.0, 4.0)}.items():
        clock[0] = 50.0 + start
        d.outbound({"type": "input_audio_buffer.speech_started"})
        clock[0] = 50.0 + stop
        d.outbound({"type": "input_audio_buffer.speech_stopped", "item_id": item_id})
    # the transcripts arrive late and in order: each keeps the span of its own speech
    spans = []
    for item_id, done in (("a", 5.0), ("b", 5.5)):
        clock[0] = 50.0 + done
        delta = d.outbound({"type": "conversation.item.input_audio_transcription.completed", "item_id": item_id, "transcript": "t"})[0]
        spans.append((delta["start_ms"], delta["end_ms"]))
    assert spans == [(1000, 2000), (3000, 4000)]
    # no speech seen for an item: now, and the end never precedes the start
    clock[0] = 50.0 + 6.0
    late = d.outbound({"type": "conversation.item.input_audio_transcription.completed", "item_id": "x", "transcript": "t"})[0]
    assert late["start_ms"] == late["end_ms"] == 6000
    # output deltas follow the clock and never go back
    clock[0] = 50.0 + 7.0
    first = d.outbound({"type": "response.output_audio_transcript.delta", "item_id": "o", "delta": "a"})[0]
    clock[0] = 50.0 + 6.0
    second = d.outbound({"type": "response.output_audio_transcript.delta", "item_id": "o", "delta": "b"})[0]
    assert first["start_ms"] == 7000 and second["start_ms"] == second["end_ms"] == 7000


def test_error_events_carry_client_event_id_and_no_fatal_words():
    d = LiveDialect("s", "m")
    [err] = d.outbound({"type": "error", "error": {"type": "llm_http_error", "code": "llm_http_error", "message": "Permission denied", "fatal": False, "event_id": "evt_9"}})
    assert err == {"type": "error", "error": {"type": "llm_http_error", "code": "llm_http_error", "message": "access denied", "client_event_id": "evt_9"}}
    [plain] = d.outbound({"type": "error", "error": {"type": "x", "code": "x", "message": "m", "fatal": False}})
    assert "client_event_id" not in plain["error"] and "fatal" not in plain["error"]


def test_session_closed_reasons_and_usage():
    clock = iter([100.0, 107.4]).__next__
    d = LiveDialect("s", "m", clock=clock)
    d.outbound({"type": "session.created", "session": {}})
    closed = d.closed_event("close_requested", None)
    assert closed["reason"] == "close_requested" and closed["usage"] == {"seconds": 7}
    expected = {"hangup": "remote_hangup", "remote_hangup": "remote_hangup", "max_duration": "expired",
                "idle_timeout": "connection_lost", "connect_timeout": "connection_lost", "session_closed": "connection_lost"}
    for reason, live in expected.items():
        assert LiveDialect("s", "m").closed_event(reason, None)["reason"] == live


def test_events_wait_for_session_started():
    d = LiveDialect("s", "m")
    sent: list[dict] = []

    class Call:
        def send_json(self, obj):
            sent.append(obj)

    d.emit_direct(Call(), {"type": "session.input_audio.muted", "client_event_id": "e1"})
    assert sent == []
    out = d.outbound({"type": "session.created", "session": {}})
    assert [e["type"] for e in out] == ["session.started", "session.input_audio.muted"]
    d.emit_direct(Call(), {"type": "session.input_audio.unmuted", "client_event_id": "e2"})
    assert [e["type"] for e in sent] == ["session.input_audio.unmuted"]


def _tool_round(d, rid="resp_1"):
    d.outbound({"type": "session.created", "session": {}})
    out = d.outbound({"type": "response.created", "response": {"id": rid}})
    out += d.outbound({"type": "response.output_item.added", "response_id": rid, "item": {"type": "function_call", "call_id": "c1", "name": "lookup"}})
    out += d.outbound({"type": "response.output_item.done", "response_id": rid, "item": {"id": "i1", "type": "function_call", "status": "completed", "call_id": "c1", "name": "lookup", "arguments": "{}"}})
    out += d.outbound({"type": "response.done", "response": {"id": rid, "status": "completed", "output": []}})
    return out


class _Session:
    def __init__(self):
        self.holds: list[bool] = []
        self._active_response = None

    def hold_auto_responses(self, on):
        self.holds.append(on)


def test_delegation_state_machine_tool_round_then_answer():
    d = LiveDialect("s", "m")
    session = _Session()
    d.attach(session)
    out = _tool_round(d)
    assert [e["type"] for e in out] == ["session.delegation.created", "response.event", "response.event"]
    created = out[0]
    assert created["delegation"] == {"id": d.deleg_id, "target": "responses"} and isinstance(created["offset_ms"], int)
    assert d.deleg_id.startswith("deleg_") and len(d.deleg_id) == len("deleg_") + 24
    assert out[1] == {"type": "response.event", "delegation_id": d.deleg_id, "event": {
        "type": "response.output_item.done",
        "item": {"id": "i1", "type": "function_call", "status": "completed", "call_id": "c1", "name": "lookup", "arguments": "{}"}}}
    assert out[2]["event"] == {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": []}}
    assert session.holds == [True] and d.deleg_id is not None
    first = d.deleg_id
    # the final answer: a message item with the text, then completed, and the delegation closes
    d.outbound({"type": "response.created", "response": {"id": "resp_2"}})
    final = d.outbound({"type": "response.done", "response": {"id": "resp_2", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "audio", "transcript": "Es ist sonnig."}]}]}})
    assert [e["event"]["type"] for e in final] == ["response.output_item.done", "response.completed"]
    assert all(e["delegation_id"] == first for e in final)
    assert final[0]["event"]["item"] == {"type": "message", "role": "assistant", "status": "completed",
                                         "content": [{"type": "output_text", "text": "Es ist sonnig."}]}
    assert d.deleg_id is None and session.holds == [True, False]


def test_delegation_failed_round_reports_the_scrubbed_error_and_closes():
    d = LiveDialect("s", "m")
    session = _Session()
    d.attach(session)
    d.outbound({"type": "session.created", "session": {}})
    d.outbound({"type": "response.created", "response": {"id": "r1"}})
    d.outbound({"type": "response.output_item.added", "response_id": "r1", "item": {"type": "function_call"}})
    d.outbound({"type": "error", "error": {"type": "llm_http_error", "code": "llm_http_error", "message": "invalid_api_key"}})
    [failed] = d.outbound({"type": "response.done", "response": {"id": "r1", "status": "failed", "output": []}})
    assert failed["event"] == {"type": "response.failed", "response": {"id": "r1", "status": "failed", "error": {"code": "llm_http_error", "message": "invalid_credential"}}}
    assert d.deleg_id is None and session.holds == [True, False]
    # without a recorded error
    d.outbound({"type": "response.created", "response": {"id": "r2"}})
    d.outbound({"type": "response.output_item.added", "response_id": "r2", "item": {"type": "function_call"}})
    [bare] = d.outbound({"type": "response.done", "response": {"id": "r2", "status": "failed", "output": []}})
    assert bare["event"]["response"]["error"] == {"code": "response_failed", "message": "the response failed"}


def test_delegation_cancelled_rounds_complete_and_text_only_turns_are_silent():
    d = LiveDialect("s", "m")
    d.attach(_Session())
    d.outbound({"type": "session.created", "session": {}})
    # a text-only turn: no delegation events at all
    d.outbound({"type": "response.created", "response": {"id": "t1"}})
    assert d.outbound({"type": "response.done", "response": {"id": "t1", "status": "completed", "output": []}}) == []
    # cut before any call: completed with nothing, delegation closed (b)
    d.outbound({"type": "response.created", "response": {"id": "r1"}})
    d.outbound({"type": "response.output_item.added", "response_id": "r1", "item": {"type": "function_call"}})
    [only] = d.outbound({"type": "response.done", "response": {"id": "r1", "status": "cancelled", "output": []}})
    assert only["event"]["type"] == "response.completed" and d.deleg_id is None
    # cut with its calls out (a): completed, the delegation stays open
    out = _tool_round_cancelled(d)
    assert [e["event"]["type"] for e in out if e["type"] == "response.event"] == ["response.output_item.done", "response.completed"]
    assert d.deleg_id is not None
    assert not any(e["type"] == "response.event" and e["event"]["type"] == "response.cancelled" for e in out)


def _tool_round_cancelled(d):
    out = d.outbound({"type": "response.created", "response": {"id": "r9"}})
    out += d.outbound({"type": "response.output_item.added", "response_id": "r9", "item": {"type": "function_call"}})
    out += d.outbound({"type": "response.output_item.done", "response_id": "r9", "item": {"type": "function_call", "call_id": "c", "name": "n", "arguments": ""}})
    out += d.outbound({"type": "response.done", "response": {"id": "r9", "status": "cancelled", "output": []}})
    return out


def test_delegation_expires_after_120s_of_quiet_only_when_nothing_runs():
    clock = [1000.0]
    d = LiveDialect("s", "m", clock=lambda: clock[0])
    session = _Session()
    d.attach(session)
    _tool_round(d)
    assert d.deleg_id is not None
    session._active_response = object()
    d.tick(1000.0 + 500)
    assert d.deleg_id is not None
    session._active_response = None
    d.tick(1000.0 + 119)
    assert d.deleg_id is not None
    d.tick(1000.0 + 121)
    assert d.deleg_id is None and session.holds == [True, False]


def test_allowed_server_events_filter():
    d = LiveDialect("s", "m", allowed_server=frozenset({"input_audio_buffer.speech_started"}))
    assert d.outbound({"type": "input_audio_buffer.speech_started"})
    assert not d.outbound({"type": "input_audio_buffer.speech_stopped"})
    assert d.outbound({"type": "error", "error": {}})  # errors always get through


# --------------------------------------------------------------------- the call


async def test_live_session_with_transcripts_and_a_delegated_tool_round_trip(tmp_path):
    llm = FakeLLM(script=[
        {"tool_calls": [{"id": "call_1", "name": "lookup", "arguments": json.dumps({"q": "wetter"})}]},
        {"text": "Es ist sonnig."},
    ])
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(tone_ms=300)
    async with api_client(app) as client:
        body = await _live(
            client, peer,
            {"instructions": "Nutze lookup.", "delegation": {"type": "responses", "responses": {"tools": [TOOL]}}},
        )
        assert body["session"]["id"].startswith("sess_live_") and body["transport"]["type"] == "webrtc"
        try:
            started = await peer.wait_for("session.started")
            assert started["session"]["id"] == body["session"]["id"]
            assert started["session"]["instructions"] == "Nutze lookup.\n\n" + BRIDGE
            assert peer.types()[0] == "session.started" and "session.created" not in peer.types()
            await peer.wait_for("session.input_transcript.done")
            assert peer.of_type("session.input_transcript.delta")[0]["delta"]
            event = await peer.wait_for("response.event")
            item = event["event"]["item"]
            assert item["type"] == "function_call" and item["name"] == "lookup"
            assert json.loads(item["arguments"]) == {"q": "wetter"}
            peer.send({"type": "response.item.create", "item": {"type": "function_call_output", "call_id": item["call_id"], "output": "sonnig"}})
            peer.send({"type": "response.create"})
            done = await peer.wait_for("session.output_transcript.done", timeout=10)
            assert done["transcript"] == "Es ist sonnig."
            assert peer.of_type("session.output_transcript.delta")
            await peer.wait_for("output_audio_buffer.stopped", timeout=10)
            # nothing of the Realtime dialect leaks through
            assert not any(t.startswith(("response.created", "response.done", "conversation.", "response.output_audio")) for t in peer.types())
            assert llm.calls[1]["messages"][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "sonnig"}
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_commentary_is_relayed_by_the_model_not_spoken_verbatim(tmp_path):
    llm, tts = FakeLLM(script=[{"text": "Der Build läuft noch."}]), FakeTTS()
    app, _ = make_app(tmp_path, llm=llm, tts=tts)
    peer = Peer(tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await peer.wait_for("session.started")
            peer.send({"type": "session.commentary.append", "event_id": "evt_c", "content": "Einen Moment bitte.", "delegation_id": None})
            appended = await peer.wait_for("session.commentary.appended")
            assert appended["client_event_id"] == "evt_c" and isinstance(appended["start_ms"], int) and "end_ms" in appended
            done = await peer.wait_for("session.output_transcript.done", timeout=8)
            # what is spoken is the model's text, not the note
            assert done["transcript"] == "Der Build läuft noch."
            await peer.wait_for("output_audio_buffer.stopped", timeout=8)
            assert tts.calls[0]["text"].startswith("Der Build")
            assert len(llm.calls) == 1
            note = llm.calls[0]["messages"][-1]
            assert note["role"] == "user" and note["content"].endswith("Einen Moment bitte.")
            assert note["content"].startswith("[Relay this to the user now")
            assert peer.loud_frames > 3 and peer.of_type("error") == []
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_instructions_and_thinking_append_add_context_without_a_response(tmp_path):
    llm = FakeLLM()
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await peer.wait_for("session.started")
            peer.send({"type": "session.instructions.append", "content": "Sprich leise.", "delegation_id": None})
            peer.send({"type": "session.thinking.append", "content": "Der Nutzer ist müde.", "delegation_id": None})
            await peer.wait_for("session.instructions.appended")
            await peer.wait_for("session.thinking.appended")
            await wait_until(lambda: len([i for i in _only_session(app)._conversation if i.get("role") == "system"]) == 2)
            assert llm.calls == [] and not any(t.startswith("response") for t in peer.types())
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_input_history_and_negotiated_channel(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=9, tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer, {"input": ["Früher habe ich nach dem Wetter gefragt."]}, dcid=9)
        try:
            await peer.wait_for("session.started")
            texts = [i["content"][0]["text"] for i in _only_session(app)._conversation]
            assert texts == ["Früher habe ich nach dem Wetter gefragt."]
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_session_close_says_goodbye_and_ends_the_call(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(tone_ms=0)
    async with api_client(app) as client:
        body = await _live(client, peer)
        await peer.wait_for("session.started")
        peer.send({"type": "session.close"})
        closed = await peer.wait_for("session.closed", timeout=5)
        assert closed["reason"] == "close_requested"
        assert closed["session"]["id"] == body["session"]["id"]
        assert isinstance(closed["usage"]["seconds"], int) and closed["usage"]["seconds"] >= 0
        await wait_until(lambda: len(app.state.webrtc_calls) == 0)
        await wait_until(lambda: not app.state.sessions)
    await peer.close()


async def test_client_events_the_session_does_not_allow_are_refused(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(tone_ms=0)
    session = {"client": {"data_channel": {"allowed_client_events": ["session.close"]}}}
    async with api_client(app) as client:
        await _live(client, peer, session)
        try:
            await peer.wait_for("session.started")
            peer.send({"type": "session.instructions.append", "content": "x"})
            err = await peer.wait_for("error")
            assert err["error"]["code"] == "event_not_allowed"
            peer.send({"type": "session.close"})
            await peer.wait_for("session.closed", timeout=5)
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_session_start_mute_and_unknown_events(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await peer.wait_for("session.started")
            call = next(iter(app.state.webrtc_calls._calls.values()))
            peer.send({"type": "session.start"})
            assert (await peer.wait_for("error", count=1))["error"]["code"] == "not_supported"
            peer.send({"type": "session.input_audio.mute", "event_id": "m1"})
            await wait_until(lambda: call.muted)
            assert (await peer.wait_for("session.input_audio.muted"))["client_event_id"] == "m1"
            peer.send({"type": "session.input_audio.unmute", "event_id": "m2"})
            await wait_until(lambda: not call.muted)
            assert (await peer.wait_for("session.input_audio.unmuted"))["client_event_id"] == "m2"
            peer.send({"type": "bogus.event", "event_id": "b1"})
            await peer.wait_for("error", count=2)
            unknown = peer.of_type("error")[1]["error"]
            assert unknown["code"] == "unknown_event_type" and unknown["client_event_id"] == "b1"
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_live_request_validation(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        post = lambda body, token="rtc-token": client.post("/v1/live/sessions", json=body, headers=auth(token))  # noqa: E731
        assert (await post({"session": {}, "transport": {"type": "websocket", "sdp": "v=0"}})).status_code == 400
        assert (await post({"session": {}, "transport": {"type": "webrtc", "sdp": "nope"}})).json()["error"]["code"] == "invalid_sdp"
        assert (await post({"transport": {"type": "webrtc", "sdp": "v=0\r\n"}})).status_code == 400
        assert (await post({"session": {"model": "profile:nope"}, "transport": {"type": "webrtc", "sdp": "v=0\r\n"}})).status_code == 404
        assert (await post({}, "wrong")).status_code == 401
        big = await client.post("/v1/live/sessions", content=b"{" + b" " * 300_000 + b"}", headers=auth())
        assert big.status_code == 413
        assert not app.state.sessions


def test_malformed_event_filters_are_refused_never_fail_open():
    import pytest

    for bad in ("none", 5, {"a": 1}, [1, 2], ["x"] * 257):
        for key in ("allowed_client_events", "allowed_server_events"):
            with pytest.raises(ValueError):
                parse_options({"client": {"data_channel": {key: bad}}})
    for bad_client in ("x", ["a"]):
        with pytest.raises(ValueError):
            parse_options({"client": bad_client})
    with pytest.raises(ValueError):
        parse_options({"client": {"data_channel": "x"}})
    assert parse_options({"client": {"data_channel": {"allowed_client_events": "all"}}})["allowed_client"] is None
    assert parse_options({})["allowed_server"] is None


async def test_live_request_with_a_bad_filter_is_a_400(tmp_path):
    app, _ = make_app(tmp_path)
    async with api_client(app) as client:
        body = {
            "session": {"client": {"data_channel": {"allowed_client_events": "nothing"}}},
            "transport": {"type": "webrtc", "sdp": "v=0\r\n"},
        }
        r = await client.post("/v1/live/sessions", json=body, headers=auth())
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_session"
        assert not app.state.sessions and len(app.state.webrtc_calls) == 0

"""What the OpenCode mobile app really sends, end to end: its Realtime session
(through the broker: multipart without part content types), its mid-call
session.update, the WebSocket fallback and its tool round trips. The fixtures
hold the payloads as the broker forwards them."""

import asyncio
import json
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from fake_backends import FakeLLM, FakeSTT, FakeTTS, make_backends
from realtimevoice.webrtc import MAX_TOOL_OUTPUT_CHARS
from webrtc_peer import Peer, api_client, auth, make_app, post_call, wait_until

FIXTURES = Path(__file__).parent / "fixtures"
REALTIME = json.loads((FIXTURES / "app_realtime_session.json").read_text())
LIVE = json.loads((FIXTURES / "app_live_session.json").read_text())
WARNING = "semantic_vad_mapped_to_server_vad"


async def _call(client, peer: Peer, session=None, query="?dcid=4"):
    response = await post_call(client, await peer.offer(), session, query=query)
    assert response.status_code == 201, response.text
    await peer.accept(response.text)
    return response


async def _settle(seconds: float = 0.3) -> None:
    await asyncio.sleep(seconds)


# ------------------------------------------------------------------ Realtime


async def test_realtime_contract_from_the_broker(tmp_path):
    # one call carries the whole contract: the session, a tool call, the busy code
    call = {"id": "call_1", "name": "open_session", "arguments": '{"id":"s1"}'}
    llm = FakeLLM(script=[{"text": "Let me open it.", "tool_calls": [call]}])
    tts = FakeTTS(chunks=30)
    app, _ = make_app(tmp_path, llm=llm, tts=tts)
    peer = Peer(dcid=4, tone_ms=200)
    async with api_client(app) as client:
        await _call(client, peer, REALTIME)
        try:
            created = (await peer.wait_for("session.created"))["session"]
            assert created["instructions"] == "FRONT"
            td = created["audio"]["input"]["turn_detection"]
            assert td["type"] == "server_vad" and td["silence_duration_ms"] == 800
            assert td["create_response"] is True and td["interrupt_response"] is True
            assert WARNING in created["x_realtimevoice"]["warnings"]
            # the set's voice and language, not the app's
            assert created["language"] == "de" and created["voice"] != "marin"
            done = await peer.wait_for("response.function_call_arguments.done", timeout=12)
            assert (done["call_id"], done["name"], done["arguments"]) == ("call_1", "open_session", '{"id":"s1"}')
            tools = llm.calls[0]["tools"]
            assert [t["function"]["name"] for t in tools] == ["list_sessions", "open_session"]
            assert "strict" not in json.dumps(tools)
            assert all(t["function"]["parameters"]["additionalProperties"] is False for t in tools)
            await wait_until(lambda: tts.calls)
            assert tts.calls[0]["language"] == "de" and tts.calls[0]["voice"] != "marin"
            assert peer.of_type("error") == []
            # the filler is still being spoken: the response is active
            peer.send({"type": "response.create", "event_id": "evt_busy"})
            err = (await peer.wait_for("error"))["error"]
            assert err["code"] == err["type"] == "conversation_already_has_active_response"
            assert err["event_id"] == "evt_busy"
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_the_apps_mid_call_session_update_is_applied(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=4, tone_ms=0)
    async with api_client(app) as client:
        await _call(client, peer, REALTIME)
        try:
            created = (await peer.wait_for("session.created"))["session"]
            peer.send({"type": "session.update", "session": {**REALTIME, "instructions": "NEW FRONT"}})
            updated = (await peer.wait_for("session.updated"))["session"]
            assert updated["instructions"] == "NEW FRONT"
            assert updated["voice"] == created["voice"]
            assert updated["audio"]["input"]["turn_detection"]["silence_duration_ms"] == 800
            # a second identical update: the repeated voice is not a change
            peer.send({"type": "session.update", "session": {**REALTIME, "instructions": "NEWER"}})
            await peer.wait_for("session.updated", count=2)
            await _settle()
            assert peer.of_type("error") == []
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


async def test_a_different_voice_in_an_update_is_the_harmless_voice_frozen_error(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=4, tone_ms=0)
    async with api_client(app) as client:
        await _call(client, peer, REALTIME)
        try:
            await peer.wait_for("session.created")
            other = {"audio": {"output": {"voice": "cedar"}}}
            peer.send({"type": "session.update", "session": other})
            err = await peer.wait_for("error")
            assert err["error"]["code"] == "voice_frozen"
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()


def _token(tc, session):
    r = tc.post("/v1/realtime/client_secrets", json={"session": session}, headers=auth())
    assert r.status_code == 200, r.text
    return r.json()["value"]


def _subprotocols(token):
    return ["rtv.bearer", f"rtv.bearer.{token}"]


def test_websocket_fallback_with_an_ephemeral_token(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as tc:
        token = _token(tc, REALTIME)
        with tc.websocket_connect("/v1/realtime?model=gpt-realtime-2.1", subprotocols=_subprotocols(token)) as ws:
            created = ws.receive_json()["session"]
            assert created["instructions"] == "FRONT"
            td = created["audio"]["input"]["turn_detection"]
            assert td["type"] == "server_vad" and td["silence_duration_ms"] == 800
            assert WARNING in created["x_realtimevoice"]["warnings"]
            ws.send_json({"type": "session.update", "session": {**REALTIME, "instructions": "NEW FRONT"}})
            updated = ws.receive_json()
            assert updated["type"] == "session.updated" and updated["session"]["instructions"] == "NEW FRONT"
            # the next error is ours, so the update raised none
            ws.send_json({"type": "bogus.event"})
            assert ws.receive_json()["error"]["code"] == "unknown_event_type"


def test_busy_code_is_the_apps_only_on_the_ephemeral_websocket(tmp_path):
    # the LLM never answers: the first response stays active (an unpaced
    # WebSocket would finish a short one before the second create arrives)
    app, _ = make_app(tmp_path, llm=FakeLLM(gate=asyncio.Event()))
    busy = {"type": "response.create"}

    def busy_code(ws):
        ws.send_json(busy)
        ws.send_json(busy)
        for _ in range(40):
            event = ws.receive_json()
            if event["type"] == "error":
                return event["error"]
        raise AssertionError("no error event")

    with TestClient(app) as tc:
        token = _token(tc, {"model": ""})
        with tc.websocket_connect("/v1/realtime?model=", subprotocols=_subprotocols(token)) as ws:
            ws.receive_json()
            error = busy_code(ws)
            assert error["code"] == error["type"] == "conversation_already_has_active_response"
        # the instance-token WebSocket keeps its behaviour
        with tc.websocket_connect("/v1/realtime?model=", subprotocols=_subprotocols("rtc-token")) as ws:
            ws.receive_json()
            assert busy_code(ws)["code"] == "already_active_response"


# --------------------------------------------------------------------- tools


async def test_a_huge_tool_output_is_capped_before_the_model_sees_it(tmp_path):
    llm = FakeLLM()
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(dcid=4, tone_ms=0)
    async with api_client(app) as client:
        await _call(client, peer, REALTIME)
        try:
            await peer.wait_for("session.created")
            peer.send({"type": "conversation.item.create", "item": {
                "type": "function_call", "call_id": "c1", "name": "list_sessions", "arguments": "{}"}})
            peer.send({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": "c1", "output": "x" * 50_000}})
            peer.send({"type": "response.create"})
            await wait_until(lambda: llm.calls)
            tool = next(m for m in llm.calls[0]["messages"] if m["role"] == "tool")
            assert tool["content"].startswith("x" * MAX_TOOL_OUTPUT_CHARS)
            assert tool["content"].endswith("\n[output truncated: 38000 more characters]")
            assert len(tool["content"]) < 12_100
        finally:
            await app.state.webrtc_calls.close_all()
            await peer.close()



# ------------------------------------------------------------- session hooks


async def test_request_continuation_answers_now_when_idle(make_session):
    session, driver = make_session()
    try:
        session.request_continuation()
        done = await driver.wait_for("response.done")
        assert done["response"]["status"] == "completed" and driver.of_type("error") == []
    finally:
        await driver.stop()


async def test_request_continuation_waits_for_the_active_response_without_an_error(make_session):
    llm = FakeLLM(gate=asyncio.Event())
    session, driver = make_session(backends=make_backends(FakeSTT(), llm, FakeTTS()))
    try:
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.created")
        session.request_continuation()
        assert session._continuation_pending
        llm.gate.set()
        await driver.wait_next("response.done", 1)
        assert not session._continuation_pending and driver.count("response.created") == 2
        assert driver.of_type("error") == []
    finally:
        await driver.stop()


async def test_a_continuation_goes_before_a_queued_auto_response(make_session):
    llm = FakeLLM(gate=asyncio.Event())
    session, driver = make_session(backends=make_backends(FakeSTT(), llm, FakeTTS()))
    sources: list[str] = []
    original = session._request_response

    def spy(req, *, source="client", **kwargs):
        sources.append(source)
        return original(req, source=source, **kwargs)

    session._request_response = spy
    try:
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.created")
        session._auto_queued_epoch = session._turn_epoch
        session.request_continuation()
        llm.gate.set()
        await driver.wait_next("response.done", 1)
        await asyncio.sleep(0.1)
        # the continuation came first and answered the queued turn: no third response
        assert sources == ["client", "client"] and driver.count("response.created") == 2
        assert session._auto_queued_epoch is None
    finally:
        await driver.stop()


async def test_a_continuation_is_remembered_after_a_cancelled_response_too(make_session):
    llm = FakeLLM(gate=asyncio.Event())
    session, driver = make_session(backends=make_backends(FakeSTT(), llm, FakeTTS()))
    try:
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.created")
        session.request_continuation()
        session.handle_event({"type": "response.cancel"})
        await driver.wait_for("response.done")
        llm.gate.set()
        await driver.wait_next("response.done", 1)
        assert [e["response"]["status"] for e in driver.of_type("response.done")] == ["cancelled", "completed"]
    finally:
        await driver.stop()


async def test_hold_keeps_auto_responses_queued_even_when_idle_and_flushes_on_release(make_session):
    session, driver = make_session()
    try:
        session.hold_auto_responses(True)
        session._request_response({}, source="auto", turn_epoch=session._turn_epoch)
        await asyncio.sleep(0.05)
        assert driver.count("response.created") == 0 and session._auto_queued_epoch == session._turn_epoch
        session.hold_auto_responses(False)
        await driver.wait_for("response.done")
        assert session._auto_queued_epoch is None
    finally:
        await driver.stop()


async def test_hold_keeps_the_queue_across_a_cancelled_response(make_session):
    llm = FakeLLM(gate=asyncio.Event())
    session, driver = make_session(backends=make_backends(FakeSTT(), llm, FakeTTS()))
    try:
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.created")
        session.hold_auto_responses(True)
        session._request_response({}, source="auto", turn_epoch=session._turn_epoch)
        session.handle_event({"type": "response.cancel"})
        await driver.wait_for("response.done")
        await asyncio.sleep(0.05)
        assert session._auto_queued_epoch == session._turn_epoch and driver.count("response.created") == 1
        llm.gate.set()
        session.hold_auto_responses(False)
        await driver.wait_next("response.done", 1)
        assert driver.of_type("response.done")[-1]["response"]["status"] == "completed"
    finally:
        await driver.stop()


async def test_an_explicit_response_create_is_not_held(make_session):
    session, driver = make_session()
    try:
        session.hold_auto_responses(True)
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.done")
    finally:
        await driver.stop()


async def test_a_client_truncate_after_ours_only_shortens(make_session):
    session, driver = make_session()
    try:
        session.handle_event({"type": "response.create"})
        done = await driver.wait_for("response.done")
        item = done["response"]["output"][0]
        stored = session._items_by_id[item["id"]]
        stored["truncated_audio_ms"] = 500
        session.handle_event({"type": "conversation.item.truncate", "item_id": item["id"], "content_index": 0, "audio_end_ms": 900})
        assert stored["truncated_audio_ms"] == 500
        session.handle_event({"type": "conversation.item.truncate", "item_id": item["id"], "content_index": 0, "audio_end_ms": 200})
        assert stored["truncated_audio_ms"] == 200
    finally:
        await driver.stop()


# ---------------------------------------------------------------------- Live

DELEGATE_ID = re.compile(r"deleg_[0-9a-f]{24}")
LIST_SESSIONS = {"id": "call_1", "name": "list_sessions", "arguments": "{}"}


async def _live(client, peer: Peer, session=None):
    body = {"session": session or LIVE, "transport": {"type": "webrtc", "sdp": await peer.offer(), "dcid": 4}}
    response = await client.post("/v1/live/sessions", json=body, headers=auth())
    assert response.status_code == 201, response.text
    await peer.accept(response.json()["transport"]["sdp"])
    return response.json()


def _only_session(app):
    return next(iter(app.state.sessions.values()))


def _inner(peer: Peer, kind: str) -> list[dict]:
    return [e for e in peer.of_type("response.event") if e["event"]["type"] == kind]


async def _wait_inner(peer: Peer, kind: str, count: int = 1, timeout: float = 12.0) -> dict:
    await wait_until(lambda: len(_inner(peer, kind)) >= count, timeout)
    return _inner(peer, kind)[count - 1]


async def _teardown(app, peer: Peer) -> None:
    await app.state.webrtc_calls.close_all()
    await peer.close()


async def test_live_input_developer_item_becomes_a_system_item(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=4, tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer, {**LIVE, "input": [{"role": "developer", "content": "Be brief."}]})
        try:
            await peer.wait_for("session.started")
            [item] = _only_session(app)._conversation
            assert item["role"] == "system" and item["content"][0]["text"] == "Be brief."
        finally:
            await _teardown(app, peer)


async def test_live_tool_round_trip_through_the_delegation(tmp_path):
    llm = FakeLLM(script=[
        {"text": "Let me check.", "tool_calls": [LIST_SESSIONS]},
        {"text": "You have two sessions."},
    ])
    app, _ = make_app(tmp_path, llm=llm, tts=FakeTTS(chunks=6))
    peer = Peer(dcid=4, tone_ms=200)
    async with api_client(app) as client:
        before = time.time()
        body = await _live(client, peer)
        try:
            # the contract of the start: session.started first, the composed prompt, the tools
            assert body["session"]["id"].startswith("sess_live_")
            started = await peer.wait_for("session.started")
            assert peer.events[0] is started
            assert started["session"]["expires_at"] > before and isinstance(started["session"]["expires_at"], float)
            assert started["session"]["model"] == "gpt-live-1.1"
            created = await peer.wait_for("session.delegation.created", timeout=12)
            system = llm.calls[0]["messages"][0]["content"]
            assert system.index("FRONT") < system.index("# Acting for the user") < system.index("DELEGATE screen=S1")
            assert started["session"]["instructions"] == system
            assert [t["function"]["name"] for t in llm.calls[0]["tools"]] == ["list_sessions", "open_session"]
            assert "strict" not in json.dumps(llm.calls[0]["tools"])
            delegation = created["delegation"]
            assert DELEGATE_ID.fullmatch(delegation["id"]) and delegation["target"] == "responses"
            assert isinstance(created["offset_ms"], int)
            call = await _wait_inner(peer, "response.output_item.done")
            item = call["event"]["item"]
            assert (item["type"], item["call_id"], item["name"], item["arguments"]) == ("function_call", "call_1", "list_sessions", "{}")
            # the filler plays; the phone answers at once, as the app does
            await wait_until(lambda: peer.loud_frames > 3)
            assert peer.max_rms > 300 and not peer.of_type("output_audio_buffer.stopped")
            peer.send({"type": "response.item.create", "event_id": "e1", "item": {
                "type": "function_call_output", "call_id": "call_1", "output": "two sessions"}})
            peer.send({"type": "response.create", "event_id": "e2"})
            await _wait_inner(peer, "response.completed", 2)
            await peer.wait_for("output_audio_buffer.stopped", count=2, timeout=12)
            kinds = [e["event"]["type"] for e in peer.of_type("response.event")]
            assert kinds == ["response.output_item.done", "response.completed", "response.output_item.done", "response.completed"]
            message = _inner(peer, "response.output_item.done")[1]["event"]["item"]
            assert message["type"] == "message" and message["content"] == [{"type": "output_text", "text": "You have two sessions."}]
            assert {e["delegation_id"] for e in peer.of_type("response.event")} == {delegation["id"]}
            assert [e["event"]["response"]["status"] for e in _inner(peer, "response.completed")] == ["completed", "completed"]
            assert peer.of_type("error") == []
            assert llm.calls[1]["messages"][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "two sessions"}
            assert next(iter(app.state.webrtc_calls._calls.values())).live.deleg_id is None
        finally:
            await _teardown(app, peer)


async def test_live_user_speech_during_an_open_delegation_is_held(tmp_path):
    llm = FakeLLM(script=[{"tool_calls": [LIST_SESSIONS]}, {"text": "Two sessions."}])
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(dcid=4, tone_ms=200)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await _wait_inner(peer, "response.completed")
            session = _only_session(app)
            peer.tone.burst(200)
            await peer.wait_for("session.input_transcript.delta", count=2, timeout=8)
            await asyncio.sleep(0.25)
            # the transcript flowed; the answer waits for the phone
            assert len(llm.calls) == 1 and session._active_response is None
            assert session._auto_queued_epoch is not None
            peer.send({"type": "response.item.create", "item": {"type": "function_call_output", "call_id": "call_1", "output": "ok"}})
            peer.send({"type": "response.create"})
            await _wait_inner(peer, "response.completed", 2)
            # the continuation already holds the held turn after the tool result: one answer
            await peer.wait_for("output_audio_buffer.stopped", timeout=12)
            await asyncio.sleep(0.4)
            assert len(llm.calls) == 2 and session._auto_queued_epoch is None
            users = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "user"]
            assert len(users) == 2 and users[0] == users[1]  # both turns, FakeSTT says the same words
            kinds = [m["role"] for m in llm.calls[1]["messages"] if m["role"] != "system"]
            assert kinds == ["user", "assistant", "tool", "user"]
            assert len(peer.of_type("output_audio_buffer.stopped")) == 1 and peer.of_type("error") == []
        finally:
            await _teardown(app, peer)


async def test_live_barge_in_during_the_final_answer_completes_and_the_held_turn_is_answered(tmp_path):
    llm = FakeLLM(script=[{"tool_calls": [LIST_SESSIONS]}, {"text": "A long answer."}, {"text": "Reply to the interruption."}])
    tts = FakeTTS(chunks=40)
    app, _ = make_app(tmp_path, llm=llm, tts=tts)
    peer = Peer(dcid=4, tone_ms=200)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await _wait_inner(peer, "response.completed")
            peer.send({"type": "response.item.create", "item": {"type": "function_call_output", "call_id": "call_1", "output": "ok"}})
            peer.send({"type": "response.create"})
            await peer.wait_for("output_audio_buffer.started", timeout=8)
            await wait_until(lambda: peer.loud_frames > 5)
            tts.chunks = 2  # the reply to the interruption is short
            peer.tone.burst(600)
            await peer.wait_for("output_audio_buffer.cleared", timeout=6)
            await _wait_inner(peer, "response.completed", 2)
            assert not _inner(peer, "response.cancelled") and not _inner(peer, "response.failed")
            assert _inner(peer, "response.completed")[1]["event"]["response"]["status"] == "completed"
            await wait_until(lambda: len(llm.calls) == 3, 8)
            # the cut answer was cleared, not stopped: the reply to the interruption is the one that plays out
            await peer.wait_for("output_audio_buffer.stopped", timeout=12)
            assert peer.of_type("error") == []
        finally:
            await _teardown(app, peer)


async def test_live_delegate_only_update_keeps_the_front_prompt(tmp_path):
    llm = FakeLLM()
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(dcid=4, tone_ms=0)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await peer.wait_for("session.started")
            peer.send({"type": "session.update", "event_id": "u1", "session": {
                "delegation": {"type": "responses", "responses": {"instructions": "screen=S2"}}}})
            await peer.wait_for("session.updated")
            peer.send({"type": "response.create"})
            await wait_until(lambda: llm.calls)
            system = llm.calls[0]["messages"][0]["content"]
            assert "FRONT" in system and "screen=S2" in system and "screen=S1" not in system
            assert "# Acting for the user" in system
            # the tools stay when the update names none
            assert len(llm.calls[0]["tools"]) == 2 and peer.of_type("error") == []
        finally:
            await _teardown(app, peer)


async def test_live_text_only_turns_have_no_delegation_events_and_the_clocks_and_close_hold(tmp_path):
    app, _ = make_app(tmp_path)
    peer = Peer(dcid=4, tone_ms=200)
    arrival: dict[str, float] = {}

    def on_message(message):
        if json.loads(message).get("type") == "session.closed":
            arrival["closed"] = time.monotonic()

    peer.channel.on("message", on_message)
    peer.channel.on("close", lambda: arrival.setdefault("channel", time.monotonic()))
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            await peer.wait_for("output_audio_buffer.stopped", timeout=12)
            assert not peer.of_type("session.delegation.created") and not peer.of_type("response.event")
            for kind in ("session.input_transcript.delta", "session.output_transcript.delta"):
                deltas = peer.of_type(kind)
                assert deltas, kind
                for d in deltas:
                    assert isinstance(d["start_ms"], int) and isinstance(d["end_ms"], int) and d["start_ms"] <= d["end_ms"]
                assert [d["start_ms"] for d in deltas] == sorted(d["start_ms"] for d in deltas)
                assert [d["end_ms"] for d in deltas] == sorted(d["end_ms"] for d in deltas)
            sent = time.monotonic()
            peer.send({"type": "session.close", "event_id": "bye"})
            closed = await peer.wait_for("session.closed", timeout=5)
            assert closed["reason"] == "close_requested" and isinstance(closed["usage"]["seconds"], int)
            assert arrival["closed"] - sent < 0.6
            await wait_until(lambda: len(app.state.webrtc_calls) == 0)
            await _settle(0.15)
            assert "channel" not in arrival or arrival["closed"] < arrival["channel"]
        finally:
            await _teardown(app, peer)

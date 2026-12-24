"""Review fixes for the Live delegation: an answer given once, the app's
progress line, LLM errors, the 120 s expiry, and a continuation asked for while
a voice route is pending."""

import asyncio
from types import SimpleNamespace

from fake_backends import FakeLLM, FakeSTT, FakeTTS, make_backends
from realtimevoice.config import Settings
from realtimevoice.live import COMMENTARY_PREFIX, LiveDialect
from test_app_contract import LIST_SESSIONS, _live, _teardown, _wait_inner
from webrtc_peer import Peer, api_client, make_app, wait_until


# ------------------------------------------------------- a held turn, once


async def test_a_response_that_takes_the_slot_absorbs_the_queued_auto_turn(make_session):
    session, driver = make_session()
    try:
        session._auto_queued_epoch = session._turn_epoch
        session.handle_event({"type": "response.create"})
        await driver.wait_for("response.done")
        await asyncio.sleep(0.1)
        assert session._auto_queued_epoch is None and driver.count("response.created") == 1
    finally:
        await driver.stop()


async def test_auto_static_and_tool_less_responses_do_not_absorb_the_queued_turn(make_session):
    session, driver = make_session()
    try:
        session.hold_auto_responses(True)
        session._auto_queued_epoch = session._turn_epoch
        session.speak("Hallo.")
        await driver.wait_for("response.done")
        assert session._auto_queued_epoch is not None
        session.handle_event({"type": "response.create", "response": {"tools": []}})
        await driver.wait_next("response.done", 1)
        assert session._auto_queued_epoch is not None
        session._request_response({}, source="auto", turn_epoch=session._turn_epoch)
        assert session._auto_queued_epoch is not None and driver.count("response.created") == 2
    finally:
        await driver.stop()


async def test_response_create_with_empty_tools_sends_no_tools_to_the_llm(make_session):
    llm = FakeLLM()
    session, driver = make_session(backends=make_backends(FakeSTT(), llm, FakeTTS()))
    try:
        session.handle_event({"type": "session.update", "session": {"tools": [
            {"type": "function", "name": "t", "parameters": {"type": "object", "properties": {}}}]}})
        session.handle_event({"type": "response.create", "response": {"tools": []}})
        await driver.wait_for("response.done")
        session.handle_event({"type": "response.create"})
        await driver.wait_next("response.done", 1)
        assert llm.calls[0]["tools"] is None and len(llm.calls[1]["tools"]) == 1
    finally:
        await driver.stop()


# ------------------------------------------------- the app's progress line


class _Session:
    def __init__(self):
        self.holds: list[bool] = []
        self.items: list[dict] = []
        self.side = 0
        self.continuations = 0
        self.errors: list[dict] = []
        self._active_response = None
        self._continuation_pending = False

    def hold_auto_responses(self, on):
        self.holds.append(on)

    def handle_event(self, event):
        self.items.append(event)

    def request_continuation(self):
        self.continuations += 1

    def request_side_response(self):
        self.side += 1
        self._active_response = SimpleNamespace(id="resp_side")
        return True

    def _emit_error(self, message, **kwargs):
        self.errors.append(kwargs)


class _Call:
    def __init__(self, session):
        self.session = session
        self.sent: list[dict] = []
        self.muted = False

    def send_json(self, obj):
        self.sent.append(obj)


def _open(clock=None):
    d = LiveDialect("s", "m", clock=clock or (lambda: 1000.0))
    session = _Session()
    d.attach(session)
    d.outbound({"type": "session.created", "session": {}})
    d.outbound({"type": "response.created", "response": {"id": "r1"}})
    d.outbound({"type": "response.output_item.added", "response_id": "r1", "item": {"type": "function_call"}})
    return d, session, _Call(session)


def _commentary(d, call, **extra):
    d.inbound(call, {"type": "session.commentary.append", "event_id": "c1", "content": "Still working.", **extra})


def test_commentary_with_a_stale_delegation_id_is_dropped_but_acknowledged():
    d, session, call = _open()
    _commentary(d, call, delegation_id="deleg_old")
    assert session.items == [] and session.side == 0 and session.continuations == 0
    assert [e["type"] for e in call.sent] == ["session.commentary.appended"]
    assert call.sent[0]["client_event_id"] == "c1"
    # with no delegation open any named delegation is stale too
    d2 = LiveDialect("s", "m")
    session2 = _Session()
    d2.attach(session2)
    d2.outbound({"type": "session.created", "session": {}})
    call2 = _Call(session2)
    _commentary(d2, call2, delegation_id="deleg_gone")
    assert session2.items == [] and session2.continuations == 0 and call2.sent[0]["client_event_id"] == "c1"


def test_commentary_while_a_round_is_active_or_a_continuation_is_pending_is_dropped():
    d, session, call = _open()
    session._active_response = object()
    _commentary(d, call, delegation_id=d.deleg_id)
    session._active_response = None
    session._continuation_pending = True
    _commentary(d, call, delegation_id=d.deleg_id)
    assert session.items == [] and session.side == 0
    assert [e["type"] for e in call.sent] == ["session.commentary.appended"] * 2


def test_commentary_while_tools_run_is_a_side_response_outside_the_rounds():
    d, session, call = _open()
    d.outbound({"type": "response.output_item.done", "response_id": "r1", "item": {"id": "i", "type": "function_call", "call_id": "c", "name": "n", "arguments": ""}})
    d.outbound({"type": "response.done", "response": {"id": "r1", "status": "completed", "output": []}})
    _commentary(d, call, delegation_id=d.deleg_id)
    [note] = session.items
    assert note["item"]["role"] == "user" and note["item"]["content"][0]["text"] == COMMENTARY_PREFIX + "Still working."
    assert session.side == 1 and session.continuations == 0
    # the side response is no round: no response.event, a call it makes is ignored, the delegation stays
    opened = d.deleg_id
    out = d.outbound({"type": "response.created", "response": {"id": "resp_side"}})
    out += d.outbound({"type": "response.output_item.added", "response_id": "resp_side", "item": {"type": "function_call"}})
    out += d.outbound({"type": "response.output_item.done", "response_id": "resp_side", "item": {"type": "function_call", "call_id": "x", "name": "n"}})
    out += d.outbound({"type": "response.output_audio_transcript.delta", "item_id": "o", "delta": "Noch dran."})
    out += d.outbound({"type": "response.done", "response": {"id": "resp_side", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "audio", "transcript": "Noch dran."}]}]}})
    assert [e["type"] for e in out] == ["session.output_transcript.delta"]
    assert d.deleg_id == opened and session.holds == [True]
    # outside a delegation the note is relayed as before
    d3 = LiveDialect("s", "m")
    s3 = _Session()
    d3.attach(s3)
    d3.outbound({"type": "session.created", "session": {}})
    _commentary(d3, _Call(s3))
    assert len(s3.items) == 1 and s3.continuations == 1 and s3.side == 0


async def test_commentary_side_response_has_no_tools_and_the_next_round_still_works(tmp_path):
    llm = FakeLLM(script=[{"tool_calls": [LIST_SESSIONS]}, {"text": "Still on it."}, {"text": "Two sessions."}])
    app, _ = make_app(tmp_path, llm=llm)
    peer = Peer(dcid=4, tone_ms=200)
    async with api_client(app) as client:
        await _live(client, peer)
        try:
            created = await peer.wait_for("session.delegation.created", timeout=12)
            await _wait_inner(peer, "response.completed")
            events_before = len(peer.of_type("response.event"))
            peer.send({"type": "session.commentary.append", "event_id": "c1", "delegation_id": created["delegation"]["id"],
                       "content": "Still working on it."})
            assert (await peer.wait_for("session.commentary.appended"))["client_event_id"] == "c1"
            await peer.wait_for("session.output_transcript.done", count=1, timeout=8)
            await wait_until(lambda: len(llm.calls) == 2)
            assert llm.calls[1]["tools"] is None and llm.calls[1]["messages"][-1]["content"].startswith("[Relay this")
            await peer.wait_for("output_audio_buffer.stopped", timeout=8)
            assert len(peer.of_type("response.event")) == events_before
            assert any(d["delta"].startswith("Still") for d in peer.of_type("session.output_transcript.delta"))
            live = next(iter(app.state.webrtc_calls._calls.values())).live
            assert live.deleg_id == created["delegation"]["id"]
            peer.send({"type": "response.item.create", "item": {"type": "function_call_output", "call_id": "call_1", "output": "ok"}})
            peer.send({"type": "response.create"})
            await _wait_inner(peer, "response.completed", 2)
            assert len(llm.calls[2]["tools"]) == 2
            message = _inner_message(peer)
            assert message["content"][0]["text"] == "Two sessions."
            assert {e["delegation_id"] for e in peer.of_type("response.event")} == {created["delegation"]["id"]}
            assert peer.of_type("error") == [] and live.deleg_id is None
        finally:
            await _teardown(app, peer)


def _inner_message(peer):
    [message] = [e["event"]["item"] for e in peer.of_type("response.event")
                 if e["event"]["type"] == "response.output_item.done" and e["event"]["item"]["type"] == "message"]
    return message


# ------------------------------------------------------------ LLM errors


def test_a_round_that_ends_with_an_llm_error_and_nothing_said_fails():
    d, session, _ = _open()
    d.outbound({"type": "error", "error": {"type": "llm_http_error", "code": "llm_http_error", "message": "boom"}})
    [failed] = d.outbound({"type": "response.done", "response": {"id": "r1", "status": "incomplete", "output": []}})
    assert failed["event"] == {"type": "response.failed", "response": {
        "id": "r1", "status": "failed", "error": {"code": "llm_http_error", "message": "boom"}}}
    assert d.deleg_id is None and session.holds == [True, False]


def test_an_error_does_not_fail_a_round_that_said_something_or_made_calls():
    d, session, _ = _open()
    d.outbound({"type": "error", "error": {"type": "tts_error", "code": "tts_error", "message": "x"}})
    out = d.outbound({"type": "response.done", "response": {"id": "r1", "status": "incomplete", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "audio", "transcript": "Hallo."}]}]}})
    assert [e["event"]["type"] for e in out] == ["response.output_item.done", "response.completed"]


def test_a_round_cut_by_barge_in_is_not_failed_by_an_unrelated_error():
    d, session, _ = _open()
    d.outbound({"type": "error", "error": {"type": "tts_error", "code": "tts_error", "message": "x"}})
    out = d.outbound({"type": "response.done", "response": {"id": "r1", "status": "cancelled", "output": []}})
    assert [e["event"]["type"] for e in out] == ["response.completed"]
    assert d.deleg_id is None and session.holds == [True, False]


# -------------------------------------------------------- the 120 s expiry


def test_late_results_reopen_the_expired_delegation_with_the_same_id():
    clock = [1000.0]
    d, session, call = _open(lambda: clock[0])
    d.outbound({"type": "response.output_item.done", "response_id": "r1", "item": {"id": "i", "type": "function_call", "call_id": "c", "name": "n", "arguments": ""}})
    d.outbound({"type": "response.done", "response": {"id": "r1", "status": "completed", "output": []}})
    old = d.deleg_id
    d.tick(1000.0 + 121)
    assert d.deleg_id is None and session.holds == [True, False]
    d.inbound(call, {"type": "response.item.create", "item": {"type": "function_call_output", "call_id": "c", "output": "ok"}})
    d.inbound(call, {"type": "response.create"})
    assert d.deleg_id == old and session.holds == [True, False, True] and session.continuations == 1
    out = d.outbound({"type": "response.created", "response": {"id": "r2"}})
    out += d.outbound({"type": "response.done", "response": {"id": "r2", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "audio", "transcript": "Fertig."}]}]}})
    assert [e["type"] for e in out] == ["response.event", "response.event"]
    assert {e["delegation_id"] for e in out} == {old}
    assert out[-1]["event"]["type"] == "response.completed" and d.deleg_id is None
    # a delegation that did not expire is not reopened by a later response.create
    d.inbound(call, {"type": "response.create"})
    assert d.deleg_id is None


# ---------------------------------------------------- a pending voice route


async def test_a_continuation_asked_while_the_route_is_pending_starts_when_it_resolves(make_session):
    session, driver = make_session()
    try:
        session._route_pending = True
        session.request_continuation()
        assert session._continuation_pending and driver.count("response.created") == 0
        selection = SimpleNamespace(settings=Settings(), info=lambda: {})
        session._route_resolver = lambda voice: (selection, {"mode": "profile", "profile": "p"})
        session._full_backend_factory = None
        session.handle_event({"type": "session.update", "session": {"voice": "somebody"}})
        assert not session._route_pending
        done = await driver.wait_for("response.done")
        assert done["response"]["status"] == "completed" and not session._continuation_pending
    finally:
        await driver.stop()

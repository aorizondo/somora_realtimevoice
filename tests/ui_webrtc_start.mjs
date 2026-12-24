// Node test of the Test page's WebRTC transport (audio.js connectWebRtc +
// api.js createRealtimeCall/hangupCall) with fetch, RTCPeerConnection, the
// microphone and the audio element stubbed.
//
// Like mic_resample.mjs, the shipped ESM modules are stripped of their
// import/export syntax and concatenated (mic-devices, api, audio), so the
// REAL code runs without a bundler or a browser. Run:
//   node tests/ui_webrtc_start.mjs

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const uiDir = join(here, "..", "src", "realtimevoice", "web", "ui");

function loadPlain(file) {
  let src = readFileSync(join(uiDir, file), "utf8");
  src = src.replace(/^import\s+.*?;\s*$/gm, "");
  src = src.replace(/\bexport\s+(async\s+function|function|class|const|let|var)\b/g, "$1");
  return src;
}

// ---- browser stubs
const store = new Map([["rtv_token", "<instance-token>"]]);
globalThis.sessionStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
globalThis.window = { dispatchEvent() {}, addEventListener() {}, removeEventListener() {} };
globalThis.CustomEvent = class CustomEvent {
  constructor(type) {
    this.type = type;
  }
};
const fakeAudio = {
  autoplay: false,
  srcObject: null,
  played: 0,
  play() {
    this.played++;
    return Promise.resolve();
  },
  pause() {},
};
globalThis.document = { createElement: (tag) => (tag === "audio" ? fakeAudio : {}) };

let micStops = 0;
function fakeMic() {
  const track = {
    kind: "audio",
    label: "Fake mic",
    stop() {
      micStops++;
    },
    getSettings: () => ({ deviceId: "mic-1" }),
  };
  return { getAudioTracks: () => [track], getTracks: () => [track] };
}
let gumCalls = [];
const mediaDevices = {
  getUserMedia: async (c) => {
    gumCalls.push(c);
    return fakeMic();
  },
};
try {
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: { mediaDevices } });
} catch {
  globalThis.navigator = { mediaDevices };
}

class FakeChannel {
  constructor(label) {
    this.label = label;
    this.readyState = "connecting";
    this.sent = [];
  }
  send(data) {
    if (this.readyState !== "open") throw new Error("InvalidStateError");
    this.sent.push(JSON.parse(data));
  }
  close() {
    this.readyState = "closed";
  }
  open() {
    this.readyState = "open";
    if (this.onopen) this.onopen();
  }
  message(obj) {
    if (this.onmessage) this.onmessage({ data: JSON.stringify(obj) });
  }
}

let peers = [];
class FakePeer {
  constructor(config) {
    this.config = config;
    this.iceGatheringState = "complete";
    this.connectionState = "new";
    this.tracks = [];
    this.channels = [];
    this.closed = false;
    this.remote = null;
    peers.push(this);
  }
  addTrack(t, stream) {
    this.tracks.push({ t, stream });
  }
  createDataChannel(label) {
    const c = new FakeChannel(label);
    this.channels.push(c);
    return c;
  }
  async createOffer() {
    return { type: "offer", sdp: "v=0\r\no=- offer\r\n" };
  }
  async setLocalDescription(d) {
    this.localDescription = d;
  }
  async setRemoteDescription(d) {
    this.remote = d;
  }
  addEventListener() {}
  removeEventListener() {}
  close() {
    this.closed = true;
  }
}
globalThis.RTCPeerConnection = FakePeer;

// ---- fetch stub: records calls, answers like the server contract
let calls = [];
let callResponse = null;
globalThis.fetch = async (url, opts) => {
  calls.push({ url, opts });
  if (String(url).endsWith("/hangup")) return new Response("{}", { status: 200 });
  return callResponse();
};
const answerOk = () =>
  new Response("v=0\r\no=- answer\r\n", {
    status: 201,
    headers: { "Content-Type": "application/sdp", Location: "/v1/realtime/calls/rtc_0123456789abcdef01234567" },
  });

const factory = new Function(
  loadPlain("mic-devices.js") +
    loadPlain("api.js") +
    loadPlain("audio.js") +
    "\nreturn { RealtimeSession, createRealtimeCall, hangupCall, ApiError };",
);
const { RealtimeSession, createRealtimeCall, hangupCall, ApiError } = factory();

const tick = () => new Promise((r) => setTimeout(r, 0));
async function untilChannel() {
  for (let i = 0; i < 50; i++) {
    const p = peers[peers.length - 1];
    if (p && p.remote) return p.channels[0];
    await tick();
  }
  throw new Error("the offer was never answered");
}
function reset() {
  peers = [];
  calls = [];
  gumCalls = [];
  micStops = 0;
  fakeAudio.srcObject = null;
  fakeAudio.played = 0;
}

let passed = 0;
async function test(name, fn) {
  reset();
  await fn();
  passed++;
  console.log("ok - " + name);
}

await test("start over WebRTC: multipart offer with the Bearer token, data channel oai-events", async () => {
  callResponse = answerOk;
  const events = [];
  const routes = [];
  const s = new RealtimeSession({
    token: "<instance-token>",
    onEvent: (m) => events.push(m),
    onRouteUpdate: (r) => routes.push(r),
  });
  s.transport = "webrtc";
  const started = s.start("profile:demo");
  const dc = await untilChannel();
  dc.open();
  await started;

  assert.equal(gumCalls.length, 1);
  assert.equal(gumCalls[0].audio.echoCancellation, true);
  const peer = peers[0];
  assert.deepEqual(peer.config, { iceServers: [] }, "LAN only: no ICE servers");
  assert.equal(peer.tracks.length, 1, "the microphone is added as a track");
  assert.equal(dc.label, "oai-events");

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/v1/realtime/calls");
  assert.equal(calls[0].opts.method, "POST");
  assert.equal(calls[0].opts.headers.Authorization, "Bearer <instance-token>");
  const fd = calls[0].opts.body;
  assert.ok(fd instanceof FormData);
  assert.match(fd.get("sdp"), /^v=0/);
  assert.deepEqual(JSON.parse(fd.get("session")), { type: "realtime", model: "profile:demo" });
  assert.equal(peer.remote.type, "answer");
  assert.match(peer.remote.sdp, /^v=0/);

  assert.equal(s.recording, true);
  assert.equal(s.state, "route-pending");
  dc.message({ type: "session.created", session: { x_realtimevoice: { route: { profile: "demo" } } } });
  assert.equal(routes.length, 1);
  assert.equal(s.state, "listening");
  assert.ok(events.some((e) => e.type === "session.created"), "data channel events reach onEvent");

  // send() goes over the data channel
  assert.equal(s.send({ type: "response.create" }), true);
  assert.deepEqual(dc.sent, [{ type: "response.create" }]);

  // remote audio is played from the incoming track
  const stream = { id: "remote" };
  peer.ontrack({ streams: [stream], track: {} });
  assert.equal(fakeAudio.srcObject, stream);
  assert.equal(fakeAudio.played, 1);

  // playback states come from output_audio_buffer.*
  dc.message({ type: "response.created", response: { id: "r1" } });
  assert.equal(s.state, "thinking");
  dc.message({ type: "output_audio_buffer.started", response_id: "r1" });
  assert.equal(s.state, "speaking");
  dc.message({ type: "response.done", response: { id: "r1", status: "completed" } });
  assert.equal(s.state, "speaking", "stays speaking until the audio really stopped");
  dc.message({ type: "output_audio_buffer.stopped", response_id: "r1" });
  assert.equal(s.state, "listening");

  // barge-in: cleared goes back to listening
  dc.message({ type: "response.created", response: { id: "r2" } });
  dc.message({ type: "output_audio_buffer.started", response_id: "r2" });
  dc.message({ type: "output_audio_buffer.cleared", response_id: "r2" });
  assert.equal(s.state, "listening");

  // stop = hangup + close
  s.stop(false);
  await tick();
  assert.equal(peer.closed, true);
  assert.equal(dc.readyState, "closed");
  assert.equal(micStops, 1);
  const hang = calls.find((c) => String(c.url).endsWith("/hangup"));
  assert.ok(hang, "stop posts the hangup");
  assert.equal(hang.url, "/v1/realtime/calls/rtc_0123456789abcdef01234567/hangup");
  assert.equal(hang.opts.method, "POST");
  assert.equal(hang.opts.headers.Authorization, "Bearer <instance-token>");
  assert.equal(s.state, "idle");
  assert.equal(s.send({ type: "response.create" }), false);
});

await test("a refused call (429 concurrency_limit) fails start, closes the peer and releases the mic", async () => {
  callResponse = () =>
    new Response(
      JSON.stringify({ error: { type: "rate_limit_error", code: "concurrency_limit", message: "Too many calls" } }),
      { status: 429, headers: { "Content-Type": "application/json" } },
    );
  const errors = [];
  const s = new RealtimeSession({ token: "<instance-token>", onError: (m) => errors.push(m) });
  s.transport = "webrtc";
  await assert.rejects(s.start("profile:demo"), /concurrency_limit/);
  assert.equal(peers[0].closed, true);
  assert.equal(micStops, 1);
  assert.equal(s.state, "idle");
  assert.equal(s.recording, false);
  assert.match(errors[0], /WebRTC call refused: Too many calls/);
  assert.equal(calls.filter((c) => String(c.url).endsWith("/hangup")).length, 0, "no call id, nothing to hang up");
});

await test("the server closing the data channel ends the call and says so", async () => {
  callResponse = answerOk;
  const events = [];
  const s = new RealtimeSession({ token: "<instance-token>", onEvent: (m) => events.push(m) });
  s.transport = "webrtc";
  const started = s.start("profile:demo");
  const dc = await untilChannel();
  dc.open();
  await started;
  dc.onclose();
  await tick();
  assert.ok(events.some((e) => e.type === "ui.connection_closed"));
  assert.equal(peers[0].closed, true);
  assert.equal(s.state, "idle");
  assert.equal(s.recording, false);
});

await test("Stop while the server is still answering ends the call that was just created", async () => {
  let release = null;
  callResponse = () => new Promise((r) => (release = () => r(answerOk())));
  const s = new RealtimeSession({ token: "<instance-token>" });
  s.transport = "webrtc";
  const started = s.start("profile:demo");
  for (let i = 0; i < 50 && !release; i++) await tick();
  assert.ok(release, "the offer was posted");
  s.stop(false);
  release();
  await started;
  await tick();
  assert.equal(peers[0].closed, true);
  assert.ok(calls.some((c) => String(c.url).endsWith("/hangup")), "the late call is hung up");
  assert.equal(s.recording, false);
});

await test("a browser without RTCPeerConnection fails with a clear message", async () => {
  const saved = globalThis.RTCPeerConnection;
  delete globalThis.RTCPeerConnection;
  try {
    const errors = [];
    const s = new RealtimeSession({ token: "<instance-token>", onError: (m) => errors.push(m) });
    s.transport = "webrtc";
    await assert.rejects(s.start("profile:demo"), /WebRTC/);
    assert.match(errors[0], /RTCPeerConnection unavailable/);
    assert.equal(s.state, "idle");
  } finally {
    globalThis.RTCPeerConnection = saved;
  }
});

await test("createRealtimeCall / hangupCall: absolute Location and OpenAI-shaped errors", async () => {
  callResponse = () =>
    new Response("v=0\r\n", { status: 201, headers: { Location: "https://voice.example.org/v1/realtime/calls/rtc_aa" } });
  const out = await createRealtimeCall("m", "v=0\r\n", { type: "realtime", model: "m" });
  assert.equal(out.location, "https://voice.example.org/v1/realtime/calls/rtc_aa");
  await hangupCall(out.location);
  assert.equal(calls[1].url, "/v1/realtime/calls/rtc_aa/hangup", "only the path is used");
  callResponse = () => new Response(JSON.stringify({ error: { code: "invalid_sdp", message: "bad offer" } }), { status: 400 });
  await assert.rejects(
    createRealtimeCall("m", "x", {}),
    (e) => e instanceof ApiError && e.code === "invalid_sdp" && e.status === 400,
  );
});

await test("the WebSocket path is the default", async () => {
  const s = new RealtimeSession({ token: "t" });
  assert.equal(s.transport, "websocket");
  assert.equal(s.rtc, null);
  assert.equal(s.send({ type: "x" }), false);
});

// ---- the Test page wires the selector into the session
const view = readFileSync(join(uiDir, "view-test.js"), "utf8");
assert.match(view, /value: "webrtc"/, "the Test page offers a WebRTC transport");
assert.match(view, /session\.transport = state\.transport;/, "the chosen transport is handed to the session");
passed++;
console.log("ok - view-test.js: transport selector feeds session.transport");

console.log(`\nWEBRTC-START TESTS PASSED (${passed})`);

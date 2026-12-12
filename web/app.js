"use strict";
const $ = (id) => document.getElementById(id);
const FRAME_INTERVAL_MS = 250, FRAME_EDGE = 512;

let ws, micCtx, outCtx, stream, frameTimer;
let sources = [], playHead = 0, playStart = 0, playingTurn = 0, deadTurn = 0, doneTurn = 0;
let answerNode = null, sampleRate = 16000;

function line(cls, text) {
  const div = document.createElement("div");
  div.className = cls;
  div.textContent = text;
  $("log").appendChild(div);
  $("log").scrollTop = $("log").scrollHeight;
  return div;
}
function pill(id, text, cls = "") { $(id).textContent = text; $(id).className = "pill " + cls; }
function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

function sendBinary(type, buffer) {
  if (!ws || ws.readyState !== 1) return;
  const msg = new Uint8Array(buffer.byteLength + 1);
  msg[0] = type;
  msg.set(new Uint8Array(buffer), 1);
  ws.send(msg);
}

// ---- playback -------------------------------------------------------------
function play(buffer) {
  const turn = new DataView(buffer).getUint32(4, true);
  if (turn <= deadTurn) return;                       // late audio from a cancelled turn
  const pcm = new Int16Array(buffer, 8);
  const audio = outCtx.createBuffer(1, pcm.length, sampleRate);
  const data = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;
  const src = outCtx.createBufferSource();
  src.buffer = audio;
  src.connect(outCtx.destination);
  if (turn !== playingTurn) { playingTurn = turn; playHead = 0; playStart = 0; }
  const at = Math.max(outCtx.currentTime + 0.005, playHead);
  if (!playStart) playStart = at;
  src.start(at);
  playHead = at + audio.duration;
  sources.push(src);
  src.onended = () => { sources = sources.filter((s) => s !== src); maybeDone(); };
  pill("agent", "agent speaking", "speaking");
}

function maybeDone() {
  if (sources.length === 0 && playingTurn && doneTurn === playingTurn) {
    send({ type: "playback_done", turn: playingTurn });
    pill("agent", "agent idle");
  }
}

function interrupt(turn) {
  const t0 = performance.now();
  deadTurn = Math.max(deadTurn, turn);
  const playedMs = playStart ? Math.max(0, outCtx.currentTime - playStart) * 1000 : 0;
  for (const s of sources) { s.onended = null; try { s.stop(); } catch (_) { /* not started */ } }
  sources = [];
  playHead = 0;
  const flushMs = performance.now() - t0 + (outCtx.outputLatency || outCtx.baseLatency || 0) * 1000;
  send({ type: "interrupt_ack", turn, played_ms: playedMs, flush_ms: flushMs });
  pill("agent", "agent interrupted", "interrupt");
  pill("cut", `barge-in: flushed in ${flushMs.toFixed(0)} ms`, "interrupt");
  line("cut", "— interrupted —");
}

// ---- server messages ------------------------------------------------------
function onMessage(ev) {
  if (ev.data instanceof ArrayBuffer) return play(ev.data);
  const m = JSON.parse(ev.data);
  if (m.type === "ready") pill("status", "connected", "on");
  else if (m.type === "vad") pill("mic", m.speaking ? "you are speaking" : "mic listening", m.speaking ? "on" : "");
  else if (m.type === "keyframe") pill("kf", `keyframes ${m.keyframes} / ${m.frames}`);
  else if (m.type === "transcript") { line("u", "You: " + m.text); answerNode = null; }
  else if (m.type === "chunk") {
    sampleRate = m.sample_rate;
    if (m.turn <= deadTurn) return;
    if (!answerNode) answerNode = line("a", "Agent:");
    answerNode.textContent += " " + m.text;
  } else if (m.type === "done") {
    doneTurn = m.turn;
    const x = m.metrics;
    if (x.ttfab_ms != null) {
      pill("ttfab", `TTFAB ${x.ttfab_ms.toFixed(0)} ms`, x.ttfab_ms < 500 ? "on" : "interrupt");
      line("m", `server timings after end of speech: ASR ${x.asr_done_ms} · first token ${x.llm_first_ms} · first audio ${x.tts_first_ms} · sent ${x.ttfab_ms} ms`);
    }
    maybeDone();
  } else if (m.type === "interrupt") interrupt(m.turn);
  else if (m.type === "error") line("cut", "error: " + m.message);
}

// ---- capture ----------------------------------------------------------------
function sendFrame() {
  const video = $("video");
  if (!video.videoWidth || ws.bufferedAmount > 1e6) return;   // skip rather than queue
  const scale = Math.min(1, FRAME_EDGE / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(async (blob) => blob && sendBinary(2, await blob.arrayBuffer()), "image/jpeg", 0.8);
}

async function start() {
  $("start").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
    });
    $("video").srcObject = stream;
    outCtx = new AudioContext();
    micCtx = new AudioContext({ sampleRate: 16000 });
    await micCtx.audioWorklet.addModule("worklet.js");
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = onMessage;
    ws.onclose = () => { pill("status", "disconnected"); clearInterval(frameTimer); };
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error("WebSocket failed")); });
    const node = new AudioWorkletNode(micCtx, "capture");
    node.port.onmessage = (e) => sendBinary(1, e.data);
    micCtx.createMediaStreamSource(stream).connect(node);
    frameTimer = setInterval(sendFrame, FRAME_INTERVAL_MS);
    await Promise.all([outCtx.resume(), micCtx.resume()]);
    pill("mic", "mic listening");
    $("reset").disabled = false;
  } catch (err) {
    line("cut", "could not start: " + err.message);
    $("start").disabled = false;
  }
}

$("start").onclick = start;
$("reset").onclick = () => { send({ type: "reset" }); $("log").textContent = ""; line("sys", "conversation memory cleared"); };

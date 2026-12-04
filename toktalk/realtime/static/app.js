// Realtime Qwen3-Omni × TokTalk client.
//
// Wire protocol: see toktalk/realtime/protocol.py. Speech chunks are scheduled on a
// Web Audio clock; face frames are picked from the same clock in the render loop, so
// lips stay in sync even when chunks arrive with jitter.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const ui = {
  status: $("status"), log: $("log"), text: $("textInput"), send: $("sendBtn"), mic: $("micBtn"),
  cam: $("camBtn"), stop: $("stopBtn"), camPreview: $("camPreview"), subtitle: $("subtitle"),
  metrics: $("metrics"), noFace: $("noFace"), settings: $("settings"), settingsBtn: $("settingsBtn"),
  closeSettings: $("closeSettings"), reset: $("resetBtn"), speaker: $("speaker"),
  temperature: $("temperature"), maxTokens: $("maxTokens"), prebuffer: $("prebuffer"), adaptive: $("adaptive"),
  style: $("style"), styleStrength: $("styleStrength"), styleControls: $("styleControls"),
};

function loadSetting(key) {
  try { return localStorage.getItem(`toktalk.${key}`); } catch { return null; }
}

function saveSetting(key, value) {
  try { localStorage.setItem(`toktalk.${key}`, String(value)); } catch { /* storage unavailable */ }
}

// ---------------------------------------------------------------- status / log
function setStatus(text, kind = "wait") {
  ui.status.textContent = text;
  ui.status.className = `pill pill-${kind}`;
}

function scrollLog() { ui.log.scrollTop = ui.log.scrollHeight; }

function addMessage(role, text = "", extra = {}) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  const body = document.createElement("span");
  body.className = "body";
  body.textContent = text;
  el.appendChild(body);
  if (extra.audioUrl) {
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = extra.audioUrl;
    el.appendChild(audio);
  }
  if (extra.imageUrl) {
    const img = document.createElement("img");
    img.src = extra.imageUrl;
    img.alt = "camera frame";
    el.appendChild(img);
  }
  ui.log.appendChild(el);
  scrollLog();
  return el;
}

function setMeta(el, text) {
  let meta = el.querySelector(".meta");
  if (!meta) { meta = document.createElement("span"); meta.className = "meta"; el.appendChild(meta); }
  meta.textContent = text;
}

// ---------------------------------------------------------------- 3D avatar
const avatar = (() => {
  const canvas = $("canvas");
  const stage = $("stage");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(22, 1, 0.01, 10);
  camera.position.set(0, 0, 0.75);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.minDistance = 0.25;
  controls.maxDistance = 2.0;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x334055, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(0.6, 0.8, 1.2);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x9fd8ff, 0.7);
  rim.position.set(-0.8, 0.4, -0.6);
  scene.add(rim);

  const material = new THREE.MeshStandardMaterial({ color: 0xd8c3b4, roughness: 0.62, metalness: 0.0 });
  let mesh = null, geometry = null, neutral = null, vertexCount = 0;

  function resize() {
    const { clientWidth: w, clientHeight: h } = stage;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);
  resize();

  function init(msg) {
    const faces = new Uint32Array(base64ToBuffer(msg.faces));
    neutral = new Float32Array(base64ToBuffer(msg.neutral));
    vertexCount = msg.vertex_count;
    if (mesh) { scene.remove(mesh); geometry.dispose(); }
    geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(neutral.slice(), 3));
    geometry.setIndex(new THREE.BufferAttribute(faces, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    mesh = new THREE.Mesh(geometry, material);
    scene.add(mesh);
    // Frame the head: orbit around the upper part of the bounding box (face, not neck).
    const box = geometry.boundingBox;
    const center = new THREE.Vector3();
    box.getCenter(center);
    const size = box.getSize(new THREE.Vector3());
    center.y += size.y * 0.08;
    controls.target.copy(center);
    camera.position.set(center.x, center.y, center.z + Math.max(size.x, size.y) * 3.2);
    controls.update();
  }

  function setVertices(frame) {
    if (!geometry || !frame) return;
    geometry.attributes.position.array.set(frame);
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
  }

  function render() {
    controls.update();
    renderer.render(scene, camera);
  }

  return { init, setVertices, render, get neutral() { return neutral; }, get vertexCount() { return vertexCount; } };
})();

function base64ToBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

// ---------------------------------------------------------------- playback (audio clock + face frames)
const player = {
  ctx: null, gain: null,
  turnId: null,      // turn currently being played
  t0: null,          // AudioContext time of turn time 0
  fps: 25,
  sources: [],
  frames: new Map(), // face frame index -> Float32Array
  lastFrame: -1,
  endTime: 0,
  starvations: 0,
  rebuffer: 0,
  hint: 0,           // server-suggested pre-buffer (s) so slow generation does not stall playback
  current: null,     // vertices currently shown (for easing back to neutral)

  async ensure() {
    if (!this.ctx) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Ctor({ latencyHint: "interactive" });
      this.gain = this.ctx.createGain();
      this.gain.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") await this.ctx.resume();
  },

  startTurn(turnId) {
    this.stop();
    this.turnId = turnId;
  },

  stop() {
    this.turnId = null; // drop late chunks of the stopped turn
    for (const src of this.sources) { try { src.stop(); } catch { /* already stopped */ } }
    this.sources = [];
    this.frames.clear();
    this.t0 = null;
    this.lastFrame = -1;
    this.endTime = 0;
    this.starvations = 0;
    this.rebuffer = 0;
    this.hint = 0;
  },

  get speaking() { return this.ctx && this.t0 !== null && this.ctx.currentTime < this.endTime; },

  onChunk(header, pcm, verts) {
    if (header.turn_id !== this.turnId || !this.ctx) return;
    const ctx = this.ctx;
    this.fps = header.fps || this.fps;
    const user = Math.max(0, Number(ui.prebuffer.value) || 0) / 1000;
    const prebuffer = ui.adaptive.checked ? Math.max(user, this.hint) : user;
    if (this.t0 === null) this.t0 = ctx.currentTime + prebuffer;

    let when = this.t0 + header.audio_start;
    const lead = when - ctx.currentTime;
    if (lead < 0.02) {
      // Generation fell behind playback: pause the timeline (audio and face together)
      // and grow the safety margin so we stall less often for the rest of the turn.
      this.rebuffer = Math.min(this.rebuffer * 1.5 + 0.25, 3.0);
      const shift = 0.02 - lead + this.rebuffer;
      this.t0 += shift;
      when += shift;
      this.starvations += 1;
    }

    if (header.n_samples > 0) {
      const buffer = ctx.createBuffer(1, header.n_samples, header.sample_rate);
      const channel = buffer.getChannelData(0);
      for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32767;
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(this.gain);
      src.start(when);
      src.onended = () => { this.sources = this.sources.filter((s) => s !== src); };
      this.sources.push(src);
      this.endTime = Math.max(this.endTime, when + buffer.duration);
    }

    if (verts && header.n_frames > 0) {
      const stride = header.vertex_count * 3;
      const scale = header.vertex_scale;
      for (let f = 0; f < header.n_frames; f++) {
        const frame = new Float32Array(stride);
        const base = f * stride;
        for (let i = 0; i < stride; i++) frame[i] = verts[base + i] * scale;
        this.frames.set(header.face_start + f, frame);
      }
    }
  },

  // Called every animation frame.
  tick() {
    if (!avatar.neutral) return;
    if (this.ctx && this.t0 !== null) {
      const t = this.ctx.currentTime - this.t0;
      const index = Math.floor(t * this.fps);
      if (index >= 0 && index !== this.lastFrame) {
        // Show the newest frame not later than the audio clock.
        let shown = null;
        for (const [i, frame] of this.frames) {
          if (i <= index) { shown = frame; if (i < index) this.frames.delete(i); }
        }
        if (shown) { avatar.setVertices(shown); this.current = shown; }
        this.lastFrame = index;
      }
      if (this.ctx.currentTime > this.endTime + 0.25 && this.frames.size === 0 && !turn.active) this.t0 = null;
      return;
    }
    // Idle: ease back to the neutral face.
    if (this.current) {
      const n = avatar.neutral;
      const cur = this.current;
      let delta = 0;
      for (let i = 0; i < cur.length; i++) { const d = n[i] - cur[i]; cur[i] += d * 0.2; delta += Math.abs(d); }
      avatar.setVertices(cur);
      if (delta < 1e-4) this.current = null;
    }
  },
};

function loop() {
  player.tick();
  avatar.render();
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

// ---------------------------------------------------------------- connection
// ``id`` is assigned by the server in ``turn_start``; messages of other turns are ignored.
const turn = { id: null, waiting: false, active: false, el: null, text: "" };
let ws = null;
let reconnectDelay = 1000;
let serverReady = false;

function wsUrl() {
  const override = new URLSearchParams(location.search).get("ws");
  if (override) return override;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${location.host}/ws`;
}

function connect() {
  setStatus("Connecting…", "wait");
  ws = new WebSocket(wsUrl());
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { reconnectDelay = 1000; };
  ws.onmessage = (event) => {
    if (typeof event.data === "string") onJson(JSON.parse(event.data));
    else onBinary(event.data);
  };
  ws.onclose = () => {
    serverReady = false;
    updateButtons();
    setStatus("Disconnected — retrying…", "bad");
    finishTurn(true);
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 15000);
  };
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function onJson(msg) {
  switch (msg.type) {
    case "status":
      if (msg.state === "loading") setStatus("Loading model…", "wait");
      else if (msg.state === "queued") setStatus("Queued…", "wait");
      else if (msg.state === "thinking") setStatus("Thinking…", "busy");
      else if (msg.state === "speaking") {
        setStatus("Speaking", "busy");
        if (msg.turn_id === turn.id && player.t0 === null) player.hint = msg.prebuffer_s || 0;
      }
      else if (msg.state === "idle") setStatus("Ready", "ok");
      break;
    case "ready":
      serverReady = true;
      ui.speaker.innerHTML = "";
      for (const name of msg.speakers) {
        const opt = document.createElement("option");
        opt.value = opt.textContent = name;
        ui.speaker.appendChild(opt);
      }
      ui.style.innerHTML = "";
      for (const name of msg.styles || []) {
        const opt = document.createElement("option");
        opt.value = opt.textContent = name;
        ui.style.appendChild(opt);
      }
      if ((msg.styles || []).includes(loadSetting("style"))) ui.style.value = loadSetting("style");
      ui.styleControls.hidden = !msg.face || (msg.styles || []).length < 2;
      ui.noFace.hidden = msg.face;
      updateButtons();
      break;
    case "mesh_init":
      avatar.init(msg);
      break;
    case "turn_start":
      if (turn.waiting) {
        turn.waiting = false;
        turn.id = msg.turn_id;
        player.startTurn(msg.turn_id);
      }
      break;
    case "text":
      if (msg.turn_id !== turn.id || !turn.el) break;
      turn.text += msg.delta;
      turn.el.querySelector(".body").textContent = turn.text;
      ui.subtitle.textContent = turn.text;
      scrollLog();
      break;
    case "turn_end":
      if (msg.turn_id !== turn.id) break;
      if (turn.el) {
        if (msg.text) turn.el.querySelector(".body").textContent = msg.text;
        const s = msg.stats || {};
        const parts = [];
        if (s.first_audio_s !== undefined) parts.push(`first audio ${s.first_audio_s.toFixed(1)} s`);
        if (s.audio_s) parts.push(`${s.audio_s.toFixed(1)} s speech`);
        if (s.total_s) parts.push(`done in ${s.total_s.toFixed(1)} s`);
        if (player.starvations) parts.push(`${player.starvations} rebuffer${player.starvations > 1 ? "s" : ""}`);
        if (msg.cancelled) parts.push("interrupted");
        setMeta(turn.el, parts.join(" · "));
        ui.metrics.textContent = parts.join(" · ");
      }
      finishTurn(false);
      setStatus("Ready", "ok");
      break;
    case "reset_done":
      ui.log.querySelectorAll(".msg").forEach((el) => el.remove());
      break;
    case "error":
      addMessage("error", msg.message);
      if (!serverReady) setStatus("Error", "bad");
      break;
    case "pong":
      break;
    default:
      console.warn("unknown message", msg);
  }
}

function onBinary(buffer) {
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLen)));
  if (header.type !== "chunk") return;
  let offset = 4 + headerLen;
  const pcm = new Int16Array(buffer, offset, header.n_samples);
  offset += header.n_samples * 2 + (header.pcm_pad || 0);
  const verts = header.n_frames ? new Int16Array(buffer, offset, header.n_frames * header.vertex_count * 3) : null;
  player.onChunk(header, pcm, verts);
}

function finishTurn(cancelled) {
  if (turn.el) turn.el.classList.remove("pending");
  turn.active = false;
  turn.el = null;
  if (cancelled) player.stop();
  setTimeout(() => { if (!turn.active) ui.subtitle.textContent = ""; }, 1500);
  updateButtons();
}

function updateButtons() {
  ui.send.disabled = !serverReady;
  ui.mic.disabled = !serverReady;
  ui.stop.disabled = !(turn.active || player.speaking);
}
setInterval(updateButtons, 500);

// ---------------------------------------------------------------- sending turns
function interrupt() {
  if (turn.active || player.speaking) {
    send({ type: "interrupt" });
    player.stop();
    if (turn.el) setMeta(turn.el, "interrupted");
    finishTurn(true);
  }
}

async function sendTurn({ text = "", audio = null, audioUrl = null }) {
  if (!serverReady) return;
  await player.ensure();
  interrupt();
  const image = camera.active ? await camera.capture() : null;
  const label = text || (audio ? "🎤 Voice message" : "");
  addMessage("user", label, { audioUrl, imageUrl: image ? `data:image/jpeg;base64,${image}` : null });
  turn.active = true;
  turn.waiting = true;
  turn.id = null;
  turn.text = "";
  turn.el = addMessage("assistant", "");
  turn.el.classList.add("pending");
  ui.subtitle.textContent = "";
  updateButtons();
  send({
    type: "user_turn",
    text,
    audio,
    image,
    speaker: ui.speaker.value || undefined,
    temperature: Number(ui.temperature.value),
    max_new_tokens: Number(ui.maxTokens.value),
    style: ui.style.value || undefined,
    style_strength: ui.style.value ? Number(ui.styleStrength.value) : undefined,
  });
}

ui.send.addEventListener("click", () => {
  const text = ui.text.value.trim();
  if (!text && !camera.active) return;
  ui.text.value = "";
  sendTurn({ text: text || "What do you see?" });
});
ui.text.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ui.send.click(); }
});
ui.stop.addEventListener("click", interrupt);

// ---------------------------------------------------------------- microphone (hold to talk / tap to toggle)
const recorder = {
  stream: null, media: null, chunks: [], recording: false, pressedAt: 0, toggled: false,

  async start() {
    if (this.recording) return;
    await player.ensure();
    interrupt(); // barge-in: stop the avatar as soon as the user starts talking
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      addMessage("error", `Microphone unavailable: ${err.message}. (Browsers only allow the mic on https or localhost.)`);
      return;
    }
    this.chunks = [];
    this.media = new MediaRecorder(this.stream);
    this.media.ondataavailable = (e) => { if (e.data.size) this.chunks.push(e.data); };
    this.media.start();
    this.recording = true;
    ui.mic.classList.add("recording");
    ui.mic.querySelector("span").textContent = "Listening… release to send";
  },

  async stop(sendIt = true) {
    if (!this.recording) return;
    this.recording = false;
    this.toggled = false;
    ui.mic.classList.remove("recording");
    ui.mic.querySelector("span").textContent = "Hold to talk";
    const stopped = new Promise((resolve) => { this.media.onstop = resolve; });
    this.media.stop();
    await stopped;
    this.stream.getTracks().forEach((t) => t.stop());
    if (!sendIt || !this.chunks.length) return;
    const blob = new Blob(this.chunks, { type: this.media.mimeType });
    try {
      const wav = await toWav16k(blob);
      if (wav.duration < 0.3) { addMessage("error", "Recording too short."); return; }
      const url = URL.createObjectURL(new Blob([wav.bytes], { type: "audio/wav" }));
      await sendTurn({ audio: bytesToBase64(wav.bytes), audioUrl: url, text: ui.text.value.trim() });
      ui.text.value = "";
    } catch (err) {
      addMessage("error", `Could not process recording: ${err.message}`);
    }
  },
};

ui.mic.addEventListener("pointerdown", async (e) => {
  e.preventDefault();
  ui.mic.setPointerCapture?.(e.pointerId);
  if (recorder.toggled) { await recorder.stop(true); return; }
  recorder.pressedAt = performance.now();
  await recorder.start();
});
ui.mic.addEventListener("pointerup", async (e) => {
  e.preventDefault();
  if (!recorder.recording || recorder.toggled) return;
  if (performance.now() - recorder.pressedAt < 300) { recorder.toggled = true; ui.mic.querySelector("span").textContent = "Listening… tap to send"; return; }
  await recorder.stop(true);
});
ui.mic.addEventListener("pointercancel", () => recorder.stop(false));
ui.mic.addEventListener("contextmenu", (e) => e.preventDefault());

// Space bar = push-to-talk when not typing.
window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat || isTyping(e.target) || !serverReady) return;
  e.preventDefault();
  recorder.start();
});
window.addEventListener("keyup", (e) => {
  if (e.code !== "Space" || isTyping(e.target)) return;
  e.preventDefault();
  recorder.stop(true);
});
function isTyping(el) { return el && (el.tagName === "TEXTAREA" || el.tagName === "INPUT" || el.tagName === "SELECT"); }

async function toWav16k(blob) {
  const raw = await blob.arrayBuffer();
  const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await decodeCtx.decodeAudioData(raw);
  decodeCtx.close();
  const rate = 16000;
  const offline = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * rate)), rate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const rendered = await offline.startRendering();
  return { bytes: encodeWav(rendered.getChannelData(0), rate), duration: decoded.duration };
}

function encodeWav(samples, rate) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const str = (o, s) => { for (let i = 0; i < s.length; i++) out.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); out.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  str(36, "data"); out.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    out.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Uint8Array(out.buffer);
}

function bytesToBase64(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

// ---------------------------------------------------------------- camera (optional visual context)
const camera = {
  stream: null,
  get active() { return !!this.stream; },
  async toggle() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
      ui.camPreview.hidden = true;
      ui.cam.setAttribute("aria-pressed", "false");
      return;
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    } catch (err) {
      addMessage("error", `Camera unavailable: ${err.message}`);
      return;
    }
    ui.camPreview.srcObject = this.stream;
    ui.camPreview.hidden = false;
    ui.cam.setAttribute("aria-pressed", "true");
  },
  async capture() {
    const video = ui.camPreview;
    if (!video.videoWidth) return null;
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85).split(",")[1];
  },
};
ui.cam.addEventListener("click", () => camera.toggle());

// ---------------------------------------------------------------- settings
ui.settingsBtn.addEventListener("click", () => {
  ui.settings.hidden = !ui.settings.hidden;
  ui.settingsBtn.setAttribute("aria-expanded", String(!ui.settings.hidden));
});
ui.closeSettings.addEventListener("click", () => { ui.settings.hidden = true; ui.settingsBtn.setAttribute("aria-expanded", "false"); });
ui.reset.addEventListener("click", () => { interrupt(); send({ type: "reset" }); ui.settings.hidden = true; });

for (const [el, key] of [[ui.temperature, "temperature"], [ui.maxTokens, "maxTokens"], [ui.prebuffer, "prebuffer"],
                          [ui.adaptive, "adaptive"], [ui.styleStrength, "styleStrength"]]) {
  const prop = el.type === "checkbox" ? "checked" : "value";
  const v = loadSetting(key);
  if (v !== null) el[prop] = prop === "checked" ? v === "true" : v;
  el.addEventListener("change", () => saveSetting(key, el[prop]));
}
// The style list arrives with "ready"; the saved choice is applied there.
ui.style.addEventListener("change", () => saveSetting("style", ui.style.value));

connect();

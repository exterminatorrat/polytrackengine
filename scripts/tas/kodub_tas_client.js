// Injected into https://app-polytrack.kodub.com/0.6.3/ (the frame www.kodub.com/apps/polytrack embeds)
// before the game boots. It wraps Worker so the player car's CreateCar request carries the replay as
// its recording and the live ControlCar stream is suppressed. The real simulation worker then drives
// that car from the recording at its own fixed 1 ms cadence, so the run plays back 1:1 inside the
// shipped engine with the game's own renderer, camera, HUD and checkpoint timers.
(() => {
  "use strict";

  if (window.__polytrackTas) return;
  if (location.hostname !== "app-polytrack.kodub.com") return;

  const BOOT = window.__POLYTRACK_TAS_BOOT || {};
  const API = BOOT.api || "";
  const MSG = {
    Init: 0,
    CreateCar: 3,
    StartCar: 5,
    ControlCar: 6,
    PauseCar: 7,
    UpdateResult: 10,
  };

  const state = {
    replay: typeof BOOT.replay === "string" ? BOOT.replay : null,
    replayName: BOOT.replayName || null,
    armed: BOOT.autoArm !== false && typeof BOOT.replay === "string",
    active: false,
    sim: null,
    playerCarId: null,
    carSeen: false,
    pendingStart: null,
    frames: 0,
    speed: 0,
    finishFrames: null,
  };

  window.__polytrackTas = {
    state,
    run: () => runReplay(),
    stop: () => releaseCar(),
    load: (text, name) => {
      state.replay = String(text);
      state.replayName = name || "pasted replay";
      render();
      runReplay();
    },
  };

  // ---------------------------------------------------------------- worker hook

  const NativeWorker = window.Worker;
  const sendRaw = (msg) => NativeWorker.prototype.postMessage.call(state.sim, msg);

  class TasWorker extends NativeWorker {
    constructor(url, options) {
      super(url, options);
      if (/simulation_worker/.test(String(url))) {
        this.addEventListener("message", (event) => {
          if (state.sim === this) readCarStates(event);
        });
      }
    }

    postMessage(message, transfer) {
      const out = rewriteOutgoing(message, this);
      if (!out) return;
      if (transfer === undefined) super.postMessage(out);
      else super.postMessage(out, transfer);
      // The game starts a car when the player first feeds it input, which never happens for a car the
      // engine is already driving from a recording, so the run is started here instead.
      if (state.pendingStart != null) {
        const carId = state.pendingStart;
        state.pendingStart = null;
        super.postMessage({ messageType: MSG.StartCar, carId, targetSimulationTimeFrames: null });
      }
    }
  }
  window.Worker = TasWorker;

  // The game runs a realtime worker for the player and a separate non-realtime one for ghost and
  // replay cars, and both number their cars from zero, so only the realtime worker is adopted or read.
  function rewriteOutgoing(message, worker) {
    if (!message || typeof message !== "object") return message;

    if (message.messageType === MSG.Init) {
      if (message.isRealtime) state.sim = worker;
      return message;
    }

    if (message.messageType === MSG.CreateCar && worker === state.sim && message.carRecording == null) {
      state.carSeen = true;
      if (state.armed && state.replay) {
        state.armed = false;
        state.active = true;
        state.playerCarId = message.carId;
        state.pendingStart = message.carId;
        state.frames = 0;
        state.speed = 0;
        state.finishFrames = null;
        toast("TAS: playing replay");
        render();
        return Object.assign({}, message, { carRecording: state.replay });
      }
      return message;
    }

    if (message.messageType === MSG.ControlCar && state.active && worker === state.sim) return null;

    return message;
  }

  // ---------------------------------------------------------------- playback

  // The game rebuilds its own player car (fresh car id, its own timers and ghost bookkeeping) when the
  // restart key is pressed, so every TAS start hands the engine that key with the next CreateCar armed
  // instead of creating a car behind the game's back.
  function restartRace() {
    for (const type of ["keydown", "keyup"]) {
      window.dispatchEvent(new KeyboardEvent(type, { key: "t", code: "KeyT", keyCode: 84, which: 84, bubbles: true }));
    }
  }

  function runReplay() {
    if (!state.replay) {
      toast("No replay loaded");
      return;
    }
    if (!state.carSeen || !state.sim) {
      state.armed = true;
      state.active = false;
      toast("Armed: load a track and the replay starts");
      render();
      return;
    }
    state.armed = true;
    state.active = false;
    state.finishFrames = null;
    state.frames = 0;
    state.speed = 0;
    restartRace();
    render();
    setTimeout(() => {
      if (!state.active && state.armed) toast("TAS armed: start a race");
    }, 1200);
  }

  function releaseCar() {
    if (!state.active) return;
    state.armed = false;
    state.active = false;
    state.finishFrames = null;
    state.frames = 0;
    state.speed = 0;
    restartRace();
    toast("TAS off: manual driving");
    render();
  }

  function readCarStates(event) {
    const data = event.data;
    if (!data || data.messageType !== MSG.UpdateResult) return;
    for (const buffer of data.carStateBuffers) {
      const bytes = new Uint8Array(buffer);
      const carId = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
      if (carId !== state.playerCarId) continue;
      const view = new DataView(bytes.buffer, bytes.byteOffset + 4, bytes.byteLength - 4);
      state.frames = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16);
      state.speed = view.getFloat32(3, true);
      if ((bytes[11] & 2) !== 0 && state.finishFrames == null) {
        state.finishFrames = bytes[12] | (bytes[13] << 8) | (bytes[14] << 16);
        setTimeout(() => {
          if (state.active) sendRaw({ messageType: MSG.PauseCar, carId: state.playerCarId, isPaused: true });
        }, 350);
      }
      render();
      return;
    }
  }

  // ---------------------------------------------------------------- UI

  const style = document.createElement("style");
  style.textContent = `
    #tas-pill, #tas-panel, #tas-toast { position: fixed; z-index: 2147483000; font: 500 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; color: #f3f4f6; }
    #tas-pill { top: 12px; right: 12px; display: flex; align-items: center; gap: 8px; padding: 7px 12px 7px 10px; border-radius: 999px;
      background: rgba(15,17,21,.82); border: 1px solid rgba(255,255,255,.14); box-shadow: 0 6px 22px rgba(0,0,0,.35); cursor: pointer;
      backdrop-filter: blur(10px); user-select: none; transition: border-color .15s, background .15s; }
    #tas-pill:hover { border-color: rgba(255,255,255,.3); background: rgba(22,25,31,.9); }
    #tas-pill .dot { width: 8px; height: 8px; border-radius: 50%; background: #6b7280; box-shadow: 0 0 0 3px rgba(107,114,128,.18); }
    #tas-pill[data-state="armed"] .dot { background: #f59e0b; box-shadow: 0 0 0 3px rgba(245,158,11,.2); }
    #tas-pill[data-state="running"] .dot { background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.2); }
    #tas-pill[data-state="finished"] .dot { background: #38bdf8; box-shadow: 0 0 0 3px rgba(56,189,248,.2); }
    #tas-pill .label { letter-spacing: .08em; font-weight: 600; }
    #tas-panel { top: 52px; right: 12px; width: 236px; padding: 11px 13px; border-radius: 14px; background: rgba(15,17,21,.86);
      border: 1px solid rgba(255,255,255,.12); box-shadow: 0 12px 30px rgba(0,0,0,.4); backdrop-filter: blur(10px); display: none; }
    #tas-panel.open { display: block; }
    #tas-panel .row { display: flex; justify-content: space-between; gap: 10px; }
    #tas-panel .label { white-space: nowrap; }
    #tas-panel .name { color: #9ca3af; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    #tas-panel .time { font-size: 22px; font-weight: 600; letter-spacing: .02em; font-variant-numeric: tabular-nums; margin: 6px 0 2px; }
    #tas-panel .meta { color: #9ca3af; }
    #tas-panel .done { color: #22c55e; }
    #tas-panel .replays { margin-top: 9px; border-top: 1px solid rgba(255,255,255,.1); padding-top: 7px; max-height: 220px; overflow: auto; }
    #tas-panel .replays button { all: unset; display: block; width: 100%; padding: 4px 6px; border-radius: 6px; cursor: pointer; color: #d1d5db; font: inherit; }
    #tas-panel .replays button:hover { background: rgba(255,255,255,.08); color: #fff; }
    #tas-panel .replays .current { color: #22c55e; }
    #tas-panel .load { all: unset; display: block; width: 100%; box-sizing: border-box; margin-top: 9px; padding: 6px 8px; border-radius: 8px;
      text-align: center; cursor: pointer; color: #e5e7eb; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); }
    #tas-panel .load:hover { background: rgba(255,255,255,.13); color: #fff; }
    #tas-file { display: none; }
    #tas-panel .hint { margin-top: 8px; border-top: 1px solid rgba(255,255,255,.1); padding-top: 7px; color: #6b7280; font-size: 11px; }
    #tas-toast { bottom: 96px; left: 50%; transform: translateX(-50%); padding: 8px 14px; border-radius: 999px; background: rgba(15,17,21,.9);
      border: 1px solid rgba(255,255,255,.14); opacity: 0; transition: opacity .2s; pointer-events: none; }
    #tas-toast.show { opacity: 1; }
  `;

  let pill, panel, toastEl, ready = false;

  function buildUi() {
    if (ready || !document.body) return;
    ready = true;
    document.head.appendChild(style);

    pill = document.createElement("div");
    pill.id = "tas-pill";
    pill.innerHTML = '<span class="dot"></span><span class="label">TAS</span>';
    pill.title = "TAS playback: `_` then `+` restarts, Esc returns to manual driving";
    pill.addEventListener("click", (event) => {
      event.stopPropagation();
      panel.classList.toggle("open");
      if (panel.classList.contains("open")) refreshReplayList();
    });
    document.body.appendChild(pill);

    panel = document.createElement("div");
    panel.id = "tas-panel";
    panel.innerHTML = `
      <div class="row"><span class="label" style="letter-spacing:.08em">PolyTrack TAS</span><span class="name" id="tas-name"></span></div>
      <div class="time" id="tas-time">0:00.000</div>
      <div class="row meta"><span id="tas-speed">0 km/h</span><span id="tas-frames">frame 0</span></div>
      <div class="row meta"><span id="tas-mode"></span><span>1000 Hz</span></div>
      <button class="load" id="tas-load" title="Pick a .replay file from disk">Load .replay file…</button>
      <input type="file" id="tas-file" accept=".replay,text/plain">
      <div class="replays" id="tas-replays"></div>
      <div class="hint">\`_\` then \`+\` restart · Esc manual · drop a .replay anywhere</div>`;
    panel.addEventListener("click", (event) => event.stopPropagation());
    panel.addEventListener("pointerdown", (event) => event.stopPropagation());
    document.body.appendChild(panel);

    const fileInput = document.getElementById("tas-file");
    document.getElementById("tas-load").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) readReplayFile(file);
      fileInput.value = "";
    });

    toastEl = document.createElement("div");
    toastEl.id = "tas-toast";
    document.body.appendChild(toastEl);

    window.addEventListener("dragover", (event) => {
      if (draggedReplay(event)) event.preventDefault();
    });
    window.addEventListener("drop", (event) => {
      const file = draggedReplay(event);
      if (!file) return;
      event.preventDefault();
      event.stopPropagation();
      readReplayFile(file);
    });
    window.addEventListener("paste", (event) => {
      const text = event.clipboardData && event.clipboardData.getData("text");
      if (text && /^[A-Za-z0-9_-]{40,}$/.test(text.trim())) {
        event.preventDefault();
        loadReplayText(text, "pasted replay");
      }
    });

    document.addEventListener("click", () => panel.classList.remove("open"));
    render();
  }

  function render() {
    if (!ready) return;
    const mode = state.finishFrames != null ? "finished" : state.active ? "running" : state.armed ? "armed" : "idle";
    pill.dataset.state = mode;
    const live = state.active || state.finishFrames != null;
    const frames = state.finishFrames != null ? state.finishFrames : state.frames;
    document.getElementById("tas-name").textContent = state.replayName || "no replay";
    document.getElementById("tas-time").textContent = live ? formatTime(frames) : "—";
    document.getElementById("tas-speed").textContent = `${Math.round(state.speed)} km/h`;
    document.getElementById("tas-frames").textContent = live ? `frame ${frames}` : "frame —";
    document.getElementById("tas-mode").innerHTML =
      mode === "finished"
        ? '<span class="done">finished</span>'
        : { running: "playing replay", armed: "armed", idle: "manual driving" }[mode];
  }

  function formatTime(frames) {
    const total = Math.max(0, frames | 0);
    const minutes = Math.floor(total / 60000);
    const seconds = Math.floor(total / 1000) % 60;
    const millis = total % 1000;
    return `${minutes}:${String(seconds).padStart(2, "0")}.${String(millis).padStart(3, "0")}`;
  }

  function draggedReplay(event) {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (!files) return null;
    for (const file of files) if (file.name.endsWith(".replay")) return file;
    return null;
  }

  async function readReplayFile(file) {
    try {
      loadReplayText(await file.text(), file.name);
    } catch {
      toast(`Could not read ${file.name}`);
    }
  }

  function loadReplayText(text, name) {
    window.__polytrackTas.load(String(text).trim(), name);
  }

  let listToken = 0;
  async function refreshReplayList() {
    const box = document.getElementById("tas-replays");
    if (!box) return;
    const token = ++listToken;
    // Without a running launcher there is no replay folder to list; the file loader covers that case,
    // so the list stays out of the way instead of reporting a missing server.
    if (!API) {
      box.style.display = "none";
      return;
    }
    box.style.display = "";
    box.textContent = "loading replays…";
    let items;
    try {
      items = await (await fetch(`${API}/api/replays`, { mode: "cors" })).json();
    } catch {
      if (token === listToken) box.style.display = "none";
      return;
    }
    if (token !== listToken || !document.body.contains(box)) return;
    if (!items.length) {
      box.textContent = "no replays in replays/";
      return;
    }
    box.textContent = "";
    for (const item of items) {
      const button = document.createElement("button");
      button.textContent = item.name;
      if (item.name === state.replayName) button.className = "current";
      button.addEventListener("click", async () => {
        try {
          const text = await (await fetch(`${API}/api/replay?name=${encodeURIComponent(item.name)}`, { mode: "cors" })).text();
          window.__polytrackTas.load(text.trim(), item.name);
        } catch {
          toast(`Could not load ${item.name}`);
        }
      });
      box.appendChild(button);
    }
  }

  let toastTimer = null;
  function toast(text) {
    if (!toastEl) return;
    toastEl.textContent = text;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2200);
  }

  // ---------------------------------------------------------------- hotkeys

  let lastUnderscore = 0;
  function onKeyDown(event) {
    if (event.metaKey || event.altKey) return;
    if (event.key === "Escape") {
      if (!state.active) return;
      releaseCar();
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    if (event.key === "_") {
      lastUnderscore = performance.now();
      return;
    }
    const restartCombo = event.ctrlKey && event.shiftKey && (event.key === "+" || event.key === "=");
    const typedSequence = performance.now() - lastUnderscore < 1500 && (event.key === "+" || event.key === "=");
    if (!restartCombo && !typedSequence) return;
    event.preventDefault();
    event.stopPropagation();
    runReplay();
  }
  window.addEventListener("keydown", onKeyDown, true);

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", buildUi, { once: true });
  } else {
    buildUi();
  }
  new MutationObserver(() => buildUi()).observe(document, { childList: true, subtree: true });
})();

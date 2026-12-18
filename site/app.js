import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";

const DATA = "./data";
const MODELS = "./models";
const STRIDE = 12;
const CHANNELS = ["up", "right", "down", "left", "reset"];
const CHANNEL_LABELS = { up: "UP", right: "RIGHT", down: "DOWN", left: "LEFT", reset: "RST" };

const DEFAULT_CAR_BUILD = {
  primary: "#001bff",
  secondary: "#000000",
  frame: "#000000",
  rims: "#001bff",
  pattern: "gradient",
  rimIndex: 5,
  exhaustIndex: 2,
};

function loadCarBuild() {
  try {
    const raw = localStorage.getItem("pt_car_build_v1");
    if (raw) return { ...DEFAULT_CAR_BUILD, ...JSON.parse(raw) };
  } catch {}
  return { ...DEFAULT_CAR_BUILD };
}
let carBuild = loadCarBuild();

const SQRT1_2 = 0.7071067811865475;
const SQRT1_2_HI = 0.7071067811865476;
const SQRT1_2_NEG = -0.7071067811865477;
const ROTATION_QUATERNIONS = [
  [[0, 0, 0, 1], [0, SQRT1_2, 0, SQRT1_2_HI], [0, 1, 0, 0], [0, SQRT1_2_HI, 0, -SQRT1_2]],
  [[0, 0, 1, 0], [SQRT1_2, 0, SQRT1_2_HI, 0], [1, 0, 0, 0], [SQRT1_2_HI, 0, -SQRT1_2, 0]],
  [[0, 0, SQRT1_2_NEG, SQRT1_2], [0.5, 0.5, -0.5, 0.5], [SQRT1_2, -SQRT1_2_NEG, 0, 0], [0.5, 0.5, 0.5, -0.5]],
  [[0, 0, SQRT1_2, SQRT1_2_HI], [0.5, -0.5, 0.5, 0.5], [SQRT1_2_HI, -SQRT1_2, 0, 0], [0.5, -0.5, -0.5, -0.5]],
  [[SQRT1_2, 0, 0, SQRT1_2_HI], [0.5, 0.5, 0.5, 0.5], [0, SQRT1_2_HI, SQRT1_2, 0], [-0.5, 0.5, 0.5, -0.5]],
  [[SQRT1_2_NEG, 0, 0, SQRT1_2], [-0.5, -0.5, 0.5, 0.5], [0, -SQRT1_2, -SQRT1_2_NEG, 0], [0.5, -0.5, 0.5, -0.5]],
];

const $ = (id) => document.getElementById(id);
const m4 = {
  ident: () => { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  },
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far), m = new Float32Array(16);
    m[0] = f / aspect; m[5] = f; m[10] = (far + near) * nf; m[11] = -1; m[14] = 2 * far * near * nf;
    return m;
  },
  lookAt(eye, center, up) {
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    const m = new Float32Array(16);
    m[0] = xx; m[1] = yx; m[2] = zx;
    m[4] = xy; m[5] = yy; m[6] = zy;
    m[8] = xz; m[9] = yz; m[10] = zz;
    m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    m[15] = 1;
    return m;
  },
  fromPosQuatScale(pos, q, scale) {
    const [x, y, z, w] = q;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    const [sx, sy, sz] = scale;
    const m = new Float32Array(16);
    m[0] = (1 - (yy + zz)) * sx; m[1] = (xy + wz) * sx; m[2] = (xz - wy) * sx;
    m[4] = (xy - wz) * sy; m[5] = (1 - (xx + zz)) * sy; m[6] = (yz + wx) * sy;
    m[8] = (xz + wy) * sz; m[9] = (yz - wx) * sz; m[10] = (1 - (xx + yy)) * sz;
    m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2]; m[15] = 1;
    return m;
  },
};

function slerp(a, b, t) {
  let [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) { bx = -bx; by = -by; bz = -bz; bw = -bw; dot = -dot; }
  if (dot > 0.9995) {
    const r = [ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t, aw + (bw - aw) * t];
    const l = Math.hypot(...r) || 1;
    return r.map((v) => v / l);
  }
  const th = Math.acos(dot), s = Math.sin(th);
  const s0 = Math.sin((1 - t) * th) / s, s1 = Math.sin(t * th) / s;
  return [ax * s0 + bx * s1, ay * s0 + by * s1, az * s0 + bz * s1, aw * s0 + bw * s1];
}

const state = {
  manifest: null,
  runs: [],
  trackList: [],
  trackId: null,
  trackGeom: null,     // decoded geometry for the active track
  mapPaths: null,      // prerendered triangle paths
  run: null,           // active run data
  runMeta: null,
  best: null,          // ghost run meta + data
  bestData: null,
  view: "chase",
  showGhost: true,
  t: 0,
  playing: true,
  rate: 1,
  cam: { yaw: 0.6, pitch: 0.45, dist: 35 },
};

const fmt = (ms) => (ms == null ? "—" : (ms / 1000).toFixed(3));
const fmtMs = (ms) => (ms == null ? "—" : (ms / 1000).toFixed(3));

// ---------------------------------------------------------------- data
function readSample(s, i) {
  const o = i * STRIDE;
  return {
    frame: s[o], pos: [s[o + 1], s[o + 2], s[o + 3]],
    quat: [s[o + 4], s[o + 5], s[o + 6], s[o + 7]],
    speed: s[o + 8], steer: s[o + 9], slip: s[o + 10], contact: s[o + 11],
  };
}
function sampleAt(run, frame) {
  const s = run.samples, n = s.length / STRIDE;
  if (!n) return null;
  if (frame <= s[0]) return readSample(s, 0);
  if (frame >= s[(n - 1) * STRIDE]) return readSample(s, n - 1);
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (s[mid * STRIDE] <= frame) lo = mid; else hi = mid;
  }
  const a = readSample(s, lo), b = readSample(s, hi);
  const f0 = a.frame, f1 = b.frame, k = f1 > f0 ? (frame - f0) / (f1 - f0) : 0;
  return {
    frame,
    pos: [a.pos[0] + (b.pos[0] - a.pos[0]) * k, a.pos[1] + (b.pos[1] - a.pos[1]) * k, a.pos[2] + (b.pos[2] - a.pos[2]) * k],
    quat: slerp(a.quat, b.quat, k),
    speed: a.speed + (b.speed - a.speed) * k,
    steer: a.steer + (b.steer - a.steer) * k,
    slip: a.slip + (b.slip - a.slip) * k,
    contact: k < 0.5 ? a.contact : b.contact,
  };
}
function headingAt(run, frame) {
  const a = sampleAt(run, Math.max(0, frame - 60)), b = sampleAt(run, frame + 60);
  if (a && b) {
    const dx = b.pos[0] - a.pos[0], dz = b.pos[2] - a.pos[2];
    if (Math.hypot(dx, dz) > 0.05) return Math.atan2(dz, dx);
  }
  const q = sampleAt(run, frame).quat;
  const [x, y, z, w] = q;
  return Math.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
}

async function loadJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------- rail
function trackRuns(trackId) {
  return state.runs.filter((r) => !trackId || r.track === trackId);
}

function renderTracks() {
  const el = $("tracks");
  el.innerHTML = "";
  $("trackCount").textContent = String(state.trackList.length);
  for (const t of state.trackList) {
    const b = document.createElement("div");
    b.className = "row-track" + (t.id === state.trackId ? " active" : "");
    b.innerHTML = `<span class="nm">${t.name}</span><span class="tm ${t.bestMs ? "" : "none"}">${t.bestMs ? fmtMs(t.bestMs) : "—"}</span>`;
    if (t.runs) b.onclick = () => selectTrack(t.id);
    el.appendChild(b);
  }
}

function renderRuns() {
  const el = $("runs");
  el.innerHTML = "";
  const list = trackRuns(state.trackId);
  $("runCount").textContent = `${list.length} ${list.length === 1 ? "run" : "runs"}`;
  if (!list.length) {
    el.innerHTML = `<div class="empty">no replays committed for this track yet</div>`;
    return;
  }
  const finished = list.filter((r) => r.finished && r.timeMs);
  const bestTime = finished.length ? Math.min(...finished.map((r) => r.timeMs)) : null;
  for (const r of list) {
    const row = document.createElement("div");
    row.className = "run-row" + (state.runMeta && r.id === state.runMeta.id ? " active" : "");
    const d = bestTime && r.timeMs ? r.timeMs - bestTime : null;
    const tag = !r.finished ? "CP" : r.timeMs === bestTime ? "PB" : "WR";
    row.innerHTML = `
      <span class="t ${r.finished ? "" : "dim"}">${fmtMs(r.timeMs)}</span>
      <span class="tag ${tag === "PB" ? "pb" : "cp"}">${tag}${d && d > 0 ? ` <span class="delta">+${d} ms</span>` : ""}</span>`;
    row.onclick = () => selectRun(r);
    el.appendChild(row);
  }
}

function renderSolver() {
  const r = state.runMeta, data = state.run;
  const el = $("solver");
  if (!r) { el.innerHTML = ""; return; }
  const frames = r.frames || 0;
  const pct = frames ? Math.min(100, Math.round((state.t / (data ? data.duration : 1)) * 100)) : 0;
  const campaign = r.campaign || (r.id.includes("cmaes") ? "cmaes" : r.id.includes("block") ? "block transplant" : "replay");
  el.innerHTML = `
    <div class="file">${r.id}.replay</div>
    <div class="note">${r.note || `${frames.toLocaleString()} frames · peak ${Math.round(r.maxSpeedKmh)} km/h · ${r.checkpoints} checkpoints`}</div>
    <div class="step">
      <div class="step-top"><span>${campaign}</span><span class="st">${r.finished ? "done" : "partial"}</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <div class="sub">frame ${Math.round(state.t * 1000).toLocaleString()} / ${frames.toLocaleString()} · ${fmtMs(r.timeMs)} s</div>
    </div>`;
}

function renderSplits() {
  const el = $("splits"), r = state.runMeta, data = state.run;
  el.innerHTML = "";
  if (!data) return;
  const rows = (data.splits || []).map((f, i) => {
    const s = sampleAt(data, f);
    return { k: `c${i}`, t: f, kmh: s ? s.speed : null };
  });
  if (r.timeMs) {
    const last = sampleAt(data, data.duration * 1000);
    rows.push({ k: "fin", t: r.timeMs, kmh: last ? last.speed : null, fin: true });
  }
  const cur = state.t * 1000;
  for (const row of rows) {
    const div = document.createElement("div");
    const active = !row.fin && cur >= row.t && cur < (rows[rows.indexOf(row) + 1]?.t ?? Infinity);
    div.className = "split-row" + (active ? " active" : "");
    div.innerHTML = `<span class="k">${row.k}</span><span class="v">${fmt(row.t)}</span><span class="kmh">${row.kmh == null ? "—" : row.kmh.toFixed(1)}</span>`;
    div.onclick = () => { state.t = Math.min(state.run.duration, row.t / 1000); };
    el.appendChild(div);
  }
}

function renderHeader() {
  const r = state.runMeta;
  $("headFile").textContent = r ? `${r.id}.replay` : "—";
  $("headNote").textContent = r ? (r.note || `${r.track} · ${r.finished ? "full lap" : "partial"} · delta-coded toggles`) : "";
  $("headFrames").textContent = r ? (r.timeMs ? String(Math.round(r.timeMs)) : String(r.frames)) : "0";
  $("headFrame").textContent = String(Math.round(state.t * 1000));
  $("tNow").textContent = state.t.toFixed(3);
  $("tTotal").textContent = state.run ? state.run.duration.toFixed(3) : "—";
  $("fNow").textContent = Math.round(state.t * 1000).toLocaleString();
}

// ---------------------------------------------------------------- map
function buildMapPaths(geom, run) {
  const drivable = new Path2D(), walls = new Path2D();
  const P = geom.positions, C = geom.colors;
  const n = run.samples.length / STRIDE;

  // coarse path samples used to keep only track-adjacent geometry
  const pts = [];
  const every = Math.max(1, Math.floor(n / 260));
  for (let i = 0; i < n; i += every) pts.push([run.samples[i * STRIDE + 1], run.samples[i * STRIDE + 3]]);
  const CELL = 24;
  const grid = new Map();
  for (const [x, z] of pts) {
    const k = `${Math.floor(x / CELL)}:${Math.floor(z / CELL)}`;
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push([x, z]);
  }
  const nearPath = (x, z, r) => {
    const gx = Math.floor(x / CELL), gz = Math.floor(z / CELL);
    const span = Math.ceil(r / CELL);
    for (let dx = -span; dx <= span; dx++)
      for (let dz = -span; dz <= span; dz++) {
        const arr = grid.get(`${gx + dx}:${gz + dz}`);
        if (!arr) continue;
        for (const [px, pz] of arr) if ((px - x) ** 2 + (pz - z) ** 2 < r * r) return true;
      }
    return false;
  };

  for (let i = 0; i < P.length; i += 9) {
    const e1 = (P[i + 3] - P[i]) ** 2 + (P[i + 5] - P[i + 2]) ** 2;
    const e2 = (P[i + 6] - P[i]) ** 2 + (P[i + 8] - P[i + 2]) ** 2;
    if (e1 > 3600 || e2 > 3600) continue;
    const cx = (P[i] + P[i + 3] + P[i + 6]) / 3;
    const cz = (P[i + 2] + P[i + 5] + P[i + 8]) / 3;
    const isWall = (C[i] ?? 0.5) > 0.35;
    if (!nearPath(cx, cz, isWall ? 16 : 26)) continue;
    const path = isWall ? walls : drivable;
    path.moveTo(P[i], P[i + 2]);
    path.lineTo(P[i + 3], P[i + 5]);
    path.lineTo(P[i + 6], P[i + 8]);
    path.closePath();
  }

  const b = pathBounds(run);
  const padX = Math.max(40, (b.maxX - b.minX) * 0.10);
  const padZ = Math.max(40, (b.maxZ - b.minZ) * 0.10);
  return {
    drivable,
    walls,
    bounds: { minX: b.minX - padX, maxX: b.maxX + padX, minZ: b.minZ - padZ, maxZ: b.maxZ + padZ },
  };
}

function pathBounds(run) {
  const b = { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity };
  const n = run.samples.length / STRIDE;
  for (let i = 0; i < n; i++) {
    const x = run.samples[i * STRIDE + 1], z = run.samples[i * STRIDE + 3];
    b.minX = Math.min(b.minX, x); b.maxX = Math.max(b.maxX, x);
    b.minZ = Math.min(b.minZ, z); b.maxZ = Math.max(b.maxZ, z);
  }
  return b;
}

const mapCanvas = $("map"), mctx = mapCanvas.getContext("2d");
function drawMap() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = mapCanvas.clientWidth, h = mapCanvas.clientHeight;
  if (mapCanvas.width !== Math.floor(w * dpr) || mapCanvas.height !== Math.floor(h * dpr)) {
    mapCanvas.width = Math.floor(w * dpr);
    mapCanvas.height = Math.floor(h * dpr);
  }
  mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  mctx.clearRect(0, 0, w, h);
  if (!state.mapPaths || !state.run) return;

  const b = state.mapPaths.bounds;
  const pad = 40;
  const spanX = b.maxX - b.minX, spanZ = b.maxZ - b.minZ;
  const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanZ);
  const ox = (w - spanX * scale) / 2 - b.minX * scale;
  const oz = (h - spanZ * scale) / 2 - b.minZ * scale;
  const tx = (x) => x * scale + ox;
  const tz = (z) => z * scale + oz;

  mctx.save();
  mctx.translate(tx(0), tz(0));
  mctx.scale(scale, scale);
  mctx.fillStyle = "#14181D";
  mctx.fill(state.mapPaths.walls);
  mctx.fillStyle = "#2C313B";
  mctx.fill(state.mapPaths.drivable);
  mctx.restore();

  // path taken, dashed
  const run = state.run, n = run.samples.length / STRIDE;
  mctx.save();
  mctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = tx(run.samples[i * STRIDE + 1]), y = tz(run.samples[i * STRIDE + 3]);
    i ? mctx.lineTo(x, y) : mctx.moveTo(x, y);
  }
  mctx.setLineDash([5, 7]);
  mctx.lineWidth = 1;
  mctx.strokeStyle = "rgba(255,255,255,0.22)";
  mctx.stroke();
  mctx.restore();

  // sector ticks
  const cps = (state.trackGeom?.markers?.checkpoints || []).slice();
  const splits = run.splits || [];
  const secLabels = ["S1", "S2", "S3", "S4", "S5", "S6"];
  const points = [{ x: cps[0], t: 0 }].concat(cps.map((c, i) => ({ x: c, t: splits[i] ?? null })));
  cps.forEach((c, i) => {
    const x = tx(c[0]), y = tz(c[2]);
    mctx.beginPath();
    mctx.moveTo(x, y - 9);
    mctx.lineTo(x, y + 9);
    mctx.strokeStyle = "rgba(255,255,255,0.72)";
    mctx.lineWidth = 1.5;
    mctx.stroke();
    mctx.font = "10px 'IBM Plex Mono', monospace";
    mctx.fillStyle = "rgba(255,255,255,0.5)";
    mctx.fillText(secLabels[i + 1] || "", x + 12, y + 4);
  });
  // start marker
  const start = state.trackGeom?.markers?.start;
  if (start) {
    const x = tx(start[0]), y = tz(start[2]);
    mctx.beginPath();
    mctx.moveTo(x, y - 16); mctx.lineTo(x, y + 16);
    mctx.strokeStyle = "#FFC300"; mctx.lineWidth = 3; mctx.stroke();
    // sector 1 label sits near the start
    mctx.font = "10px 'IBM Plex Mono', monospace";
    mctx.fillStyle = "rgba(255,255,255,0.5)";
    mctx.fillText("S1", x + 8, y + 26);
  }

  // ghost marker
  if (state.showGhost && state.bestData && state.runMeta && state.best && state.runMeta.id !== state.best.id) {
    const g = sampleAt(state.bestData, state.t * 1000);
    if (g) {
      mctx.beginPath();
      mctx.arc(tx(g.pos[0]), tz(g.pos[2]), 6.5, 0, Math.PI * 2);
      mctx.strokeStyle = "rgba(255,255,255,0.45)";
      mctx.lineWidth = 1.5;
      mctx.stroke();
    }
  }

  // car
  const cur = sampleAt(run, state.t * 1000);
  if (cur) {
    const x = tx(cur.pos[0]), y = tz(cur.pos[2]);
    const ang = headingAt(run, state.t * 1000);
    mctx.save();
    mctx.translate(x, y);
    mctx.rotate(ang);
    mctx.fillStyle = "#FFC300";
    const L = 17, W = 10;
    mctx.beginPath();
    mctx.roundRect(-L / 2, -W / 2, L, W, 2);
    mctx.fill();
    mctx.fillStyle = "#0C0D0F";
    mctx.fillRect(L / 2 - 4.5, -W / 2 + 2, 2.6, W - 4);
    mctx.restore();
  }
}

// ---------------------------------------------------------------- 3D view (Real PolyTrack 0.6.3 GLB Renderer)
const canvas = $("gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x6db9f7);
scene.fog = new THREE.Fog(0x9bd2fa, 450, 1900);

const camera = new THREE.PerspectiveCamera(60, 1, 0.4, 2600);

// PolyTrack Summer sky dome with soft wispy clouds
(function buildSummerEnvironment() {
  const skyCanvas = document.createElement("canvas");
  skyCanvas.width = 1024; skyCanvas.height = 512;
  const ctx = skyCanvas.getContext("2d");
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, "#2476e8");
  grad.addColorStop(0.32, "#57a9f7");
  grad.addColorStop(0.54, "#a9dcff");
  grad.addColorStop(0.62, "#d8f0ff");
  grad.addColorStop(1.0, "#75b56b");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 512);

  // Soft wispy PolyTrack-style clouds in upper sky band
  let seed = 42;
  const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
  for (let i = 0; i < 65; i++) {
    const cx = rand() * 1024;
    const cy = 65 + rand() * 180;
    const rx = 38 + rand() * 110;
    const ry = 8 + rand() * 20;
    const cg = ctx.createRadialGradient(cx, cy, 2, cx, cy, rx);
    cg.addColorStop(0, "rgba(255,255,255,0.42)");
    cg.addColorStop(0.55, "rgba(255,255,255,0.16)");
    cg.addColorStop(1, "rgba(255,255,255,0)");
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    ctx.fillStyle = cg;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  const skyTex = new THREE.CanvasTexture(skyCanvas);
  skyTex.colorSpace = THREE.SRGBColorSpace;
  const skyDome = new THREE.Mesh(
    new THREE.SphereGeometry(2200, 32, 20),
    new THREE.MeshBasicMaterial({ map: skyTex, side: THREE.BackSide, fog: false, depthWrite: false })
  );
  scene.add(skyDome);

  // Crisp Summer lighting
  const hemi = new THREE.HemisphereLight(0xcfe8ff, 0x4b7d48, 1.05);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfff9ee, 1.55);
  sun.position.set(180, 340, 140);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 20;
  sun.shadow.camera.far = 900;
  const d = 320;
  sun.shadow.camera.left = -d; sun.shadow.camera.right = d;
  sun.shadow.camera.top = d; sun.shadow.camera.bottom = -d;
  sun.shadow.bias = -0.0006;
  scene.add(sun);

  // Summer grass terrain plane far below track
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(2100, 48),
    new THREE.MeshStandardMaterial({ color: 0x5f9d5a, roughness: 0.95, metalness: 0.0 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -2.2;
  ground.receiveShadow = true;
  scene.add(ground);

  // Low-poly green Summer mountain ring around the horizon (authentic PolyTrack look!)
  const mtnGroup = new THREE.Group();
  const mtnMat = new THREE.MeshStandardMaterial({ color: 0x4d8d56, roughness: 0.92, metalness: 0.0, flatShading: true });
  const mtnMat2 = new THREE.MeshStandardMaterial({ color: 0x3e7a4a, roughness: 0.94, metalness: 0.0, flatShading: true });
  let ms = 1337;
  const mrand = () => { ms = (ms * 16807) % 2147483647; return (ms - 1) / 2147483646; };
  for (let i = 0; i < 42; i++) {
    const a = (i / 42) * Math.PI * 2 + (mrand() - 0.5) * 0.1;
    const dist = 580 + mrand() * 340;
    const rad = 75 + mrand() * 115;
    const h = 75 + mrand() * 135;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(rad, h, 4 + Math.floor(mrand() * 3)), i % 2 ? mtnMat : mtnMat2);
    cone.position.set(Math.cos(a) * dist - 60, h * 0.45 - 8, Math.sin(a) * dist + 40);
    cone.rotation.y = mrand() * Math.PI;
    mtnGroup.add(cone);
  }
  scene.add(mtnGroup);
})();

const dracoLoader = new DRACOLoader();
dracoLoader.setDecoderPath("./draco/");
const gltfLoader = new GLTFLoader();
gltfLoader.setDRACOLoader(dracoLoader);
const SCENE_TO_GLB = {
  Blocks: "blocks.glb",
  Pillar: "pillar.glb",
  Planes: "planes.glb",
  Road: "road.glb",
  RoadWide: "road_wide.glb",
  Signs: "signs.glb",
  WallTrack: "wall_track.glb",
};
const glbCache = new Map();
async function loadGLB(file) {
  if (!glbCache.has(file)) {
    glbCache.set(file, gltfLoader.loadAsync(`${MODELS}/${file}`));
  }
  return glbCache.get(file);
}

// Build a procedural 512x512 sRGB car pattern CanvasTexture mixing primary + secondary colors
let carPatternTex = null;
function buildCarPatternTexture(build) {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = build.primary;
  ctx.fillRect(0, 0, 512, 512);

  const p = build.pattern;
  ctx.fillStyle = build.secondary;
  if (p === "gradient") {
    const g = ctx.createLinearGradient(0, 0, 0, 512);
    g.addColorStop(0.0, build.primary);
    g.addColorStop(0.42, build.primary);
    g.addColorStop(1.0, build.secondary);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 512, 512);
  } else if (p === "stripe") {
    ctx.fillRect(216, 0, 80, 512);
  } else if (p === "double_stripe") {
    ctx.fillRect(190, 0, 44, 512);
    ctx.fillRect(278, 0, 44, 512);
  } else if (p === "triple_stripe") {
    ctx.fillRect(160, 0, 36, 512);
    ctx.fillRect(238, 0, 36, 512);
    ctx.fillRect(316, 0, 36, 512);
  } else if (p === "half") {
    ctx.fillRect(0, 256, 512, 256);
  } else if (p === "edge") {
    ctx.fillRect(0, 0, 96, 512);
    ctx.fillRect(416, 0, 96, 512);
  } else if (p === "arrow") {
    ctx.beginPath();
    ctx.moveTo(256, 40); ctx.lineTo(440, 320); ctx.lineTo(350, 320);
    ctx.lineTo(256, 175); ctx.lineTo(162, 320); ctx.lineTo(72, 320);
    ctx.closePath(); ctx.fill();
  } else if (p === "diamonds") {
    for (let y = 0; y < 512; y += 64) {
      for (let x = 0; x < 512; x += 64) {
        ctx.beginPath();
        ctx.moveTo(x + 32, y + 6); ctx.lineTo(x + 58, y + 32);
        ctx.lineTo(x + 32, y + 58); ctx.lineTo(x + 6, y + 32);
        ctx.closePath(); ctx.fill();
      }
    }
  } else if (p === "zigzag") {
    ctx.lineWidth = 34;
    ctx.strokeStyle = build.secondary;
    for (let row = 64; row < 512; row += 128) {
      ctx.beginPath();
      for (let x = 0; x <= 512; x += 64) {
        const y = row + ((x / 64) % 2 === 0 ? -24 : 24);
        x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  } else if (p === "outline") {
    ctx.lineWidth = 22;
    ctx.strokeStyle = build.secondary;
    ctx.strokeRect(18, 18, 476, 476);
  }

  if (carPatternTex) carPatternTex.dispose();
  carPatternTex = new THREE.CanvasTexture(c);
  carPatternTex.colorSpace = THREE.SRGBColorSpace;
  carPatternTex.flipY = false;
  carPatternTex.needsUpdate = true;
  return carPatternTex;
}

// Exact PolyTrack 0.6.3 car chassis massOffset & wheel attachment positions
const CAR_MASS_OFFSET = 0.6;
const WHEEL_Y = 0.27 - 0.0781; // ae[i].y - suspensionResetLength
const WHEEL_OFFSETS = [
  { x:  0.627909, y: WHEEL_Y, z:  1.3478,  front: true,  right: false },
  { x: -0.627909, y: WHEEL_Y, z:  1.3478,  front: true,  right: true  },
  { x:  0.720832, y: WHEEL_Y, z: -1.52686, front: false, right: false },
  { x: -0.720832, y: WHEEL_Y, z: -1.52686, front: false, right: true  },
];

let carGltf = null;
let playerCar = null;  // { root, frontPivots, wheelSpins, brakeMat }
let ghostCar = null;   // { root, frontPivots, wheelSpins }
let trackGroup = null;
let primaryTrailLine = null;
let ghostTrailLine = null;
let wheelSpinAngle = 0;

function assembleCarFromGLB(gltf, build, isGhost = false) {
  const root = new THREE.Group();
  const bodySrc = gltf.scene.getObjectByName("Body");
  const suspSrc = gltf.scene.getObjectByName("Suspension");
  const exhSrc = gltf.scene.getObjectByName(`Exhaust${build.exhaustIndex}`) || gltf.scene.getObjectByName("Exhaust2");
  const wheelSrc = gltf.scene.getObjectByName(`Wheel${build.rimIndex}`) || gltf.scene.getObjectByName("Wheel5");

  const patternTex = isGhost ? null : buildCarPatternTexture(build);
  const ghostMat = isGhost
    ? new THREE.MeshStandardMaterial({ color: 0x38e8ff, transparent: true, opacity: 0.38, roughness: 0.35, depthWrite: false, side: THREE.DoubleSide })
    : null;
  let brakeMat = null;

  function cloneStyled(src, resetPos = false) {
    if (!src) return null;
    const obj = src.clone(true);
    if (resetPos) obj.position.set(0, 0, 0);
    obj.traverse((child) => {
      if (!child.isMesh) return;
      child.castShadow = !isGhost;
      child.receiveShadow = !isGhost;
      if (isGhost) {
        child.material = ghostMat;
        return;
      }
      const m = child.material.clone();
      m.side = THREE.DoubleSide;
      m.shadowSide = THREE.DoubleSide;
      const mn = m.name || "";
      if (mn === "Main") {
        m.color.set(0xffffff);
        m.map = patternTex;
        m.roughness = 0.42;
        m.metalness = 0.08;
      } else if (mn === "Rim") {
        m.color.set(build.rims);
        m.roughness = 0.35;
        m.metalness = 0.18;
      } else if (mn === "AirIntake" || mn === "Metal") {
        m.color.set(build.frame);
        m.roughness = 0.55;
        m.metalness = 0.25;
      } else if (mn === "Tire") {
        m.color.set(0x16181d);
        m.roughness = 0.88;
        m.metalness = 0.02;
      } else if (mn === "BrakeLight") {
        m.color.set(0x280606);
        m.emissive = new THREE.Color(0x000000);
        m.emissiveIntensity = 1.0;
        brakeMat = m;
      }
      m.needsUpdate = true;
      child.material = m;
    });
    return obj;
  }

  const body = cloneStyled(bodySrc);
  const susp = cloneStyled(suspSrc);
  const exh = cloneStyled(exhSrc);
  if (body) { body.position.y += CAR_MASS_OFFSET; root.add(body); }
  if (susp) { susp.position.y += CAR_MASS_OFFSET; root.add(susp); }
  if (exh)  { exh.position.y  += CAR_MASS_OFFSET; root.add(exh); }

  const frontPivots = [];
  const wheelSpins = [];
  for (const w of WHEEL_OFFSETS) {
    const pivot = new THREE.Group();
    pivot.position.set(w.x, w.y, w.z);
    const spinGroup = new THREE.Group();
    const wMesh = cloneStyled(wheelSrc, true);
    if (wMesh) {
      if (w.right) wMesh.scale.x = -1;
      spinGroup.add(wMesh);
    }
    pivot.add(spinGroup);
    root.add(pivot);
    if (w.front) frontPivots.push(pivot);
    wheelSpins.push({ group: spinGroup, sign: 1 });
  }

  return { root, frontPivots, wheelSpins, brakeMat };
}

function rebuildCars() {
  if (!carGltf) return;
  if (playerCar) scene.remove(playerCar.root);
  if (ghostCar) scene.remove(ghostCar.root);
  playerCar = assembleCarFromGLB(carGltf, carBuild, false);
  ghostCar = assembleCarFromGLB(carGltf, carBuild, true);
  ghostCar.root.visible = false;
  scene.add(playerCar.root);
  scene.add(ghostCar.root);
}

// Build real PolyTrack 0.6.3 track from GLB part meshes
function buildPartTemplate(sceneGltf, meshName, opts = {}) {
  const src = sceneGltf.scene.getObjectByName(meshName);
  if (!src) return null;
  const group = new THREE.Group();
  src.updateMatrixWorld(true);
  const flipX = !!opts.flipX, flipY = !!opts.flipY, flipZ = !!opts.flipZ;
  const flipOdd = ((flipX ? 1 : 0) + (flipY ? 1 : 0) + (flipZ ? 1 : 0)) % 2 === 1;

  const addMesh = (m, parentMat) => {
    const geom = m.geometry.clone();
    geom.applyMatrix4(parentMat);
    if (opts.scale) geom.scale(opts.scale[0], opts.scale[1], opts.scale[2]);
    if (flipX || flipY || flipZ) {
      geom.scale(flipX ? -1 : 1, flipY ? -1 : 1, flipZ ? -1 : 1);
      if (flipOdd) {
        const idx = geom.getIndex();
        if (idx) {
          for (let i = 0; i < idx.count; i += 3) {
            const b = idx.getX(i + 1), c = idx.getX(i + 2);
            idx.setX(i + 1, c); idx.setX(i + 2, b);
          }
          idx.needsUpdate = true;
        } else {
          const pos = geom.getAttribute("position");
          for (let i = 0; i < pos.count; i += 3) {
            const bx = pos.getX(i + 1), by = pos.getY(i + 1), bz = pos.getZ(i + 1);
            pos.setXYZ(i + 1, pos.getX(i + 2), pos.getY(i + 2), pos.getZ(i + 2));
            pos.setXYZ(i + 2, bx, by, bz);
          }
          pos.needsUpdate = true;
        }
        geom.computeVertexNormals();
      }
    }
    const mesh = new THREE.Mesh(geom, m.material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  };

  if (src.isMesh) {
    addMesh(src, src.matrix);
  } else {
    for (const ch of src.children) {
      if (ch.isMesh) addMesh(ch, src.matrix);
    }
  }
  return group;
}

async function buildTrackMeshes(geom) {
  if (trackGroup) {
    scene.remove(trackGroup);
    trackGroup = null;
  }
  if (!geom.partDefs || !geom.partInstances) return;

  // Load all required GLB scenes + car.glb in parallel
  const neededScenes = new Set();
  for (const entries of Object.values(geom.partDefs)) {
    for (const [scName] of entries) if (SCENE_TO_GLB[scName]) neededScenes.add(scName);
  }
  const [loadedCar, ...loadedScenes] = await Promise.all([
    carGltf ? Promise.resolve(carGltf) : loadGLB("car.glb"),
    ...[...neededScenes].map(async (scName) => [scName, await loadGLB(SCENE_TO_GLB[scName])]),
  ]);
  if (!carGltf) {
    carGltf = loadedCar;
    rebuildCars();
  }
  const sceneMap = new Map(loadedScenes);

  // Pre-build part templates by partId
  const templates = new Map();
  for (const [idStr, entries] of Object.entries(geom.partDefs)) {
    const partGroup = new THREE.Group();
    for (const entry of entries) {
      const [scName, meshName, opts] = entry;
      const gltf = sceneMap.get(scName);
      if (!gltf) continue;
      const tpl = buildPartTemplate(gltf, meshName, typeof opts === "object" && opts ? opts : {});
      if (tpl) partGroup.add(tpl);
    }
    templates.set(Number(idStr), partGroup);
  }

  const root = new THREE.Group();
  const ps = geom.partSize || 5;
  const inst = geom.partInstances;
  for (let i = 0; i < inst.length; i += 6) {
    const id = inst[i], x = inst[i + 1], y = inst[i + 2], z = inst[i + 3], axis = inst[i + 4], rot = inst[i + 5];
    const tpl = templates.get(id);
    if (!tpl) continue;
    const clone = tpl.clone(true);
    clone.position.set(x * ps, y * ps, z * ps);
    const q = ROTATION_QUATERNIONS[axis]?.[rot] || [0, 0, 0, 1];
    clone.quaternion.set(q[0], q[1], q[2], q[3]);
    root.add(clone);
  }
  trackGroup = root;
  scene.add(trackGroup);
}

function buildTrailMesh(run, colorHex, yOffset) {
  if (!run || !run.samples || run.samples.length < STRIDE * 2) return null;
  const n = run.samples.length / STRIDE;
  const pts = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    pts[i * 3] = run.samples[o + 1];
    pts[i * 3 + 1] = run.samples[o + 2] + yOffset;
    pts[i * 3 + 2] = run.samples[o + 3];
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pts, 3));
  return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.72 }));
}

function setTrailMeshes(primaryRun, ghostRun) {
  if (primaryTrailLine) { scene.remove(primaryTrailLine); primaryTrailLine.geometry.dispose(); primaryTrailLine = null; }
  if (ghostTrailLine) { scene.remove(ghostTrailLine); ghostTrailLine.geometry.dispose(); ghostTrailLine = null; }
  if (primaryRun) {
    primaryTrailLine = buildTrailMesh(primaryRun, 0xff5a2c, 0.14);
    if (primaryTrailLine) scene.add(primaryTrailLine);
  }
  if (ghostRun) {
    ghostTrailLine = buildTrailMesh(ghostRun, 0x22e8ff, 0.20);
    if (ghostTrailLine) scene.add(ghostTrailLine);
  }
}

function isBrakingAt(run, frame) {
  const arr = run?.toggles?.down;
  if (!arr || !arr.length) return false;
  let on = false;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] <= frame) on = !on;
    else break;
  }
  return on;
}

function forwardFromQuat(q) {
  const [x, y, z, w] = q;
  return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
}

let camFwd = [0, 0, 1], camInit = false, orbitTarget = [0, 0, 0], lastDt = 0.016;

function draw3D() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (w < 2 || h < 2) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  if (!state.run) return;

  const frame = state.t * 1000;
  const cur = sampleAt(state.run, frame);
  if (!cur) return;
  const showGhostCar = state.showGhost && state.bestData && state.runMeta && state.best && state.runMeta.id !== state.best.id;
  const g = showGhostCar ? sampleAt(state.bestData, frame) : null;

  if (ghostTrailLine) ghostTrailLine.visible = !!showGhostCar;

  if (playerCar) {
    playerCar.root.position.set(cur.pos[0], cur.pos[1], cur.pos[2]);
    playerCar.root.quaternion.set(cur.quat[0], cur.quat[1], cur.quat[2], cur.quat[3]);
    if (state.playing) wheelSpinAngle += (cur.speed / 3.6) * lastDt * state.rate / 0.331;
    for (const p of playerCar.frontPivots) p.rotation.y = cur.steer * 0.45;
    for (const ws of playerCar.wheelSpins) ws.group.rotation.x = wheelSpinAngle * ws.sign;
    if (playerCar.brakeMat) {
      const brk = isBrakingAt(state.run, frame);
      playerCar.brakeMat.emissive.setHex(brk ? 0xff1e1e : 0x000000);
      playerCar.brakeMat.color.setHex(brk ? 0xff3030 : 0x280606);
    }
  }

  if (ghostCar) {
    ghostCar.root.visible = !!g;
    if (g) {
      ghostCar.root.position.set(g.pos[0], g.pos[1], g.pos[2]);
      ghostCar.root.quaternion.set(g.quat[0], g.quat[1], g.quat[2], g.quat[3]);
      for (const p of ghostCar.frontPivots) p.rotation.y = g.steer * 0.45;
      for (const ws of ghostCar.wheelSpins) ws.group.rotation.x = wheelSpinAngle * ws.sign;
    }
  }

  if (state.view === "chase") {
    const fwd = forwardFromQuat(cur.quat);
    const hLen = Math.hypot(fwd[0], fwd[2]) || 1;
    const fx = fwd[0] / hLen, fz = fwd[2] / hLen;
    if (!camInit) {
      camFwd = [fx, 0, fz];
      camInit = true;
    } else {
      const hLerp = 1 - Math.exp(-22 * lastDt);
      camFwd[0] += (fx - camFwd[0]) * hLerp;
      camFwd[2] += (fz - camFwd[2]) * hLerp;
      const nLen = Math.hypot(camFwd[0], camFwd[2]) || 1;
      camFwd[0] /= nLen; camFwd[2] /= nLen;
    }
    camera.position.set(cur.pos[0] - camFwd[0] * 7.4, cur.pos[1] + 2.8, cur.pos[2] - camFwd[2] * 7.4);
    camera.lookAt(cur.pos[0] + camFwd[0] * 5.0, cur.pos[1] + 1.1, cur.pos[2] + camFwd[2] * 5.0);
  } else {
    let tx = cur.pos[0], ty = cur.pos[1] + 0.8, tz = cur.pos[2];
    if (g) {
      const dx = g.pos[0] - cur.pos[0], dy = g.pos[1] - cur.pos[1], dz = g.pos[2] - cur.pos[2];
      if (dx * dx + dy * dy + dz * dz < 1600) {
        tx = (cur.pos[0] + g.pos[0]) * 0.5;
        ty = (cur.pos[1] + g.pos[1]) * 0.5 + 0.8;
        tz = (cur.pos[2] + g.pos[2]) * 0.5;
      }
    }
    orbitTarget[0] = tx;
    orbitTarget[1] = ty;
    orbitTarget[2] = tz;
    camera.position.set(
      orbitTarget[0] + state.cam.dist * Math.cos(state.cam.pitch) * Math.sin(state.cam.yaw),
      orbitTarget[1] + state.cam.dist * Math.sin(state.cam.pitch),
      orbitTarget[2] + state.cam.dist * Math.cos(state.cam.pitch) * Math.cos(state.cam.yaw)
    );
    camera.lookAt(orbitTarget[0], orbitTarget[1], orbitTarget[2]);
  }

  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- timeline
const tlCanvas = $("tl"), tctx = tlCanvas.getContext("2d");
const ROW_H = 22, ROW_TOP = 30, LABEL_W = 56;

function drawTimeline() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = tlCanvas.clientWidth, h = tlCanvas.clientHeight;
  if (tlCanvas.width !== Math.floor(w * dpr) || tlCanvas.height !== Math.floor(h * dpr)) {
    tlCanvas.width = Math.floor(w * dpr); tlCanvas.height = Math.floor(h * dpr);
  }
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  tctx.clearRect(0, 0, w, h);
  const run = state.run;
  if (!run) return;

  const total = run.totalFrames;
  const x0 = LABEL_W, x1 = w - 20;
  const sx = (f) => x0 + (f / total) * (x1 - x0);

  // time axis
  tctx.font = "10px 'IBM Plex Mono', monospace";
  tctx.fillStyle = "#9A9C9F";
  const step = Math.max(1, Math.ceil(total / 1000 / 6));
  for (let s = 0; s <= Math.floor(total / 1000); s += step) {
    const x = sx(s * 1000);
    tctx.fillText(String(s), x, 15);
    tctx.strokeStyle = "#EDEDE9";
    tctx.beginPath(); tctx.moveTo(x, ROW_TOP - 6); tctx.lineTo(x, h - 22); tctx.stroke();
  }

  CHANNELS.forEach((ch, i) => {
    const y = ROW_TOP + i * ROW_H;
    tctx.fillStyle = "#6C6E73";
    tctx.font = "10px 'IBM Plex Mono', monospace";
    tctx.fillText(CHANNEL_LABELS[ch], 20, y + 11);
    tctx.strokeStyle = "#EFEFEB";
    tctx.beginPath(); tctx.moveTo(x0, y + ROW_H - 1); tctx.lineTo(x1, y + ROW_H - 1); tctx.stroke();

    const arr = run.toggles[ch] || [];
    tctx.fillStyle = ch === "reset" ? "#FFC300" : "#16171A";
    for (let k = 0; k < arr.length; k += 2) {
      const a = arr[k], b = arr[k + 1] ?? total;
      const xa = sx(a), xb = sx(b);
      const barH = ch === "right" && (b - a) < 40 ? 3 : 7;
      tctx.fillRect(xa, y + 4 + (7 - barH) / 2, Math.max(1.2, xb - xa), barH);
    }
  });

  // checkpoint markers
  (run.splits || []).forEach((f, i) => {
    const x = sx(f);
    tctx.strokeStyle = "#C9C9C2";
    tctx.setLineDash([2, 3]);
    tctx.beginPath(); tctx.moveTo(x, ROW_TOP - 8); tctx.lineTo(x, h - 20); tctx.stroke();
    tctx.setLineDash([]);
    tctx.fillStyle = "#6C6E73";
    tctx.fillText(`c${i}`, x + 3, h - 8);
  });
  const xf = sx(total);
  tctx.fillStyle = "#6C6E73";
  tctx.fillText("FIN", Math.min(xf + 3, x1 - 18), h - 8);

  // playhead
  const px = sx(state.t * 1000);
  tctx.strokeStyle = "#FFC300";
  tctx.lineWidth = 1.5;
  tctx.beginPath(); tctx.moveTo(px, ROW_TOP - 10); tctx.lineTo(px, h - 18); tctx.stroke();
  tctx.fillStyle = "#FFC300";
  tctx.beginPath(); tctx.roundRect(px - 4, ROW_TOP - 14, 8, 5, 1); tctx.fill();
  tctx.lineWidth = 1;
}

// ---------------------------------------------------------------- loop
let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  lastDt = dt;
  if (state.playing && state.run) {
    state.t += dt * state.rate;
    if (state.t >= state.run.duration) { state.t = state.run.duration; setPlaying(false); }
  }
  render();
  requestAnimationFrame(tick);
}

function render() {
  const cur = state.run ? sampleAt(state.run, state.t * 1000) : null;
  if (cur) {
    $("speedNum").textContent = cur.speed.toFixed(1);
    $("statSlip").textContent = cur.slip.toFixed(2);
    $("statSteer").textContent = cur.steer.toFixed(2);
    $("statContact").textContent = `${cur.contact}/4`;
  }
  renderHeader();
  if (state.view === "top") drawMap();
  else draw3D();
  drawTimeline();
  if (state.runMeta) renderSolver();
}

function setPlaying(p) {
  state.playing = p;
  $("playIcon").setAttribute("d", p ? "M2.5 1.5h2.2v9H2.5zM7.3 1.5h2.2v9H7.3z" : "M3 1.5v9L10.5 6z");
}

function setView(v) {
  if (v === "orbit" && state.run) {
    const cur = sampleAt(state.run, state.t * 1000);
    if (cur) orbitTarget = cur.pos.slice();
  }
  state.view = v;
  document.querySelectorAll(".views button[data-view]").forEach((b) => {
    if (b.dataset.view === "ghost") b.classList.toggle("on", state.showGhost);
    else b.classList.toggle("on", b.dataset.view === v);
  });
  $("map").classList.toggle("hidden", v !== "top");
  $("gl").classList.toggle("hidden", v === "top");
}

// ---------------------------------------------------------------- selection
async function selectTrack(trackId) {
  state.trackId = trackId;
  renderTracks();
  renderRuns();
  const list = trackRuns(trackId);
  if (list.length) await selectRun(list[0]);
}

async function selectRun(meta) {
  state.runMeta = meta;
  state.run = await loadJson(`${DATA}/runs/${meta.id}.json`);
  const n = state.run.samples.length / STRIDE;
  state.run.totalFrames = meta.timeMs ?? (n ? state.run.samples[(n - 1) * STRIDE] : 0);
  state.run.duration = state.run.totalFrames / 1000;
  state.t = 0;
  camInit = false;
  setTrailMeshes(state.run, state.bestData);
  if (state.trackId !== meta.track) {
    state.trackId = meta.track;
    state.trackGeom = await loadJson(`${DATA}/tracks/${meta.track}.json`);
    state.mapPaths = buildMapPaths(state.trackGeom, state.run);
    await buildTrackMeshes(state.trackGeom);
  }
  $("speedPeak").textContent = `peak ${Math.round(meta.maxSpeedKmh)} km/h`;
  const dlBtn = $("dlReplayBtn");
  if (dlBtn) {
    dlBtn.href = `${DATA}/replays/${encodeURIComponent(meta.id)}.replay`;
    dlBtn.download = `${meta.id}.replay`;
  }
  renderTracks();
  renderRuns();
  renderSplits();
  setPlaying(true);
}

// ---------------------------------------------------------------- boot
async function init() {
  syncCustomizerUI();
  state.manifest = await loadJson(`${DATA}/manifest.json`);
  state.runs = state.manifest.runs;
  state.trackList = state.manifest.tracks;
  const finished = state.runs.filter((r) => r.finished && r.timeMs);
  const bestMeta = finished[0] || state.runs[0];
  state.best = bestMeta;
  state.bestData = await loadJson(`${DATA}/runs/${bestMeta.id}.json`);
  state.trackId = bestMeta.track;
  state.trackGeom = await loadJson(`${DATA}/tracks/${bestMeta.track}.json`);
  state.mapPaths = buildMapPaths(state.trackGeom, state.bestData);
  await buildTrackMeshes(state.trackGeom);
  await selectRun(bestMeta);
}

// ---------------------------------------------------------------- car customizer
function saveCarBuild() {
  try { localStorage.setItem("pt_car_build_v1", JSON.stringify(carBuild)); } catch {}
}
function syncCustomizerUI() {
  $("cPrimary").value = carBuild.primary;
  $("cPrimaryHex").textContent = carBuild.primary.toUpperCase();
  $("cSecondary").value = carBuild.secondary;
  $("cSecondaryHex").textContent = carBuild.secondary.toUpperCase();
  $("cFrame").value = carBuild.frame;
  $("cFrameHex").textContent = carBuild.frame.toUpperCase();
  $("cRims").value = carBuild.rims;
  $("cRimsHex").textContent = carBuild.rims.toUpperCase();
  $("cPattern").value = carBuild.pattern;
  $("cRimModel").value = String(carBuild.rimIndex);
  $("cExhaust").value = String(carBuild.exhaustIndex);
}
function applyCarChange() {
  saveCarBuild();
  syncCustomizerUI();
  rebuildCars();
}
$("carCustBtn").onclick = () => {
  const open = $("customizer").classList.toggle("hidden");
  $("carCustBtn").classList.toggle("on", !open);
};
$("cPrimary").oninput = (e) => { carBuild.primary = e.target.value; applyCarChange(); };
$("cSecondary").oninput = (e) => { carBuild.secondary = e.target.value; applyCarChange(); };
$("cFrame").oninput = (e) => { carBuild.frame = e.target.value; applyCarChange(); };
$("cRims").oninput = (e) => { carBuild.rims = e.target.value; applyCarChange(); };
$("cPattern").onchange = (e) => { carBuild.pattern = e.target.value; applyCarChange(); };
$("cRimModel").onchange = (e) => { carBuild.rimIndex = Number(e.target.value); applyCarChange(); };
$("cExhaust").onchange = (e) => { carBuild.exhaustIndex = Number(e.target.value); applyCarChange(); };
$("cReset").onclick = () => { carBuild = { ...DEFAULT_CAR_BUILD }; applyCarChange(); };
$("cRandom").onclick = () => {
  const randHex = () => "#" + Math.floor(Math.random() * 0xffffff).toString(16).padStart(6, "0");
  const pats = ["gradient", "none", "stripe", "double_stripe", "triple_stripe", "half", "edge", "arrow", "diamonds", "zigzag", "outline"];
  carBuild = {
    primary: randHex(),
    secondary: randHex(),
    frame: randHex(),
    rims: randHex(),
    pattern: pats[Math.floor(Math.random() * pats.length)],
    rimIndex: Math.floor(Math.random() * 12),
    exhaustIndex: Math.floor(Math.random() * 8),
  };
  applyCarChange();
};

// ---------------------------------------------------------------- wiring
$("play").onclick = () => {
  if (state.run && state.t >= state.run.duration) state.t = 0;
  setPlaying(!state.playing);
};
$("rate").onchange = (e) => { state.rate = parseFloat(e.target.value); };
$("prevCp").onclick = () => {
  const marks = [0].concat(state.run?.splits || []);
  const now = state.t * 1000;
  const prev = marks.filter((m) => m < now - 30).pop() ?? 0;
  state.t = prev / 1000;
};
$("nextCp").onclick = () => {
  const marks = (state.run?.splits || []).concat([state.run?.totalFrames ?? 0]);
  const now = state.t * 1000;
  const next = marks.find((m) => m > now + 30);
  if (next != null) state.t = Math.min(next, state.run.totalFrames) / 1000;
};
$("allTracks").onclick = () => { state.trackId = null; renderTracks(); renderRuns(); };
document.querySelectorAll(".views button[data-view]").forEach((b) => {
  b.onclick = () => {
    if (b.dataset.view === "ghost") {
      state.showGhost = !state.showGhost;
      b.classList.toggle("on", state.showGhost);
      return;
    }
    setView(b.dataset.view);
  };
});

function scrubTo(clientX) {
  const box = tlCanvas.getBoundingClientRect();
  const x0 = LABEL_W, x1 = box.width - 20;
  const k = Math.min(1, Math.max(0, (clientX - box.left - x0) / (x1 - x0)));
  if (state.run) state.t = k * state.run.duration;
}
let dragging = false;
tlCanvas.addEventListener("pointerdown", (e) => { dragging = true; scrubTo(e.clientX); setPlaying(false); });
window.addEventListener("pointerup", () => { dragging = false; });
window.addEventListener("pointermove", (e) => { if (dragging) scrubTo(e.clientX); });
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowRight") state.t = Math.min(state.run?.duration ?? 0, state.t + 0.05);
  if (e.code === "ArrowLeft") state.t = Math.max(0, state.t - 0.05);
  if (e.key === "c" || e.key === "C") setView(state.view === "chase" ? "orbit" : "chase");
  if (e.key === "r" || e.key === "R") { state.t = 0; setPlaying(true); }
});
let orbit = null;
canvas.addEventListener("pointerdown", (e) => {
  if (state.view === "chase") setView("orbit");
  orbit = { x: e.clientX, y: e.clientY };
});
window.addEventListener("pointerup", () => { orbit = null; });
window.addEventListener("pointermove", (e) => {
  if (!orbit || state.view !== "orbit") return;
  state.cam.yaw -= (e.clientX - orbit.x) * 0.007;
  state.cam.pitch = Math.max(0.08, Math.min(1.48, state.cam.pitch + (e.clientY - orbit.y) * 0.007));
  orbit = { x: e.clientX, y: e.clientY };
});
canvas.addEventListener("wheel", (e) => {
  state.cam.dist = Math.max(8, Math.min(400, state.cam.dist * (1 + e.deltaY * 0.001)));
  e.preventDefault();
}, { passive: false });

init().then(() => requestAnimationFrame(tick)).catch((e) => {
  console.error(e);
  document.querySelector(".stage").insertAdjacentHTML("beforeend", `<div class="empty">failed to load replay data: ${e.message}</div>`);
});

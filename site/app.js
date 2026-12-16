const DATA = "./data";
const STRIDE = 12;
const CHANNELS = ["up", "right", "down", "left", "reset"];
const CHANNEL_LABELS = { up: "UP", right: "RIGHT", down: "DOWN", left: "LEFT", reset: "RST" };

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

// ---------------------------------------------------------------- 3D view (MacBook local viewer renderer)
const canvas = $("gl");
const gl = canvas.getContext("webgl2", { antialias: true });
const VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec3 aColor;
uniform mat4 uMVP;
uniform mat4 uModel;
out vec3 vNormal;
out vec3 vColor;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  vNormal = mat3(uModel) * aNormal;
  vColor = aColor;
}`;
const FS = `#version 300 es
precision mediump float;
in vec3 vNormal;
in vec3 vColor;
uniform float uAlpha;
out vec4 outColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 lightDir = normalize(vec3(0.45, 0.85, 0.35));
  float diff = max(dot(n, lightDir), 0.0);
  float hemi = 0.42 + 0.18 * n.y;
  vec3 col = vColor * (hemi + 0.58 * diff);
  outColor = vec4(col, uAlpha);
}`;
function compile(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);
const loc = {
  aPos: 0, aNormal: 1, aColor: 2,
  uMVP: gl.getUniformLocation(prog, "uMVP"),
  uModel: gl.getUniformLocation(prog, "uModel"),
  uAlpha: gl.getUniformLocation(prog, "uAlpha"),
};
function makeMesh(positions, normals, colors) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buf = (data, l) => {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data instanceof Float32Array ? data : new Float32Array(data), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(l);
    gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0);
  };
  buf(positions, loc.aPos); buf(normals, loc.aNormal); buf(colors, loc.aColor);
  gl.bindVertexArray(null);
  return { vao, count: positions.length / 3 };
}
function box(w, h, d, color, offset = [0, 0, 0]) {
  const hw = w / 2, hh = h / 2, hd = d / 2;
  const faces = [
    [[-hw, -hh, hd], [hw, -hh, hd], [hw, hh, hd], [-hw, hh, hd], [0, 0, 1]],
    [[hw, -hh, -hd], [-hw, -hh, -hd], [-hw, hh, -hd], [hw, hh, -hd], [0, 0, -1]],
    [[hw, -hh, hd], [hw, -hh, -hd], [hw, hh, -hd], [hw, hh, hd], [1, 0, 0]],
    [[-hw, -hh, -hd], [-hw, -hh, hd], [-hw, hh, hd], [-hw, hh, -hd], [-1, 0, 0]],
    [[-hw, hh, hd], [hw, hh, hd], [hw, hh, -hd], [-hw, hh, -hd], [0, 1, 0]],
    [[-hw, -hh, -hd], [hw, -hh, -hd], [hw, -hh, hd], [-hw, -hh, hd], [0, -1, 0]],
  ];
  const P = [], N = [], C = [];
  for (const [a, b, c, d2, n] of faces)
    for (const tri of [[a, b, c], [a, c, d2]])
      for (const v of tri) {
        P.push(v[0] + offset[0], v[1] + offset[1], v[2] + offset[2]);
        N.push(n[0], n[1], n[2]);
        C.push(color[0], color[1], color[2]);
      }
  return { P, N, C };
}
function createCarMesh(bodyColor, accentColor) {
  const wheelColor = [0.09, 0.1, 0.13];
  const pieces = [
    box(1.55, 0.42, 3.6, bodyColor, [0, 0.35, 0]),
    box(0.95, 0.34, 1.3, [0.12, 0.16, 0.24], [0, 0.68, -0.15]),
    box(1.85, 0.12, 0.45, accentColor, [0, 0.18, 1.85]),
    box(1.85, 0.14, 0.42, accentColor, [0, 0.85, -1.75]),
    box(0.32, 0.56, 0.62, wheelColor, [-0.88, 0.28, 1.15]),
    box(0.32, 0.56, 0.62, wheelColor, [0.88, 0.28, 1.15]),
    box(0.36, 0.6, 0.68, wheelColor, [-0.9, 0.3, -1.15]),
    box(0.36, 0.6, 0.68, wheelColor, [0.9, 0.3, -1.15]),
  ];
  const P = [], N = [], C = [];
  for (const p of pieces) { P.push(...p.P); N.push(...p.N); C.push(...p.C); }
  return makeMesh(P, N, C);
}
const carMesh = createCarMesh([0.95, 0.22, 0.22], [0.98, 0.85, 0.2]);
const ghostMesh = createCarMesh([0.12, 0.9, 1.0], [1.0, 1.0, 1.0]);

let trackMesh = null, primaryTrailMesh = null, ghostTrailMesh = null;
let camFwd = [0, 0, 1], camInit = false, orbitTarget = [0, 0, 0], lastDt = 0.016;

function buildTrailMesh(run, color, yOffset) {
  if (!run || !run.samples || run.samples.length < STRIDE * 2) return null;
  const n = run.samples.length / STRIDE;
  const P = [], N = [], C = [];
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    P.push(run.samples[o + 1], run.samples[o + 2] + yOffset, run.samples[o + 3]);
    N.push(0, 1, 0);
    C.push(color[0], color[1], color[2]);
  }
  return makeMesh(P, N, C);
}

function buildTrackMeshes(geom) {
  trackMesh = makeMesh(geom.positions, geom.normals, geom.colors);
}

function forwardFromQuat(q) {
  const [x, y, z, w] = q;
  return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
}

function drawMesh(mesh, model, vp, alpha = 1.0, mode = gl.TRIANGLES) {
  if (!mesh) return;
  gl.uniformMatrix4fv(loc.uModel, false, model);
  gl.uniformMatrix4fv(loc.uMVP, false, m4.mul(vp, model));
  gl.uniform1f(loc.uAlpha, alpha);
  gl.bindVertexArray(mesh.vao);
  gl.drawArrays(mode, 0, mesh.count);
}

function draw3D() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr); canvas.height = Math.floor(h * dpr);
  }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  gl.clearColor(0.05, 0.08, 0.14, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!state.run) return;

  const frame = state.t * 1000;
  const cur = sampleAt(state.run, frame);
  if (!cur) return;
  const showGhostCar = state.showGhost && state.bestData && state.runMeta && state.best && state.runMeta.id !== state.best.id;
  const g = showGhostCar ? sampleAt(state.bestData, frame) : null;

  const aspect = canvas.width / Math.max(1, canvas.height);
  const proj = m4.perspective(Math.PI / 3, aspect, 0.5, 2500);
  let view;
  if (state.view === "chase") {
    const fwd = forwardFromQuat(cur.quat);
    const hLen = Math.hypot(fwd[0], fwd[2]) || 1;
    const fx = fwd[0] / hLen, fz = fwd[2] / hLen;
    if (!camInit) {
      camFwd = [fx, 0, fz];
      camInit = true;
    } else {
      const hLerp = 1 - Math.exp(-14 * lastDt);
      camFwd[0] += (fx - camFwd[0]) * hLerp;
      camFwd[2] += (fz - camFwd[2]) * hLerp;
      const nLen = Math.hypot(camFwd[0], camFwd[2]) || 1;
      camFwd[0] /= nLen; camFwd[2] /= nLen;
    }
    const eye = [cur.pos[0] - camFwd[0] * 10.5, cur.pos[1] + 4.4, cur.pos[2] - camFwd[2] * 10.5];
    const target = [cur.pos[0] + camFwd[0] * 4.5, cur.pos[1] + 1.2, cur.pos[2] + camFwd[2] * 4.5];
    view = m4.lookAt(eye, target, [0, 1, 0]);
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
    const oLerp = 1 - Math.exp(-12 * lastDt);
    orbitTarget[0] += (tx - orbitTarget[0]) * oLerp;
    orbitTarget[1] += (ty - orbitTarget[1]) * oLerp;
    orbitTarget[2] += (tz - orbitTarget[2]) * oLerp;
    const ex = orbitTarget[0] + state.cam.dist * Math.cos(state.cam.pitch) * Math.sin(state.cam.yaw);
    const ey = orbitTarget[1] + state.cam.dist * Math.sin(state.cam.pitch);
    const ez = orbitTarget[2] + state.cam.dist * Math.cos(state.cam.pitch) * Math.cos(state.cam.yaw);
    view = m4.lookAt([ex, ey, ez], orbitTarget, [0, 1, 0]);
  }

  const vp = m4.mul(proj, view);
  const ident = m4.ident();
  drawMesh(trackMesh, ident, vp, 1.0, gl.TRIANGLES);
  if (primaryTrailMesh) drawMesh(primaryTrailMesh, ident, vp, 1.0, gl.LINE_STRIP);
  if (showGhostCar && ghostTrailMesh) drawMesh(ghostTrailMesh, ident, vp, 1.0, gl.LINE_STRIP);

  // Primary F1 car
  drawMesh(carMesh, m4.fromPosQuatScale(cur.pos, cur.quat, [1, 1, 1]), vp, 1.0, gl.TRIANGLES);

  // Translucent cyan halo ghost car (matches local viewer)
  if (g) {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(false);
    drawMesh(ghostMesh, m4.fromPosQuatScale(g.pos, g.quat, [1.06, 1.06, 1.06]), vp, 0.62, gl.TRIANGLES);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.BLEND);
  }
  gl.bindVertexArray(null);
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
  document.querySelectorAll(".views button").forEach((b) => {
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
  primaryTrailMesh = buildTrailMesh(state.run, [1.0, 0.35, 0.2], 0.22);
  if (state.trackId !== meta.track) {
    state.trackId = meta.track;
    state.trackGeom = await loadJson(`${DATA}/tracks/${meta.track}.json`);
    state.mapPaths = buildMapPaths(state.trackGeom, state.run);
    buildTrackMeshes(state.trackGeom);
  }
  $("speedPeak").textContent = `peak ${Math.round(meta.maxSpeedKmh)} km/h`;
  renderTracks();
  renderRuns();
  renderSplits();
  setPlaying(true);
}

// ---------------------------------------------------------------- boot
async function init() {
  state.manifest = await loadJson(`${DATA}/manifest.json`);
  state.runs = state.manifest.runs;
  state.trackList = state.manifest.tracks;
  const finished = state.runs.filter((r) => r.finished && r.timeMs);
  const bestMeta = finished[0] || state.runs[0];
  state.best = bestMeta;
  state.bestData = await loadJson(`${DATA}/runs/${bestMeta.id}.json`);
  ghostTrailMesh = buildTrailMesh(state.bestData, [0.15, 0.92, 1.0], 0.28);
  state.trackId = bestMeta.track;
  state.trackGeom = await loadJson(`${DATA}/tracks/${bestMeta.track}.json`);
  state.mapPaths = buildMapPaths(state.trackGeom, state.bestData);
  buildTrackMeshes(state.trackGeom);
  await selectRun(bestMeta);
}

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
document.querySelectorAll(".views button").forEach((b) => {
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

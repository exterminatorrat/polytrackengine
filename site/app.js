const DATA = "./data";

// ---------- tiny matrix math (column-major, WebGL order) ----------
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
  translate(x, y, z) {
    const m = m4.ident(); m[12] = x; m[13] = y; m[14] = z; return m;
  },
};

function quatForward(q) {
  const [x, y, z, w] = q;
  return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
}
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

// ---------- gl setup ----------
const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false });
if (!gl) throw new Error("WebGL2 unavailable");

const VS = `#version 300 es
in vec3 aPos; in vec3 aNormal; in vec3 aColor;
uniform mat4 uMVP; uniform mat4 uModel;
out vec3 vNormal; out vec3 vColor; out vec3 vWorld;
void main() {
  vNormal = mat3(uModel) * aNormal;
  vColor = aColor;
  vWorld = vec3(uModel * vec4(aPos, 1.0));
  gl_Position = uMVP * vec4(aPos, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vNormal; in vec3 vColor; in vec3 vWorld;
uniform vec3 uTint; uniform float uAlpha; uniform vec3 uCam;
out vec4 frag;
void main() {
  vec3 n = normalize(vNormal);
  vec3 L1 = normalize(vec3(0.45, 0.9, 0.35));
  vec3 L2 = normalize(vec3(-0.6, 0.4, -0.7));
  float d = max(dot(n, L1), 0.0) * 0.85 + max(dot(n, L2), 0.0) * 0.3 + 0.28;
  float rim = pow(1.0 - max(dot(n, normalize(uCam - vWorld)), 0.0), 3.0) * 0.18;
  vec3 c = vColor * uTint * d + rim;
  frag = vec4(c, uAlpha);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);

const loc = {
  aPos: gl.getAttribLocation(prog, "aPos"),
  aNormal: gl.getAttribLocation(prog, "aNormal"),
  aColor: gl.getAttribLocation(prog, "aColor"),
  uMVP: gl.getUniformLocation(prog, "uMVP"),
  uModel: gl.getUniformLocation(prog, "uModel"),
  uTint: gl.getUniformLocation(prog, "uTint"),
  uAlpha: gl.getUniformLocation(prog, "uAlpha"),
  uCam: gl.getUniformLocation(prog, "uCam"),
};

function makeMesh(positions, normals, colors) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buf = (data, loc) => {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  };
  buf(positions, loc.aPos);
  buf(normals, loc.aNormal);
  buf(colors, loc.aColor);
  gl.bindVertexArray(null);
  return { vao, count: positions.length / 3 };
}

// ---------- primitive builders ----------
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
  for (const [a, b, c, d, n] of faces) {
    for (const tri of [[a, b, c], [a, c, d]]) {
      for (const v of tri) {
        P.push(v[0] + offset[0], v[1] + offset[1], v[2] + offset[2]);
        N.push(n[0], n[1], n[2]);
        C.push(color[0], color[1], color[2]);
      }
    }
  }
  return { P, N, C };
}
function merge(...parts) {
  const P = [], N = [], C = [];
  for (const p of parts) { P.push(...p.P); N.push(...p.N); C.push(...p.C); }
  return { positions: P, normals: N, colors: C };
}

const BODY = [0.93, 0.28, 0.22], CAST = [0.16, 0.17, 0.2], GLASS = [0.35, 0.55, 0.62], TIRE = [0.09, 0.09, 0.1];
const carMesh = makeMesh(
  ...(() => {
    const m = merge(
      box(1.75, 0.52, 3.5, BODY, [0, 0.34, 0]),
      box(1.55, 0.42, 1.75, BODY, [0, 0.72, -0.15]),
      box(1.42, 0.3, 1.5, GLASS, [0, 0.84, -0.2]),
      box(1.9, 0.16, 0.5, CAST, [0, 0.2, 1.55]),
      box(1.9, 0.3, 0.42, CAST, [0, 0.34, -1.7]),
      box(0.42, 0.42, 0.42, TIRE, [-0.88, 0.24, 1.15]),
      box(0.42, 0.42, 0.42, TIRE, [0.88, 0.24, 1.15]),
      box(0.46, 0.46, 0.46, TIRE, [-0.88, 0.26, -1.15]),
      box(0.46, 0.46, 0.46, TIRE, [0.88, 0.26, -1.15]),
    );
    return [m.positions, m.normals, m.colors];
  })(),
);

// ---------- state ----------
let manifest = null;
let trackMesh = null;
let markerMesh = null;
let run = null;      // {id, samples, totalFrames...}
let best = null;     // ghost
let track = null;
const view = { mode: "chase", yaw: 0.9, pitch: 0.42, dist: 13 };
const play = { t: 0, playing: false, rate: 0.5 };

const $ = (id) => document.getElementById(id);

// ---------- sample lookup ----------
const STRIDE = 9;
function sampleAt(run, frame) {
  const s = run.samples;
  const n = s.length / STRIDE;
  if (!n) return null;
  if (frame <= s[0]) return readSample(s, 0);
  if (frame >= s[(n - 1) * STRIDE]) return readSample(s, n - 1);
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (s[mid * STRIDE] <= frame) lo = mid; else hi = mid;
  }
  const f0 = s[lo * STRIDE], f1 = s[hi * STRIDE];
  const a = readSample(s, lo), b = readSample(s, hi);
  const k = f1 > f0 ? (frame - f0) / (f1 - f0) : 0;
  return {
    frame,
    pos: [a.pos[0] + (b.pos[0] - a.pos[0]) * k, a.pos[1] + (b.pos[1] - a.pos[1]) * k, a.pos[2] + (b.pos[2] - a.pos[2]) * k],
    quat: slerp(a.quat, b.quat, k),
    speed: a.speed + (b.speed - a.speed) * k,
  };
}
function readSample(s, i) {
  const o = i * STRIDE;
  return { frame: s[o], pos: [s[o + 1], s[o + 2], s[o + 3]], quat: [s[o + 4], s[o + 5], s[o + 6], s[o + 7]], speed: s[o + 8] };
}

// ---------- rendering ----------
let camPos = [0, 6, 16], camTarget = [0, 0, 0];

function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== (w * dpr) | 0 || canvas.height !== (h * dpr) | 0) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  gl.viewport(0, 0, canvas.width, canvas.height);
}

function drawMesh(mesh, model, vp, tint = [1, 1, 1], alpha = 1) {
  if (!mesh) return;
  gl.uniformMatrix4fv(loc.uModel, false, model);
  gl.uniformMatrix4fv(loc.uMVP, false, m4.mul(vp, model));
  gl.uniform3fv(loc.uTint, tint);
  gl.uniform1f(loc.uAlpha, alpha);
  gl.uniform3fv(loc.uCam, camPos);
  gl.bindVertexArray(mesh.vao);
  gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
}

function frameAt(t) {
  if (!run) return null;
  return sampleAt(run, t * 1000);
}

function motionDir(t, cur) {
  const a = sampleAt(run, Math.max(0, (t - 0.06)) * 1000);
  const b = sampleAt(run, (t + 0.06) * 1000);
  if (a && b) {
    const dx = b.pos[0] - a.pos[0], dz = b.pos[2] - a.pos[2];
    const l = Math.hypot(dx, dz);
    if (l > 0.05) return [dx / l, 0, dz / l];
  }
  const f = quatForward(cur.quat);
  const fl = Math.hypot(f[0], f[2]) || 1;
  return [f[0] / fl, 0, f[2] / fl];
}

function render() {
  resize();
  const w = canvas.width, h = canvas.height;
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);

  const cur = frameAt(play.t);
  if (!cur) return;
  const fwd = motionDir(play.t, cur);
  const carPos = [cur.pos[0], cur.pos[1], cur.pos[2]];

  if (view.mode === "chase") {
    camPos = [carPos[0] - fwd[0] * view.dist, carPos[1] + 5.2, carPos[2] - fwd[2] * view.dist];
    camTarget = [carPos[0] + fwd[0] * 4, carPos[1] + 0.9, carPos[2] + fwd[2] * 4];
  } else if (view.mode === "top") {
    camPos = [carPos[0] + 0.1, carPos[1] + 34, carPos[2] + 0.1];
    camTarget = [carPos[0], carPos[1], carPos[2]];
  } else {
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    camPos = [carPos[0] + view.dist * 1.25 * cy * cp, carPos[1] + view.dist * 1.25 * sp + 3, carPos[2] + view.dist * 1.25 * sy * cp];
    camTarget = [carPos[0], carPos[1] + 0.8, carPos[2]];
  }

  const proj = m4.perspective((58 * Math.PI) / 180, w / h, 0.4, 1400);
  const viewM = m4.lookAt(camPos, camTarget, [0, 1, 0]);
  const vp = m4.mul(proj, viewM);

  drawMesh(trackMesh, m4.ident(), vp);
  drawMesh(markerMesh, m4.ident(), vp);


  if (best && best !== run) {
    const g = sampleAt(best, play.t * 1000);
    if (g) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      const gm = m4.fromPosQuatScale(g.pos, g.quat, [1, 1, 1]);
      drawMesh(carMesh, gm, vp, [0.45, 0.85, 1.1], 0.32);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
  }

  const carM = m4.fromPosQuatScale(carPos, cur.quat, [1, 1, 1]);
  drawMesh(carMesh, carM, vp);
  if (new URLSearchParams(location.search).has("nodepth")) gl.enable(gl.DEPTH_TEST);
  gl.bindVertexArray(null);

  $("hudTime").textContent = (play.t).toFixed(3);
  $("hudSpeed").innerHTML = `${Math.round(cur.speed)}<span style="font-size:11px;color:#8b93a5"> km/h</span>`;
  $("tNow").textContent = `${play.t.toFixed(3)}s`;

  const dur = run.duration;
  const pct = dur > 0 ? Math.min(1, play.t / dur) : 0;
  $("fill").style.width = `${pct * 100}%`;
  $("knob").style.left = `${pct * 100}%`;
  drawTrace(run, play.t);
}

// ---------- speed trace ----------
const traceCanvas = $("trace");
const tctx = traceCanvas.getContext("2d");
function drawTrace(r, t) {
  const w = traceCanvas.width, h = traceCanvas.height;
  tctx.clearRect(0, 0, w, h);
  const n = r.samples.length / STRIDE;
  if (n < 2) return;
  let maxV = 1;
  for (let i = 0; i < n; i++) maxV = Math.max(maxV, r.samples[i * STRIDE + 8]);
  const dur = r.duration || 1;
  tctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (r.samples[i * STRIDE] / 1000 / dur) * w;
    const y = h - 6 - (r.samples[i * STRIDE + 8] / maxV) * (h - 16);
    i ? tctx.lineTo(x, y) : tctx.moveTo(x, y);
  }
  tctx.strokeStyle = "rgba(255,210,63,.85)";
  tctx.lineWidth = 2;
  tctx.stroke();
  const cx = Math.min(w, (t / dur) * w);
  tctx.beginPath();
  tctx.moveTo(cx, 0);
  tctx.lineTo(cx, h);
  tctx.strokeStyle = "rgba(255,255,255,.35)";
  tctx.lineWidth = 1;
  tctx.stroke();
  tctx.fillStyle = "rgba(139,147,165,.9)";
  tctx.font = "18px 'JetBrains Mono', monospace";
  tctx.fillText(`${Math.round(maxV)} km/h`, 6, 20);
}

// ---------- loop ----------
let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (play.playing && run) {
    play.t += dt * play.rate;
    if (play.t >= run.duration) { play.t = run.duration; setPlaying(false); }
  }
  render();
  requestAnimationFrame(tick);
}

function setPlaying(p) {
  play.playing = p;
  $("playIcon").setAttribute("d", p ? "M4 2.5h3.5v11H4zM8.5 2.5H12v11H8.5z" : "M4 2.5v11l9-5.5z");
}

// ---------- data loading ----------
async function loadTrack(name) {
  if (track === name) return;
  const g = await (await fetch(`${DATA}/tracks/${name}.json`)).json();
  track = name;
  trackMesh = makeMesh(g.positions, g.normals, g.colors);
  const P = [], N = [], C = [];
  const post = (x, y, z, color, hgt = 6) => {
    const b = box(0.6, hgt, 0.6, color, [0, hgt / 2, 0]);
    for (let i = 0; i < b.P.length; i += 3) { P.push(b.P[i] + x, b.P[i + 1] + y, b.P[i + 2] + z); N.push(b.N[i], b.N[i + 1], b.N[i + 2]); C.push(b.C[i], b.C[i + 1], b.C[i + 2]); }
  };
  for (const c of g.markers.checkpoints || []) post(c[0], c[1], c[2], [0.2, 0.85, 1]);
  if (g.markers.start) post(g.markers.start[0], g.markers.start[1], g.markers.start[2], [0.5, 1, 0.5]);
  if (g.markers.finish) post(g.markers.finish[0], g.markers.finish[1], g.markers.finish[2], [1, 0.85, 0.2], 7.5);
  markerMesh = P.length ? makeMesh(P, N, C) : null;
}

async function loadRun(meta) {
  $("loading").classList.remove("hidden");
  await loadTrack(meta.track);
  const r = await (await fetch(`${DATA}/runs/${meta.id}.json`)).json();
  const n = r.samples.length / STRIDE;
  r.duration = (n ? r.samples[(n - 1) * STRIDE] : 0) / 1000;
  r.meta = meta;
  run = r;
  play.t = 0;
  setPlaying(true);
  $("tEnd").textContent = `${r.duration.toFixed(3)}s`;
  $("hudCp").textContent = `${r.maxCp} cp`;
  $("loading").classList.add("hidden");
  document.querySelectorAll(".run").forEach((el) => el.classList.toggle("active", el.dataset.id === meta.id));
}

function fmtTime(ms) {
  if (ms == null) return "DNF";
  return `${(ms / 1000).toFixed(3)}s`;
}

function buildList() {
  const el = $("runs");
  const bestTime = Math.min(...manifest.runs.filter((r) => r.finished && r.timeMs).map((r) => r.timeMs));
  el.innerHTML = "";
  manifest.runs.forEach((r, i) => {
    const btn = document.createElement("button");
    btn.className = "run" + (r.timeMs === bestTime ? " best" : "");
    btn.dataset.id = r.id;
    const status = r.finished ? "" : '<span class="badge">partial</span>';
    btn.innerHTML = `<span class="rank">${String(i + 1).padStart(2, "0")}</span><span class="lbl">${r.label}</span><span class="tm">${fmtTime(r.timeMs)}${status}</span>`;
    btn.onclick = () => loadRun(r);
    el.appendChild(btn);
  });
  $("runCount").textContent = `${manifest.runs.length} runs`;
  $("foot").innerHTML = `best <code>${fmtTime(bestTime)}</code> · ${manifest.runs.length} re-simulated runs<br>built ${new Date(manifest.generatedAt).toLocaleDateString()}`;
}

async function init() {
  manifest = await (await fetch(`${DATA}/manifest.json`)).json();
  buildList();
  const runParam = new URLSearchParams(location.search).get("run");
  const finished = manifest.runs.filter((r) => r.finished && r.timeMs);
  const bestMeta = finished[0] || manifest.runs[0];
  const first = manifest.runs.find((r) => r.id === runParam) || bestMeta;
  if (bestMeta && bestMeta !== first) {
    await loadTrack(bestMeta.track);
    best = await (await fetch(`${DATA}/runs/${bestMeta.id}.json`)).json();
  }
  await loadRun(first);
}

// ---------- ui wiring ----------
$("play").onclick = () => { if (run && play.t >= run.duration) play.t = 0; setPlaying(!play.playing); };
$("rate").onchange = (e) => { play.rate = parseFloat(e.target.value); };
$("bar").addEventListener("click", (e) => {
  if (!run) return;
  const box = $("bar").getBoundingClientRect();
  const k = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
  play.t = k * run.duration;
});
document.querySelectorAll(".cam button").forEach((b) => {
  b.onclick = () => {
    view.mode = b.dataset.mode;
    document.querySelectorAll(".cam button").forEach((x) => x.classList.toggle("on", x === b));
  };
});
let drag = null;
canvas.addEventListener("pointerdown", (e) => { if (view.mode === "orbit") drag = { x: e.clientX, y: e.clientY }; });
window.addEventListener("pointerup", () => (drag = null));
window.addEventListener("pointermove", (e) => {
  if (!drag) return;
  view.yaw += (e.clientX - drag.x) * 0.008;
  view.pitch = Math.min(1.45, Math.max(-0.2, view.pitch + (e.clientY - drag.y) * 0.006));
  drag = { x: e.clientX, y: e.clientY };
});
canvas.addEventListener("wheel", (e) => { view.dist = Math.min(60, Math.max(5, view.dist + e.deltaY * 0.02)); e.preventDefault(); }, { passive: false });
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); if (run && play.t >= run.duration) play.t = 0; setPlaying(!play.playing); }
  if (e.code === "ArrowRight" && run) play.t = Math.min(run.duration, play.t + 0.5);
  if (e.code === "ArrowLeft" && run) play.t = Math.max(0, play.t - 0.5);
});

init().catch((e) => {
  console.error(e);
  $("loading").textContent = `failed to load replay data: ${e.message}`;
});
requestAnimationFrame(tick);

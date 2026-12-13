import fs from "node:fs";
import path from "node:path";
import http from "node:http";
import { spawn } from "node:child_process";
import { PolyTrackSim } from "../sim/engine.mjs";
import { ReplayRecorder } from "../sim/replay.mjs";
import { PART_SIZE, ROTATION_QUATERNIONS } from "../sim/track.mjs";
import { TrackCenterline } from "../sim/geometry.mjs";

const VERSION = process.env.POLYTRACK_VERSION || "0.6.3";
const VENDOR_DIR = path.resolve("vendor/polytrack", VERSION);

function printUsage() {
  console.log(`Usage: node scripts/viewer.mjs <path-to-.replay-file> [options]

Options:
  --ghost <path>           Optional second .replay file to race/compare side-by-side
  --track <name-or-path>   Track name (e.g. summer1) or .track file path (default: summer1)
  --port <port>            Local HTTP server port (default: 4173)
  --no-open                Do not automatically open Chrome
  -h, --help               Show this help message`);
}

function parseArgs(argv) {
  const args = argv.slice(2);
  let replayPath = null;
  let ghostPath = null;
  let trackArg = "summer1";
  let port = 4173;
  let noOpen = false;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "-h" || arg === "--help") {
      printUsage();
      process.exit(0);
    } else if (arg === "--no-open") {
      noOpen = true;
    } else if (arg === "--ghost") {
      if (i + 1 >= args.length) throw new Error("--ghost requires a value");
      ghostPath = args[++i];
    } else if (arg.startsWith("--ghost=")) {
      ghostPath = arg.slice("--ghost=".length);
    } else if (arg === "--track") {
      if (i + 1 >= args.length) throw new Error("--track requires a value");
      trackArg = args[++i];
    } else if (arg.startsWith("--track=")) {
      trackArg = arg.slice("--track=".length);
    } else if (arg === "--port") {
      if (i + 1 >= args.length) throw new Error("--port requires a value");
      port = Number(args[++i]);
    } else if (arg.startsWith("--port=")) {
      port = Number(arg.slice("--port=".length));
    } else if (arg.startsWith("-")) {
      throw new Error(`Unknown option: ${arg}`);
    } else if (!replayPath) {
      replayPath = arg;
    } else {
      throw new Error(`Unexpected argument: ${arg}`);
    }
  }

  if (!replayPath) {
    printUsage();
    process.exit(1);
  }
  if (!Number.isInteger(port) || port < 0 || port > 65535) {
    throw new Error(`Invalid port: ${port}`);
  }

  return { replayPath, ghostPath, trackArg, port, noOpen };
}

function resolveTrack(trackArg) {
  const direct = path.resolve(trackArg);
  if (fs.existsSync(direct) && fs.statSync(direct).isFile()) {
    return {
      trackName: path.basename(direct, ".track"),
      trackPath: direct,
    };
  }
  const cleanName = trackArg.replace(/\.track$/, "");
  const official = path.join(VENDOR_DIR, "tracks", "official", `${cleanName}.track`);
  if (fs.existsSync(official) && fs.statSync(official).isFile()) {
    return {
      trackName: cleanName,
      trackPath: official,
    };
  }
  throw new Error(`Track not found: ${trackArg} (checked ${direct} and ${official})`);
}

function round2(n) {
  return Math.round(n * 100) / 100;
}

function round3(n) {
  return Math.round(n * 1000) / 1000;
}

function round4(n) {
  return Math.round(n * 10000) / 10000;
}

function applyQuat(vx, vy, vz, q) {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function controlsEqual(a, b) {
  return (
    a.up === b.up &&
    a.right === b.right &&
    a.down === b.down &&
    a.left === b.left &&
    a.reset === b.reset
  );
}

function simulateReplay(sim, track, replayString, centerline = null, sampleInterval = 16) {
  const toggles = ReplayRecorder.deserialize(replayString);
  let lastToggleFrame = 0;
  for (const arr of Object.values(toggles)) {
    if (arr.length > 0) {
      const last = arr[arr.length - 1];
      if (last > lastToggleFrame) lastToggleFrame = last;
    }
  }
  const maxFrames = Math.min(180000, Math.max(lastToggleFrame + 12000, 30000));

  const carId = sim.createCar(track);
  const samples = [];
  let frame = 0;
  let maxSpeedKmh = 0;
  let maxCp = 0;
  let finished = false;
  let finishFrames = null;
  let clIdx = 0;
  let maxProg = 0;

  function projectProg(pos) {
    if (!centerline) return 0;
    const p = centerline.project(pos.x, pos.y, pos.z, clIdx);
    clIdx = p.index;
    if (p.progressMeters > maxProg) maxProg = p.progressMeters;
    return round2(maxProg);
  }

  try {
    // Capture frame 0
    const s0 = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, 0), 1, maxFrames);
    frame = s0.frames;
    const c0 = ReplayRecorder.getControlsAtFrame(toggles, 0);
    samples.push({
      frames: s0.frames,
      pos: [round3(s0.position.x), round3(s0.position.y), round3(s0.position.z)],
      quat: [
        round4(s0.quaternion.x),
        round4(s0.quaternion.y),
        round4(s0.quaternion.z),
        round4(s0.quaternion.w),
      ],
      speedKmh: round2(s0.speedKmh),
      steering: round3(s0.steering),
      wheelContact: s0.wheelContact.map((wc) => wc != null),
      wheelSkid: s0.wheelSkidInfo.map((v) => round3(v)),
      controls: c0,
      cp: s0.nextCheckpointIndex,
      prog: projectProg(s0.position),
      hasFinished: s0.hasFinished,
      finishFrames: s0.finishFrames,
    });

    while (!finished && frame < maxFrames) {
      const targetFrame = Math.min(frame + sampleInterval, maxFrames);
      let state = null;
      let lastCtrl = null;

      while (frame < targetFrame) {
        const ctrl = ReplayRecorder.getControlsAtFrame(toggles, frame);
        // Batch consecutive frames with identical controls up to targetFrame
        let run = 1;
        while (frame + run < targetFrame) {
          const nextCtrl = ReplayRecorder.getControlsAtFrame(toggles, frame + run);
          if (!controlsEqual(ctrl, nextCtrl)) break;
          run++;
        }
        state = sim.step(carId, ctrl, run, maxFrames);
        lastCtrl = ctrl;
        frame = state.frames;
        if (state.speedKmh > maxSpeedKmh) maxSpeedKmh = state.speedKmh;
        if (state.nextCheckpointIndex > maxCp) maxCp = state.nextCheckpointIndex;
        if (state.hasFinished) {
          finished = true;
          finishFrames = state.finishFrames ?? state.frames;
          break;
        }
        if (state.actualTicks < run) break;
      }

      if (state) {
        samples.push({
          frames: state.frames,
          pos: [round3(state.position.x), round3(state.position.y), round3(state.position.z)],
          quat: [
            round4(state.quaternion.x),
            round4(state.quaternion.y),
            round4(state.quaternion.z),
            round4(state.quaternion.w),
          ],
          speedKmh: round2(state.speedKmh),
          steering: round3(state.steering),
          wheelContact: state.wheelContact.map((wc) => wc != null),
          wheelSkid: state.wheelSkidInfo.map((v) => round3(v)),
          controls: lastCtrl || { up: false, right: false, down: false, left: false, reset: false },
          cp: state.nextCheckpointIndex,
          prog: projectProg(state.position),
          hasFinished: state.hasFinished,
          finishFrames: state.finishFrames,
        });
      }
    }
  } finally {
    sim.deleteCar(carId);
  }

  return {
    samples,
    summary: {
      totalFrames: frame,
      finished,
      finishFrames,
      maxSpeedKmh: round2(maxSpeedKmh),
      maxCp,
    },
  };
}

function extractTrackGeometry(track, partMetaById) {
  const positions = [];
  const colors = [];
  const normals = [];
  const checkpoints = [];
  let startMarker = null;
  let finishMarker = null;

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  for (const p of track.parts) {
    const meta = partMetaById.get(p.id);
    if (!meta) continue;
    const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
    const ox = p.x * PART_SIZE;
    const oy = p.y * PART_SIZE;
    const oz = p.z * PART_SIZE;

    if (meta.startOffset) {
      const so = applyQuat(meta.startOffset[0], meta.startOffset[1], meta.startOffset[2], q);
      startMarker = [round2(so[0] + ox), round2(so[1] + oy), round2(so[2] + oz)];
    }
    if (meta.detector) {
      const dc = applyQuat(meta.detector.center[0], meta.detector.center[1], meta.detector.center[2], q);
      const pos = [round2(dc[0] + ox), round2(dc[1] + oy), round2(dc[2] + oz)];
      if (meta.detector.type === 0) {
        checkpoints.push({ order: p.checkpointOrder ?? checkpoints.length, pos });
      } else if (meta.detector.type === 1) {
        finishMarker = pos;
      }
    }

    const verts = meta.vertices;
    for (let i = 0; i + 8 < verts.length; i += 9) {
      const a = applyQuat(verts[i], verts[i + 1], verts[i + 2], q);
      const b = applyQuat(verts[i + 3], verts[i + 4], verts[i + 5], q);
      const c = applyQuat(verts[i + 6], verts[i + 7], verts[i + 8], q);

      const ax = a[0] + ox,
        ay = a[1] + oy,
        az = a[2] + oz;
      const bx = b[0] + ox,
        by = b[1] + oy,
        bz = b[2] + oz;
      const cx = c[0] + ox,
        cy = c[1] + oy,
        cz = c[2] + oz;

      const e1x = bx - ax,
        e1y = by - ay,
        e1z = bz - az;
      const e2x = cx - ax,
        e2y = cy - ay,
        e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const mag = Math.hypot(nx, ny, nz);
      if (mag < 1e-4) continue;

      const unx = nx / mag;
      const uny = ny / mag;
      const unz = nz / mag;

      // Color by surface orientation & special part type
      let r, g, bl;
      if (meta.detector?.type === 1 && uny > 0.25) {
        // Finish zone
        r = 0.16;
        g = 0.72;
        bl = 0.45;
      } else if (meta.detector?.type === 0 && uny > 0.25) {
        // Checkpoint zone
        r = 0.92;
        g = 0.68;
        bl = 0.18;
      } else if (uny > 0.25) {
        // Drivable asphalt / road surface
        r = 0.22;
        g = 0.26;
        bl = 0.34;
      } else {
        // Walls / curbs / undersides
        r = 0.48;
        g = 0.54;
        bl = 0.64;
      }

      positions.push(
        round2(ax),
        round2(ay),
        round2(az),
        round2(bx),
        round2(by),
        round2(bz),
        round2(cx),
        round2(cy),
        round2(cz)
      );
      for (let k = 0; k < 3; k++) {
        normals.push(round3(unx), round3(uny), round3(unz));
        colors.push(r, g, bl);
      }

      for (const [vx, vy, vz] of [
        [ax, ay, az],
        [bx, by, bz],
        [cx, cy, cz],
      ]) {
        if (vx < minX) minX = vx;
        if (vy < minY) minY = vy;
        if (vz < minZ) minZ = vz;
        if (vx > maxX) maxX = vx;
        if (vy > maxY) maxY = vy;
        if (vz > maxZ) maxZ = vz;
      }
    }
  }

  checkpoints.sort((a, b) => a.order - b.order);

  let centerline = [];
  try {
    const cl = new TrackCenterline(track, partMetaById);
    centerline = cl.points.map((w) => [round2(w.x), round2(w.y + 0.35), round2(w.z)]);
  } catch {
    centerline = [];
  }

  return {
    positions,
    normals,
    colors,
    triCount: positions.length / 9,
    centerline,
    markers: {
      start: startMarker,
      checkpoints: checkpoints.map((c) => c.pos),
      finish: finishMarker,
    },
    bounds: {
      min: [round2(minX), round2(minY), round2(minZ)],
      max: [round2(maxX), round2(maxY), round2(maxZ)],
    },
  };
}

function buildViewerHtml() {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>PolyTrackEngine 3D Replay Viewer</title>
<style>
  :root {
    --bg: #070b14;
    --panel: rgba(11, 17, 30, 0.80);
    --panel-soft: rgba(255, 255, 255, 0.045);
    --border: rgba(148, 163, 184, 0.18);
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #3b82f6;
    --good: #10b981;
    --warn: #f59e0b;
    --danger: #f43f5e;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  #gl { width: 100%; height: 100%; display: block; cursor: grab; }
  #gl:active { cursor: grabbing; }
  .hud-card {
    position: fixed; z-index: 10; background: var(--panel);
    border: 1px solid var(--border); border-radius: 14px;
    backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
  }
  #top-bar {
    top: 14px; left: 14px; padding: 8px 12px;
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap; max-width: calc(100vw - 28px);
  }
  .brand {
    display: flex; align-items: center; gap: 8px; padding-right: 10px;
    border-right: 1px solid var(--border);
  }
  .badge {
    background: linear-gradient(135deg, #2563eb, #06b6d4); color: #fff;
    font-weight: 800; font-size: 10px; letter-spacing: 0.08em;
    padding: 4px 8px; border-radius: 7px; text-transform: uppercase;
  }
  .title { font-weight: 700; font-size: 13px; line-height: 1.2; }
  .sub { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  button, select {
    background: var(--panel-soft); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: background 0.14s, border-color 0.14s, transform 0.08s;
  }
  select { max-width: 195px; text-overflow: ellipsis; }
  select option { background: #0b1120; color: var(--text); }
  button:hover, select:hover { background: rgba(255,255,255,0.12); border-color: rgba(148,163,184,0.35); }
  button:active { transform: scale(0.97); }
  button.active { background: rgba(59,130,246,0.28); border-color: rgba(96,165,250,0.75); color: #fff; }
  button.good-pill.active { background: rgba(16,185,129,0.22); border-color: rgba(16,185,129,0.65); color: #6ee7b7; }
  .picker-group { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); font-weight: 600; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .dot.primary { background: #ef4444; box-shadow: 0 0 8px rgba(239,68,68,0.7); }
  .dot.ghost { background: #22d3ee; box-shadow: 0 0 8px rgba(34,211,238,0.7); }

  #telemetry {
    top: 72px; right: 14px; padding: 14px; width: 256px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .hero-timer {
    display: flex; flex-direction: column; align-items: flex-end; gap: 4px;
    padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }
  .timer-top { width: 100%; display: flex; justify-content: space-between; align-items: baseline; }
  .timer-big {
    font-size: 28px; font-weight: 800; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums; line-height: 1;
  }
  .gap-pill {
    font-size: 12px; font-weight: 800; font-variant-numeric: tabular-nums;
    padding: 3px 8px; border-radius: 999px;
    background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.35); color: var(--good);
  }
  .gap-pill.behind {
    background: rgba(244,63,94,0.14); border-color: rgba(244,63,94,0.38); color: var(--danger);
  }
  .speed-block { display: flex; flex-direction: column; gap: 5px; }
  .stat-row { display: flex; justify-content: space-between; align-items: baseline; }
  .stat-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; font-weight: 700; }
  .stat-val { font-size: 18px; font-weight: 800; font-variant-numeric: tabular-nums; }
  .speed-bar { height: 5px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
  .speed-fill { height: 100%; width: 0%; border-radius: 999px; background: linear-gradient(90deg, #3b82f6, #06b6d4, #10b981); transition: width 0.04s linear; }

  .splits-box {
    display: flex; flex-direction: column; gap: 4px;
    padding-top: 8px; border-top: 1px solid var(--border);
  }
  .split-row {
    display: grid; grid-template-columns: 44px 1fr auto; align-items: center; gap: 6px;
    padding: 4px 6px; border-radius: 7px; font-size: 11px; font-variant-numeric: tabular-nums;
    background: rgba(255,255,255,0.03); cursor: pointer; transition: background 0.12s;
  }
  .split-row:hover { background: rgba(255,255,255,0.09); }
  .split-name { color: var(--muted); font-weight: 700; font-size: 10px; }
  .split-time { font-weight: 700; color: var(--text); }
  .split-delta { font-weight: 700; font-size: 10.5px; }

  .input-wheels-row {
    display: grid; grid-template-columns: auto 1fr; gap: 10px; align-items: center;
    padding-top: 8px; border-top: 1px solid var(--border);
  }
  .keys { display: grid; grid-template-columns: repeat(3, 26px); gap: 3px; }
  .key {
    height: 24px; display: flex; align-items: center; justify-content: center;
    border-radius: 6px; font-size: 10.5px; font-weight: 700;
    background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--muted);
  }
  .key.on { background: var(--accent); color: #fff; border-color: #60a5fa; box-shadow: 0 0 10px rgba(59,130,246,0.45); }
  .key.reset.on { background: var(--danger); border-color: #fb7185; }
  .wheels { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }
  .wheel {
    background: rgba(255,255,255,0.035); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 5px; font-size: 9.5px; color: var(--muted);
  }
  .wheel-bar { height: 3px; border-radius: 2px; background: rgba(255,255,255,0.1); margin-top: 3px; overflow: hidden; }
  .wheel-fill { height: 100%; width: 0%; background: var(--good); transition: width 0.05s; }

  #controls-bar {
    bottom: 14px; left: 50%; transform: translateX(-50%);
    width: min(880px, calc(100vw - 28px)); padding: 10px 14px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .scrubber-wrap { position: relative; display: flex; align-items: center; width: 100%; height: 22px; }
  #scrubber { width: 100%; accent-color: var(--accent); cursor: pointer; margin: 0; position: relative; z-index: 2; }
  #cp-markers { position: absolute; left: 6px; right: 6px; top: 0; bottom: 0; pointer-events: none; z-index: 1; }
  .cp-tick {
    position: absolute; top: 2px; bottom: 2px; width: 2px; border-radius: 2px;
    background: rgba(250, 204, 21, 0.85); transform: translateX(-50%);
  }
  .ctrl-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; justify-content: space-between; }
  .ctrl-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .hint { font-size: 10.5px; color: var(--muted); opacity: 0.8; }
  #loading {
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: var(--bg); z-index: 100; font-size: 14px; font-weight: 600; color: var(--muted);
  }
</style>
</head>
<body>
<div id="loading">Loading 3D track &amp; simulation telemetry...</div>
<canvas id="gl"></canvas>

<div id="top-bar" class="hud-card">
  <div class="brand">
    <span class="badge">PolyTrack</span>
    <div>
      <div class="title" id="hdr-title">Replay Viewer</div>
      <div class="sub" id="hdr-sub">—</div>
    </div>
  </div>
  <label class="picker-group">
    <span class="dot primary"></span>
    <select id="primary-select" title="Primary Replay"></select>
  </label>
  <label class="picker-group">
    <span class="dot ghost"></span>
    <select id="ghost-select" title="Ghost Replay"><option value="none">(No Ghost)</option></select>
  </label>
  <button id="refresh-btn" title="Refresh replay list">↻</button>
  <button id="auto-pb-btn" class="good-pill active" title="Auto-load new PB replays">Auto-PB</button>
  <button id="cam-btn" title="Toggle Follow / Orbit camera (C)">Follow</button>
  <button id="copy-btn" title="Copy replay string to clipboard">Copy</button>
</div>

<div id="telemetry" class="hud-card">
  <div class="hero-timer">
    <div class="timer-top">
      <span class="stat-label" id="t-cp">CP 0/0</span>
      <span class="gap-pill" id="t-ghost" style="display:none">-0.000s</span>
    </div>
    <div class="timer-big" id="t-time">00.000s</div>
  </div>
  <div class="speed-block">
    <div class="stat-row">
      <span class="stat-label">Speed</span>
      <span class="stat-val" id="t-speed">0 km/h</span>
    </div>
    <div class="speed-bar"><div class="speed-fill" id="speed-fill"></div></div>
  </div>
  <div class="splits-box" id="splits-box"></div>
  <div class="input-wheels-row">
    <div class="keys">
      <div></div><div class="key" id="k-up">W</div><div class="key reset" id="k-reset">R</div>
      <div class="key" id="k-left">A</div><div class="key" id="k-down">S</div><div class="key" id="k-right">D</div>
    </div>
    <div class="wheels">
      <div class="wheel">FL <span id="w0-txt"></span><div class="wheel-bar"><div class="wheel-fill" id="w0-bar"></div></div></div>
      <div class="wheel">FR <span id="w1-txt"></span><div class="wheel-bar"><div class="wheel-fill" id="w1-bar"></div></div></div>
      <div class="wheel">RL <span id="w2-txt"></span><div class="wheel-bar"><div class="wheel-fill" id="w2-bar"></div></div></div>
      <div class="wheel">RR <span id="w3-txt"></span><div class="wheel-bar"><div class="wheel-fill" id="w3-bar"></div></div></div>
    </div>
  </div>
</div>

<div id="controls-bar" class="hud-card">
  <div class="scrubber-wrap">
    <div id="cp-markers"></div>
    <input id="scrubber" type="range" min="0" max="100" value="0" step="1" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-group">
      <button id="play-btn">Pause</button>
      <button id="restart-btn" title="Restart (R)">↺</button>
      <button id="step-back-btn" title="Back 50ms (←)">−50ms</button>
      <button id="step-fwd-btn" title="Forward 50ms (→)">+50ms</button>
      <button class="spd-btn" data-spd="0.25">0.25×</button>
      <button class="spd-btn" data-spd="0.5">0.5×</button>
      <button class="spd-btn active" data-spd="1">1×</button>
      <button class="spd-btn" data-spd="2">2×</button>
    </div>
    <div class="ctrl-group">
      <span class="sub" id="t-frame">0 / 0 ms</span>
      <span class="hint">Space · C Cam · R Reset · ←/→ Step</span>
    </div>
  </div>
</div>

<script>
(() => {
  // Minimal 4x4 matrix helpers (column-major for WebGL)
  function mat4Identity() {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  }
  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }
  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    const m = new Float32Array(16);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = -1;
    m[14] = 2 * far * near * nf;
    return m;
  }
  function mat4LookAt(eye, center, up) {
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    const m = new Float32Array(16);
    m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
    m[4] = xy; m[5] = yy; m[6] = yz; m[7] = 0;
    m[8] = xz; m[9] = yz ? yz : 0; m[9] = yz; m[10] = zz; m[11] = 0;
    m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    m[15] = 1;
    return m;
  }
  function mat4FromPosQuatScale(pos, q, scale) {
    const [x, y, z, w] = q;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    const [sx, sy, sz] = scale;
    const m = new Float32Array(16);
    m[0] = (1 - (yy + zz)) * sx; m[1] = (xy + wz) * sx; m[2] = (xz - wy) * sx;
    m[4] = (xy - wz) * sy; m[5] = (1 - (xx + zz)) * sy; m[6] = (yz + wx) * sy;
    m[8] = (xz + wy) * sz; m[9] = (yz - wx) * sz; m[10] = (1 - (xx + yy)) * sz;
    m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2]; m[15] = 1;
    return m;
  }
  function forwardFromQuat(q) {
    const [qx, qy, qz, qw] = q;
    return [
      2 * (qx * qz + qw * qy),
      2 * (qy * qz - qw * qx),
      1 - 2 * (qx * qx + qy * qy),
    ];
  }

  function buildBoxMesh(w, h, l, color) {
    const hw = w / 2, hh = h / 2, hl = l / 2;
    const faces = [
      // +Y top
      [[-hw, hh, -hl], [-hw, hh, hl], [hw, hh, hl], [hw, hh, -hl], [0, 1, 0]],
      // -Y bottom
      [[-hw, -hh, hl], [-hw, -hh, -hl], [hw, -hh, -hl], [hw, -hh, hl], [0, -1, 0]],
      // +Z front
      [[-hw, -hh, hl], [hw, -hh, hl], [hw, hh, hl], [-hw, hh, hl], [0, 0, 1]],
      // -Z back
      [[hw, -hh, -hl], [-hw, -hh, -hl], [-hw, hh, -hl], [hw, hh, -hl], [0, 0, -1]],
      // +X right
      [[hw, -hh, hl], [hw, -hh, -hl], [hw, hh, -hl], [hw, hh, hl], [1, 0, 0]],
      // -X left
      [[-hw, -hh, -hl], [-hw, -hh, hl], [-hw, hh, hl], [-hw, hh, -hl], [-1, 0, 0]],
    ];
    const pos = [], norm = [], col = [];
    for (const [p0, p1, p2, p3, n] of faces) {
      for (const p of [p0, p1, p2, p0, p2, p3]) {
        pos.push(p[0], p[1], p[2]);
        norm.push(n[0], n[1], n[2]);
        col.push(color[0], color[1], color[2]);
      }
    }
    return { pos, norm, col };
  }

  function mergeMeshes(meshes) {
    const pos = [], norm = [], col = [];
    for (const m of meshes) {
      pos.push(...m.pos);
      norm.push(...m.norm);
      col.push(...m.col);
    }
    return {
      pos: new Float32Array(pos),
      norm: new Float32Array(norm),
      col: new Float32Array(col),
      count: pos.length / 3,
    };
  }

  function translateMesh(m, dx, dy, dz) {
    const pos = m.pos.slice();
    for (let i = 0; i < pos.length; i += 3) {
      pos[i] += dx; pos[i + 1] += dy; pos[i + 2] += dz;
    }
    return { pos, norm: m.norm, col: m.col };
  }

  function createCarGeometry(bodyColor, accentColor) {
    const chassis = translateMesh(buildBoxMesh(1.55, 0.42, 3.6, bodyColor), 0, 0.35, 0);
    const cockpit = translateMesh(buildBoxMesh(0.95, 0.34, 1.3, [0.12, 0.16, 0.24]), 0, 0.68, -0.15);
    const frontWing = translateMesh(buildBoxMesh(1.85, 0.12, 0.45, accentColor), 0, 0.18, 1.85);
    const rearWing = translateMesh(buildBoxMesh(1.85, 0.14, 0.42, accentColor), 0, 0.85, -1.75);
    const wheelColor = [0.09, 0.1, 0.13];
    const wFL = translateMesh(buildBoxMesh(0.32, 0.56, 0.62, wheelColor), -0.88, 0.28, 1.15);
    const wFR = translateMesh(buildBoxMesh(0.32, 0.56, 0.62, wheelColor), 0.88, 0.28, 1.15);
    const wRL = translateMesh(buildBoxMesh(0.36, 0.6, 0.68, wheelColor), -0.9, 0.3, -1.15);
    const wRR = translateMesh(buildBoxMesh(0.36, 0.6, 0.68, wheelColor), 0.9, 0.3, -1.15);
    return mergeMeshes([chassis, cockpit, frontWing, rearWing, wFL, wFR, wRL, wRR]);
  }

  async function init() {
    let data = await (await fetch("/__replay_data.json")).json();
    document.getElementById("loading").style.display = "none";

    const canvas = document.getElementById("gl");
    const gl = canvas.getContext("webgl2", { antialias: true });
    if (!gl) {
      alert("WebGL2 is required for 3D viewer.");
      return;
    }

    const vsSrc = \`#version 300 es
      layout(location=0) in vec3 aPos;
      layout(location=1) in vec3 aNorm;
      layout(location=2) in vec3 aCol;
      uniform mat4 uMVP;
      uniform mat4 uModel;
      out vec3 vNorm;
      out vec3 vCol;
      void main() {
        gl_Position = uMVP * vec4(aPos, 1.0);
        vNorm = mat3(uModel) * aNorm;
        vCol = aCol;
      }
    \`;
    const fsSrc = \`#version 300 es
      precision mediump float;
      in vec3 vNorm;
      in vec3 vCol;
      uniform float uAlpha;
      out vec4 outColor;
      void main() {
        vec3 n = normalize(vNorm);
        vec3 lightDir = normalize(vec3(0.45, 0.85, 0.35));
        float diff = max(dot(n, lightDir), 0.0);
        float hemi = 0.42 + 0.18 * n.y;
        vec3 col = vCol * (hemi + 0.58 * diff);
        outColor = vec4(col, uAlpha);
      }
    \`;

    function compile(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    const uMVP = gl.getUniformLocation(prog, "uMVP");
    const uModel = gl.getUniformLocation(prog, "uModel");
    const uAlpha = gl.getUniformLocation(prog, "uAlpha");

    function createVao(posArr, normArr, colArr) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const attrs = [
        [0, posArr],
        [1, normArr],
        [2, colArr],
      ];
      for (const [loc, arr] of attrs) {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, arr instanceof Float32Array ? arr : new Float32Array(arr), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      }
      return { vao, count: posArr.length / 3 };
    }

    function buildTrailVao(samples, color, yOffset) {
      if (!samples || samples.length < 2) return null;
      const tPos = [], tNorm = [], tCol = [];
      for (const s of samples) {
        tPos.push(s.pos[0], s.pos[1] + yOffset, s.pos[2]);
        tNorm.push(0, 1, 0);
        tCol.push(color[0], color[1], color[2]);
      }
      return createVao(tPos, tNorm, tCol);
    }

    const trackVao = createVao(data.track.positions, data.track.normals, data.track.colors);
    const carGeom = createCarGeometry([0.95, 0.22, 0.22], [0.98, 0.85, 0.2]);
    const carVao = createVao(carGeom.pos, carGeom.norm, carGeom.col);
    const ghostGeom = createCarGeometry([0.12, 0.9, 1.0], [1.0, 1.0, 1.0]);
    const ghostVao = createVao(ghostGeom.pos, ghostGeom.norm, ghostGeom.col);

    // Centerline ribbon / markers
    let lineVao = null;
    if (data.track.centerline && data.track.centerline.length > 1) {
      const clPos = [], clNorm = [], clCol = [];
      for (const p of data.track.centerline) {
        clPos.push(p[0], p[1], p[2]);
        clNorm.push(0, 1, 0);
        clCol.push(0.28, 0.45, 0.72);
      }
      lineVao = createVao(clPos, clNorm, clCol);
    }

    // Playback state
    let frames = data.frames;
    let ghostFrames = data.ghostFrames;
    let maxTimeMs = frames[frames.length - 1].frames;
    let primaryTrailVao = buildTrailVao(frames, [1.0, 0.35, 0.2], 0.22);
    let ghostTrailVao = buildTrailVao(ghostFrames, [0.15, 0.92, 1.0], 0.28);
    const scrubber = document.getElementById("scrubber");
    const primarySel = document.getElementById("primary-select");
    const ghostSel = document.getElementById("ghost-select");

    let playing = true;
    let speed = 1;
    let currentMs = 0;

    function extractSplits(sampleArr) {
      if (!sampleArr || sampleArr.length === 0) return [];
      const out = [];
      let prevCp = 0;
      for (const sm of sampleArr) {
        if (sm.cp > prevCp) {
          out.push({ label: "CP" + prevCp, frames: sm.frames, speedKmh: sm.speedKmh });
          prevCp = sm.cp;
        }
        if (sm.hasFinished) {
          out.push({
            label: "FIN",
            frames: sm.finishFrames != null ? sm.finishFrames : sm.frames,
            speedKmh: sm.speedKmh,
          });
          break;
        }
      }
      return out;
    }

    function applyDataState(nextData) {
      data = nextData;
      frames = data.frames;
      ghostFrames = data.ghostFrames;
      maxTimeMs = frames[frames.length - 1].frames;
      scrubber.max = String(maxTimeMs);
      currentMs = 0;
      playing = true;
      playBtn.textContent = "Pause";
      primaryTrailVao = buildTrailVao(frames, [1.0, 0.35, 0.2], 0.22);
      ghostTrailVao = buildTrailVao(ghostFrames, [0.15, 0.92, 1.0], 0.28);

      const sum = data.summary;
      const finText = sum.finished ? (sum.finishFrames / 1000).toFixed(3) + "s" : "DNF (" + (sum.totalFrames / 1000).toFixed(2) + "s)";
      document.getElementById("hdr-title").textContent = data.replayName + " · " + data.trackName;
      document.getElementById("hdr-sub").textContent =
        finText + " · Max " + sum.maxSpeedKmh.toFixed(0) + " km/h · CP " + sum.maxCp + "/" + data.numCheckpoints;
      const ghostEl = document.getElementById("t-ghost");
      if (ghostEl) ghostEl.style.display = (ghostFrames && ghostFrames.length > 0) ? "inline-block" : "none";

      // Render clickable checkpoint splits table + scrubber ticks
      const pSplits = extractSplits(frames);
      const gSplits = extractSplits(ghostFrames);
      const gMap = new Map(gSplits.map((x) => [x.label, x]));
      const splitsBox = document.getElementById("splits-box");
      const markers = document.getElementById("cp-markers");
      if (splitsBox) {
        splitsBox.innerHTML = "";
        for (const sp of pSplits) {
          const row = document.createElement("div");
          row.className = "split-row";
          row.title = "Click to jump to " + sp.label;
          const gsp = gMap.get(sp.label);
          let deltaHtml = '<span class="split-delta" style="color:var(--muted)">' + Math.round(sp.speedKmh) + ' km/h</span>';
          if (gsp) {
            const ds = (sp.frames - gsp.frames) / 1000;
            const col = ds <= 0 ? "var(--good)" : "var(--danger)";
            deltaHtml = '<span class="split-delta" style="color:' + col + '">' + (ds <= 0 ? "-" : "+") + Math.abs(ds).toFixed(3) + 's</span>';
          }
          row.innerHTML =
            '<span class="split-name">' + sp.label + '</span>' +
            '<span class="split-time">' + (sp.frames / 1000).toFixed(3) + 's</span>' +
            deltaHtml;
          row.addEventListener("click", () => {
            currentMs = Math.min(maxTimeMs, sp.frames);
            playing = false;
            playBtn.textContent = "Play";
          });
          splitsBox.appendChild(row);
        }
      }
      if (markers) {
        markers.innerHTML = "";
        for (const sp of pSplits) {
          if (sp.label === "FIN" || maxTimeMs <= 0) continue;
          const tick = document.createElement("div");
          tick.className = "cp-tick";
          tick.style.left = Math.min(100, Math.max(0, (sp.frames / maxTimeMs) * 100)) + "%";
          markers.appendChild(tick);
        }
      }
    }

    let autoFollowPb = true;
    const autoPbBtn = document.getElementById("auto-pb-btn");
    let knownReplayMtimes = new Map();
    let initializedReplayScan = false;

    function isPbFileName(name) {
      return /(?:^|[_-])(?:pb|wr)[_-]|live_pb\.replay$/i.test(name);
    }

    async function loadPair(primaryPath, ghostPath) {
      const p = encodeURIComponent(primaryPath);
      const g = encodeURIComponent(ghostPath || "none");
      const res = await fetch("/__replay_data.json?primary=" + p + "&ghost=" + g);
      if (!res.ok) return false;
      const nextData = await res.json();
      applyDataState(nextData);
      return true;
    }

    let lastReplayListSig = "";
    let pendingReplaysForMenu = null;
    let isSwitchingReplays = false;

    function syncReplayDropdowns(replays) {
      const activePrimary = data.replayPath;
      const activeGhost = data.ghostPath || "none";
      const nextSig = replays.map((r) => r.path).join("|");

      // Never rebuild/reset <select> while the user has a dropdown focused/open or a switch is loading
      const menuOpen = isSwitchingReplays || document.activeElement === primarySel || document.activeElement === ghostSel;
      if (menuOpen) {
        pendingReplaysForMenu = replays;
        return;
      }
      pendingReplaysForMenu = null;

      // Skip DOM work completely if the list is identical (prevents 3s UI flashing/reflow!)
      if (nextSig === lastReplayListSig) {
        if (primarySel.value !== activePrimary) primarySel.value = activePrimary;
        if (ghostSel.value !== activeGhost) ghostSel.value = activeGhost;
        return;
      }
      lastReplayListSig = nextSig;

      const frag1 = document.createDocumentFragment();
      const frag2 = document.createDocumentFragment();
      const noneOpt = document.createElement("option");
      noneOpt.value = "none";
      noneOpt.textContent = "(None)";
      if (activeGhost === "none") noneOpt.selected = true;
      frag2.appendChild(noneOpt);

      for (const r of replays) {
        const opt1 = document.createElement("option");
        opt1.value = r.path;
        opt1.textContent = r.path;
        if (r.path === activePrimary) opt1.selected = true;
        frag1.appendChild(opt1);

        const opt2 = document.createElement("option");
        opt2.value = r.path;
        opt2.textContent = r.path;
        if (r.path === activeGhost) opt2.selected = true;
        frag2.appendChild(opt2);
      }
      primarySel.replaceChildren(frag1);
      ghostSel.replaceChildren(frag2);
    }

    async function refreshReplaysList(autoCheck = false) {
      let replays = [];
      try {
        const listRes = await fetch("/__replays_list.json");
        if (!listRes.ok) return;
        const json = await listRes.json();
        replays = json.replays || [];
      } catch {
        return;
      }

      const curPrimary = data.replayPath;
      const curGhost = data.ghostPath || "none";

      let updatedTarget = null;
      if (initializedReplayScan && autoCheck && autoFollowPb) {
        // 1. In-place update of currently loaded primary file
        const curEntry = replays.find((r) => r.path === curPrimary);
        const prevCurMtime = knownReplayMtimes.get(curPrimary);
        if (curEntry && prevCurMtime !== undefined && curEntry.mtimeMs > prevCurMtime) {
          updatedTarget = { primary: curPrimary, ghost: curGhost };
        }
        // 2. Brand-new or updated PB replay file (replays is sorted newest-first)
        if (!updatedTarget) {
          for (const r of replays) {
            if (!isPbFileName(r.name)) continue;
            const prevM = knownReplayMtimes.get(r.path);
            if (prevM === undefined || r.mtimeMs > prevM) {
              const nextGhost = r.path !== curPrimary ? curPrimary : curGhost;
              updatedTarget = { primary: r.path, ghost: nextGhost };
              break;
            }
          }
        }
      }

      knownReplayMtimes = new Map(replays.map((r) => [r.path, r.mtimeMs]));
      initializedReplayScan = true;

      if (updatedTarget) {
        await loadPair(updatedTarget.primary, updatedTarget.ghost);
      }

      syncReplayDropdowns(replays);
    }

    async function switchReplays() {
      const nextPrimary = primarySel.value;
      const nextGhost = ghostSel.value;
      isSwitchingReplays = true;
      primarySel.blur();
      ghostSel.blur();
      try {
        await loadPair(nextPrimary, nextGhost);
      } finally {
        isSwitchingReplays = false;
        if (pendingReplaysForMenu) syncReplayDropdowns(pendingReplaysForMenu);
      }
    }

    primarySel.addEventListener("change", switchReplays);
    ghostSel.addEventListener("change", switchReplays);
    const flushDeferredMenu = () => {
      if (pendingReplaysForMenu) syncReplayDropdowns(pendingReplaysForMenu);
    };
    primarySel.addEventListener("blur", flushDeferredMenu);
    ghostSel.addEventListener("blur", flushDeferredMenu);
    document.getElementById("refresh-btn").addEventListener("click", () => refreshReplaysList(false));
    autoPbBtn.addEventListener("click", () => {
      autoFollowPb = !autoFollowPb;
      autoPbBtn.textContent = autoFollowPb ? "Auto-PB" : "Auto-PB Off";
      autoPbBtn.classList.toggle("active", autoFollowPb);
    });
    setInterval(() => { refreshReplaysList(true); }, 3000);
    let camMode = "follow"; // follow | orbit | top
    let orbitYaw = 0.6;
    let orbitPitch = 0.45;
    let orbitDist = 35;
    const bmin = data.track.bounds.min;
    const bmax = data.track.bounds.max;
    let orbitTarget = [(bmin[0] + bmax[0]) / 2, (bmin[1] + bmax[1]) / 2, (bmin[2] + bmax[2]) / 2];

    let dragging = false;
    let lastMouse = [0, 0];
    canvas.addEventListener("mousedown", (e) => { dragging = true; lastMouse = [e.clientX, e.clientY]; });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastMouse[0];
      const dy = e.clientY - lastMouse[1];
      lastMouse = [e.clientX, e.clientY];
      if (camMode === "orbit") {
        orbitYaw -= dx * 0.007;
        orbitPitch = Math.max(0.08, Math.min(1.48, orbitPitch + dy * 0.007));
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      orbitDist = Math.max(8, Math.min(400, orbitDist * (1 + e.deltaY * 0.001)));
    }, { passive: false });

    const playBtn = document.getElementById("play-btn");
    const camBtn = document.getElementById("cam-btn");
    const copyBtn = document.getElementById("copy-btn");

    applyDataState(data);
    refreshReplaysList();

    function togglePlay() {
      playing = !playing;
      playBtn.textContent = playing ? "Pause" : "Play";
    }
    function cycleCam() {
      camMode = camMode === "follow" ? "orbit" : "follow";
      camBtn.textContent = camMode === "follow" ? "Follow" : "Orbit";
      camBtn.classList.toggle("active", camMode === "orbit");
      if (camMode === "orbit") {
        const s = sampleAtTime(frames, currentMs);
        orbitTarget = s.pos.slice();
      }
    }

    function stepMs(delta) {
      playing = false;
      playBtn.textContent = "Play";
      currentMs = Math.max(0, Math.min(maxTimeMs, currentMs + delta));
    }

    playBtn.addEventListener("click", togglePlay);
    document.getElementById("restart-btn").addEventListener("click", () => { currentMs = 0; playing = true; playBtn.textContent = "Pause"; });
    document.getElementById("step-back-btn").addEventListener("click", () => stepMs(-50));
    document.getElementById("step-fwd-btn").addEventListener("click", () => stepMs(50));
    camBtn.addEventListener("click", cycleCam);
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.replayString);
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      } catch {
        prompt("Replay string:", data.replayString);
      }
    });
    scrubber.addEventListener("input", () => { currentMs = Number(scrubber.value); });
    for (const btn of document.querySelectorAll(".spd-btn")) {
      btn.addEventListener("click", () => {
        speed = Number(btn.dataset.spd);
        document.querySelectorAll(".spd-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    }
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space") { e.preventDefault(); togglePlay(); }
      else if (e.key === "c" || e.key === "C") cycleCam();
      else if (e.key === "r" || e.key === "R") { currentMs = 0; playing = true; playBtn.textContent = "Pause"; }
      else if (e.key === "ArrowLeft") { e.preventDefault(); stepMs(-50); }
      else if (e.key === "ArrowRight") { e.preventDefault(); stepMs(50); }
    });

    function sampleAtTime(arr, ms) {
      let lo = 0, hi = arr.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >>> 1;
        if (arr[mid].frames <= ms) lo = mid;
        else hi = mid - 1;
      }
      return arr[lo];
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      gl.viewport(0, 0, canvas.width, canvas.height);
      const topBar = document.getElementById("top-bar");
      const telemetry = document.getElementById("telemetry");
      if (topBar && telemetry) {
        telemetry.style.top = Math.ceil(topBar.getBoundingClientRect().bottom + 10) + "px";
      }
    }
    window.addEventListener("resize", resize);
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(resize).observe(document.getElementById("top-bar"));
    }
    resize();

    let camFwd = [0, 0, 1];
    let camInit = false;
    let lastTs = performance.now();

    function render(now) {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      if (playing) {
        currentMs += dt * 1000 * speed;
        if (currentMs >= maxTimeMs) {
          currentMs = maxTimeMs;
          playing = false;
          playBtn.textContent = "Play";
        }
      }
      scrubber.value = String(Math.round(currentMs));

      const s = sampleAtTime(frames, currentMs);
      const gs = ghostFrames ? sampleAtTime(ghostFrames, currentMs) : null;

      // Update HUD
      document.getElementById("t-time").textContent = (s.frames / 1000).toFixed(3) + "s";
      document.getElementById("t-speed").textContent = Math.round(s.speedKmh) + " km/h";
      const spdFill = document.getElementById("speed-fill");
      if (spdFill) spdFill.style.width = Math.min(100, Math.max(0, (s.speedKmh / 340) * 100)).toFixed(1) + "%";
      document.getElementById("t-cp").textContent = "CP " + s.cp + " / " + data.numCheckpoints;
      document.getElementById("t-frame").textContent = s.frames + " / " + maxTimeMs + " ms";

      document.getElementById("k-up").classList.toggle("on", !!s.controls.up);
      document.getElementById("k-down").classList.toggle("on", !!s.controls.down);
      document.getElementById("k-left").classList.toggle("on", !!s.controls.left);
      document.getElementById("k-right").classList.toggle("on", !!s.controls.right);
      document.getElementById("k-reset").classList.toggle("on", !!s.controls.reset);

      for (let w = 0; w < 4; w++) {
        const contact = s.wheelContact[w];
        const skid = Math.min(1, Math.max(0, s.wheelSkid[w] || 0));
        const fill = document.getElementById("w" + w + "-bar");
        const txt = document.getElementById("w" + w + "-txt");
        fill.style.width = contact ? Math.round((1 - skid * 0.5) * 100) + "%" : "10%";
        fill.style.background = !contact ? "#ef4444" : skid > 0.3 ? "#f59e0b" : "#10b981";
        txt.textContent = contact ? (skid > 0.3 ? "SKID" : "GRIP") : "AIR";
      }

      if (gs && ghostFrames && ghostFrames.length > 1) {
        const targetProg = s.prog || 0;
        let lo = 0, hi = ghostFrames.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if ((ghostFrames[mid].prog || 0) < targetProg) lo = mid + 1;
          else hi = mid;
        }
        let ghostMsAtProg = ghostFrames[lo].frames;
        if (lo > 0) {
          const p0 = ghostFrames[lo - 1].prog || 0;
          const p1 = ghostFrames[lo].prog || 0;
          const f0 = ghostFrames[lo - 1].frames;
          const f1 = ghostFrames[lo].frames;
          if (p1 > p0) {
            const frac = Math.max(0, Math.min(1, (targetProg - p0) / (p1 - p0)));
            ghostMsAtProg = f0 + frac * (f1 - f0);
          }
        }
        const deltaSec = (s.frames - ghostMsAtProg) / 1000;
        const el = document.getElementById("t-ghost");
        const sign = deltaSec <= 0 ? "-" : "+";
        el.textContent = sign + Math.abs(deltaSec).toFixed(3) + "s";
        el.classList.toggle("behind", deltaSec > 0);
      }

      // Camera matrix
      const aspect = canvas.width / Math.max(1, canvas.height);
      const proj = mat4Perspective(Math.PI / 3, aspect, 0.5, 2500);
      let view;
      if (camMode === "follow") {
        const fwd = forwardFromQuat(s.quat);
        // Smooth only horizontal heading so turns are silky, with ZERO positional lag behind the car
        const hLen = Math.hypot(fwd[0], fwd[2]) || 1;
        const fx = fwd[0] / hLen, fz = fwd[2] / hLen;
        if (!camInit) {
          camFwd = [fx, 0, fz];
          camInit = true;
        } else {
          const hLerp = 1 - Math.exp(-14 * dt);
          camFwd[0] += (fx - camFwd[0]) * hLerp;
          camFwd[2] += (fz - camFwd[2]) * hLerp;
          const nLen = Math.hypot(camFwd[0], camFwd[2]) || 1;
          camFwd[0] /= nLen;
          camFwd[2] /= nLen;
        }
        const eye = [
          s.pos[0] - camFwd[0] * 10.5,
          s.pos[1] + 4.4,
          s.pos[2] - camFwd[2] * 10.5,
        ];
        const target = [s.pos[0] + camFwd[0] * 4.5, s.pos[1] + 1.2, s.pos[2] + camFwd[2] * 4.5];
        view = mat4LookAt(eye, target, [0, 1, 0]);
      } else {
        // Auto-follow the car (or midpoint of Primary & Ghost when racing close) while letting user freely orbit/zoom
        let tx = s.pos[0], ty = s.pos[1] + 0.8, tz = s.pos[2];
        if (gs) {
          const dx = gs.pos[0] - s.pos[0];
          const dy = gs.pos[1] - s.pos[1];
          const dz = gs.pos[2] - s.pos[2];
          if (dx * dx + dy * dy + dz * dz < 1600) {
            tx = (s.pos[0] + gs.pos[0]) * 0.5;
            ty = (s.pos[1] + gs.pos[1]) * 0.5 + 0.8;
            tz = (s.pos[2] + gs.pos[2]) * 0.5;
          }
        }
        const oLerp = 1 - Math.exp(-12 * dt);
        orbitTarget[0] += (tx - orbitTarget[0]) * oLerp;
        orbitTarget[1] += (ty - orbitTarget[1]) * oLerp;
        orbitTarget[2] += (tz - orbitTarget[2]) * oLerp;
        const ex = orbitTarget[0] + orbitDist * Math.cos(orbitPitch) * Math.sin(orbitYaw);
        const ey = orbitTarget[1] + orbitDist * Math.sin(orbitPitch);
        const ez = orbitTarget[2] + orbitDist * Math.cos(orbitPitch) * Math.cos(orbitYaw);
        view = mat4LookAt([ex, ey, ez], orbitTarget, [0, 1, 0]);
      }

      const vp = mat4Mul(proj, view);

      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.05, 0.08, 0.14, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);

      const ident = mat4Identity();
      gl.uniformMatrix4fv(uMVP, false, vp);
      gl.uniformMatrix4fv(uModel, false, ident);
      gl.uniform1f(uAlpha, 1.0);
      gl.bindVertexArray(trackVao.vao);
      gl.drawArrays(gl.TRIANGLES, 0, trackVao.count);

      if (lineVao) {
        gl.bindVertexArray(lineVao.vao);
        gl.drawArrays(gl.LINE_STRIP, 0, lineVao.count);
      }
      if (primaryTrailVao) {
        gl.bindVertexArray(primaryTrailVao.vao);
        gl.drawArrays(gl.LINE_STRIP, 0, primaryTrailVao.count);
      }
      if (ghostTrailVao) {
        gl.bindVertexArray(ghostTrailVao.vao);
        gl.drawArrays(gl.LINE_STRIP, 0, ghostTrailVao.count);
      }

      // Draw primary car
      const carModel = mat4FromPosQuatScale(s.pos, s.quat, [1, 1, 1]);
      gl.uniformMatrix4fv(uMVP, false, mat4Mul(vp, carModel));
      gl.uniformMatrix4fv(uModel, false, carModel);
      gl.uniform1f(uAlpha, 1.0);
      gl.bindVertexArray(carVao.vao);
      gl.drawArrays(gl.TRIANGLES, 0, carVao.count);

      // Draw optional ghost car (translucent cyan halo, clearly visible even when overlapping)
      if (gs) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthFunc(gl.LEQUAL);
        gl.depthMask(false);
        const gModel = mat4FromPosQuatScale(gs.pos, gs.quat, [1.06, 1.06, 1.06]);
        gl.uniformMatrix4fv(uMVP, false, mat4Mul(vp, gModel));
        gl.uniformMatrix4fv(uModel, false, gModel);
        gl.uniform1f(uAlpha, 0.62);
        gl.bindVertexArray(ghostVao.vao);
        gl.drawArrays(gl.TRIANGLES, 0, ghostVao.count);
        gl.depthMask(true);
        gl.depthFunc(gl.LESS);
        gl.disable(gl.BLEND);
      }

      requestAnimationFrame(render);
    }

    requestAnimationFrame(render);
  }

  init().catch((err) => {
    document.getElementById("loading").textContent = "Failed to load replay: " + err.message;
  });
})();
</script>
</body>
</html>`;
}

function openInBrowser(url) {
  if (process.platform === "darwin") {
    const child = spawn("open", ["-a", "Vivaldi", url], {
      stdio: "ignore",
      detached: true,
    });
    child.on("error", () => {
      spawn("open", [url], { stdio: "ignore", detached: true }).unref();
    });
    child.on("exit", (code) => {
      if (code && code !== 0) {
        spawn("open", [url], { stdio: "ignore", detached: true }).unref();
      }
    });
    child.unref();
    return;
  }
  const opener = process.platform === "win32" ? "cmd" : "xdg-open";
  const openArgs = process.platform === "win32" ? ["/c", "start", "", url] : [url];
  spawn(opener, openArgs, { stdio: "ignore", detached: true }).unref();
}

function scanReplays(extraAbsPaths = []) {
  const cwd = process.cwd();
  const found = new Map();

  function walk(dir) {
    if (!fs.existsSync(dir)) return;
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      if (entry.name.startsWith(".")) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile() && entry.name.endsWith(".replay")) {
        try {
          const st = fs.statSync(full);
          if (st.size > 0) {
            found.set(full, {
              absPath: full,
              path: path.relative(cwd, full) || full,
              name: entry.name,
              mtimeMs: st.mtimeMs,
              size: st.size,
            });
          }
        } catch {
          // Skip unreadable files.
        }
      }
    }
  }

  walk(path.resolve("replays"));
  walk(path.resolve("runs"));
  for (const p of extraAbsPaths) {
    if (!p || found.has(p)) continue;
    try {
      const st = fs.statSync(p);
      if (st.isFile() && st.size > 0) {
        found.set(p, {
          absPath: p,
          path: path.relative(cwd, p) || p,
          name: path.basename(p),
          mtimeMs: st.mtimeMs,
          size: st.size,
        });
      }
    } catch {
      // Ignore missing extra path.
    }
  }

  return Array.from(found.values()).sort((a, b) => b.mtimeMs - a.mtimeMs);
}

async function main() {
  const { replayPath, ghostPath, trackArg, port, noOpen } = parseArgs(process.argv);
  const absReplayPath = path.resolve(replayPath);
  if (!fs.existsSync(absReplayPath) || !fs.statSync(absReplayPath).isFile()) {
    throw new Error(`Replay file not found: ${absReplayPath}`);
  }

  let absGhostPath = null;
  if (ghostPath) {
    absGhostPath = path.resolve(ghostPath);
    if (!fs.existsSync(absGhostPath) || !fs.statSync(absGhostPath).isFile()) {
      throw new Error(`Ghost replay file not found: ${absGhostPath}`);
    }
  } else {
    const available = scanReplays([absReplayPath]);
    const second = available.find((r) => r.absPath !== absReplayPath);
    if (second) {
      absGhostPath = second.absPath;
    }
  }

  const { trackName, trackPath } = resolveTrack(trackArg);
  const t0 = Date.now();
  const sim = await PolyTrackSim.create(VENDOR_DIR);
  const track = sim.loadTrackFile(trackPath);
  const centerline = new TrackCenterline(track, sim.partMetaById);
  const trackGeom = extractTrackGeometry(track, sim.partMetaById);
  const simCache = new Map();

  function getSimulated(absPath) {
    const st = fs.statSync(absPath);
    const cached = simCache.get(absPath);
    if (cached && cached.mtimeMs === st.mtimeMs) {
      return cached;
    }
    const str = fs.readFileSync(absPath, "utf8").trim();
    if (!str) throw new Error(`Replay file is empty: ${absPath}`);
    const result = simulateReplay(sim, track, str, centerline);
    const entry = {
      mtimeMs: st.mtimeMs,
      relPath: path.relative(process.cwd(), absPath) || absPath,
      name: path.basename(absPath),
      replayString: str,
      ...result,
    };
    simCache.set(absPath, entry);
    return entry;
  }

  function buildPayload(primaryAbs, ghostAbs) {
    const primary = getSimulated(primaryAbs);
    const ghost = ghostAbs ? getSimulated(ghostAbs) : null;
    return {
      trackName,
      replayPath: primary.relPath,
      replayName: primary.name,
      replayString: primary.replayString,
      ghostPath: ghost ? ghost.relPath : null,
      ghostName: ghost ? ghost.name : null,
      ghostString: ghost ? ghost.replayString : null,
      numCheckpoints: track.checkpoints.length,
      frames: primary.samples,
      summary: primary.summary,
      ghostFrames: ghost ? ghost.samples : null,
      ghostSummary: ghost ? ghost.summary : null,
      track: trackGeom,
    };
  }

  const initialData = buildPayload(absReplayPath, absGhostPath);
  const viewerHtml = buildViewerHtml();
  const simMs = Date.now() - t0;

  const server = http.createServer((req, res) => {
    const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
    const urlPath = reqUrl.pathname;

    if (urlPath === "/__replays_list.json") {
      const replays = scanReplays([absReplayPath, absGhostPath].filter(Boolean)).map(
        ({ path: rel, name, mtimeMs, size }) => ({ path: rel, name, mtimeMs, size })
      );
      const body = JSON.stringify({ replays });
      res.writeHead(200, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": Buffer.byteLength(body),
        "Cache-Control": "no-store",
      });
      res.end(body);
      return;
    }

    if (urlPath === "/__replay_data.json") {
      try {
        const pParam = reqUrl.searchParams.get("primary");
        const gParam = reqUrl.searchParams.get("ghost");
        const primaryAbs = pParam ? path.resolve(pParam) : absReplayPath;
        let ghostAbs = absGhostPath;
        if (gParam !== null) {
          ghostAbs = gParam === "" || gParam === "none" ? null : path.resolve(gParam);
        }
        const payload = buildPayload(primaryAbs, ghostAbs);
        const body = JSON.stringify(payload);
        res.writeHead(200, {
          "Content-Type": "application/json; charset=utf-8",
          "Content-Length": Buffer.byteLength(body),
          "Cache-Control": "no-store",
        });
        res.end(body);
      } catch (err) {
        const body = JSON.stringify({ error: err.message });
        res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
        res.end(body);
      }
      return;
    }

    if (urlPath === "/" || urlPath === "/index.html") {
      res.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Length": Buffer.byteLength(viewerHtml),
        "Cache-Control": "no-store",
      });
      res.end(viewerHtml);
      return;
    }
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not found");
  });

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });

  const actualPort = server.address().port;
  const url = `http://127.0.0.1:${actualPort}/`;
  console.log(`PolyTrackEngine 3D Replay Viewer running at ${url} (simulated in ${simMs}ms)`);
  console.log(
    `  Replay: ${absReplayPath} (${initialData.frames.length} samples, ` +
      `${initialData.summary.finished ? `finished ${(initialData.summary.finishFrames / 1000).toFixed(3)}s` : "DNF"}, ` +
      `max ${initialData.summary.maxSpeedKmh} km/h)`
  );
  if (absGhostPath) {
    console.log(`  Ghost:  ${absGhostPath} (${initialData.ghostFrames.length} samples)`);
  }
  console.log(`  Track:  ${trackName} (${initialData.track.triCount} triangles)`);

  if (!noOpen) {
    openInBrowser(url);
  }

  const shutdown = () => {
    server.close(() => {
      sim.dispose();
      process.exit(0);
    });
    setTimeout(() => {
      sim.dispose();
      process.exit(0);
    }, 1000).unref();
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});

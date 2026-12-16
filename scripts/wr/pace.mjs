// Rolling pace search: improve a lap section by section under a *pace* objective.
//
// The toggle-nudging optimiser plateaus because a 17 s lap is fragile: almost any edit breaks a
// later section, so "accept only if the lap still finishes" has no gradient. This instead:
//
//   1. Replays the current lap and snapshots the physics state at a window start.
//   2. Evolves knots for that window with a *local pace* score: how quickly the car covers the
//      arc length the current lap covers in the same window, staying on the track.
//   3. Writes the winning knots back into the lap's input array.
//   4. Re-verifies the whole lap from frame 0; a finished lap that is faster becomes the new PB
//      and is saved, and the input array keeps the change either way so pace compounds.
//
//   node scripts/wr/pace.mjs --track summer2 --seed replays/summer2_wr_17.704s.replay \
//        --procs 8 --passes 3 --window 1400 --step 700 --gens 40 --out runs/summer2/pace/a
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { verifyReplay } from "./gen_lap.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

const TRACK = argOf("track", "summer2");
const TRACK_PATH = path.join(ASSET_DIR, `tracks/official/${TRACK}.track`);
const SEED_PATH = argOf("seed", path.join(REPO, `replays/${TRACK}_wr_latest.replay`));
const N_PROCS = Number(argOf("procs", 8));
const PASSES = Number(argOf("passes", 3));
const WINDOW = Number(argOf("window", 1400));
const STEP = Number(argOf("step", 700));
const GENS = Number(argOf("gens", 40));
const KNOTS = Number(argOf("knots", 12));
const QUANTUM = Number(argOf("quantum", 3));
const SIGMA0 = Number(argOf("sigma", 0.05));
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/pace/${Date.now()}`));
const DIMS = KNOTS * 2;

const maskToCtrl = (m) => ({ up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false });

function masksFromToggles(toggles, frames) {
  const out = new Uint8Array(frames);
  for (let f = 0; f < frames; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    out[f] = (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
  }
  return out;
}

/** Render a knot pair (steering, throttle) into absolute frames for a window. */
function renderWindow(knotsVec, frames) {
  const steer = knotsVec.slice(0, KNOTS);
  const thr = knotsVec.slice(KNOTS);
  const out = new Uint8Array(frames);
  let sErr = 0, tErr = 0, dir = 0, thrState = 0;
  for (let f = 0; f < frames; f++) {
    if (f % QUANTUM === 0) {
      const at = Math.min(1, f / Math.max(1, frames - 1)) * (KNOTS - 1);
      const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), fr = at - i0;
      const s = Math.max(-1, Math.min(1, steer[i0] * (1 - fr) + steer[i1] * fr));
      sErr += s;
      if (sErr >= 0.5) { dir = 1; sErr -= 1; } else if (sErr <= -0.5) { dir = -1; sErr += 1; } else dir = 0;
      const t = Math.max(-1, Math.min(1, thr[i0] * (1 - fr) + thr[i1] * fr));
      tErr += t;
      if (tErr >= 0.5) { thrState = 1; tErr -= 1; } else if (tErr <= -0.5) { thrState = -1; tErr += 1; } else thrState = 0;
    }
    // bit 2 is RIGHT and bit 8 is LEFT, matching maskToCtrl; dir > 0 means steer right
    out[f] = (thrState > 0 ? 1 : 0) | (dir > 0 ? 2 : 0) | (thrState < 0 ? 4 : 0) | (dir < 0 ? 8 : 0);
  }
  return out;
}

/** Knots that reproduce the existing inputs of a window as closely as possible. */
function extractWindow(prefixMasks, windowMasks) {
  const steer = new Array(KNOTS).fill(0), thr = new Array(KNOTS).fill(0);
  const n = windowMasks.length;
  for (let k = 0; k < KNOTS; k++) {
    const a = Math.floor((k * n) / KNOTS), b = Math.floor(((k + 1) * n) / KNOTS);
    let s = 0, t = 0, c = 0;
    for (let f = a; f < b; f++) {
      const m = windowMasks[f];
      s += (m & 2 ? 1 : 0) - (m & 8 ? 1 : 0);
      t += (m & 1 ? 1 : 0) - (m & 4 ? 1 : 0);
      c++;
    }
    steer[k] = c ? s / c : 0;
    thr[k] = c ? t / c : 0;
  }
  return [...steer, ...thr];
}

// ---------------------------------------------------------------- worker
if (process.env.WR_PACE_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const carId = sim.createCar(track);
  let snap = null, windowFrames = 0, seedArc = 0, exitTarget = null;

  const evaluate = (vec) => {
    sim.restore(snap);
    const masks = renderWindow(vec, windowFrames);
    let arc = 0, minY = Infinity, impulse = 0;
    let px = null, py = null, pz = null;
    let exit = null, exitSpeed = 0, exitDir = null, prevExit = null;
    for (let f = 0; f < masks.length; f++) {
      const c = maskToCtrl(masks[f]);
      const st = sim.step(carId, c, 1);
      const p = st.position;
      if (px !== null) arc += Math.hypot(p.x - px, p.y - py, p.z - pz);
      px = p.x; py = p.y; pz = p.z;
      if (p.y < minY) minY = p.y;
      for (const imp of st.collisionImpulses || []) if (imp > impulse) impulse = imp;
      if (minY < floorY - 4) break;
      if (st.hasFinished) break;
      prevExit = exit;
      exit = p;
      exitSpeed = st.speedKmh / 3.6;
      if (prevExit) {
        const dx = p.x - prevExit.x, dz = p.z - prevExit.z;
        const len = Math.hypot(dx, dz);
        if (len > 0.01) exitDir = { x: dx / len, z: dz / len };
      }
    }
    // Pace under a terminal constraint: the car has to arrive back near the line the current
    // lap uses at the window exit, otherwise the next window starts out of position and the
    // whole lap is lost no matter how fast this window was.
    const exitDist = exit && exitTarget
      ? Math.hypot(exit.x - exitTarget.x, exit.y - exitTarget.y, exit.z - exitTarget.z)
      : 0;
    // Terminal state, not just terminal position: arriving in the right place with the wrong
    // velocity vector hands the next window an unrecoverable state.
    let dirErr = 0, speedErr = 0;
    if (exitTarget && exitTarget.dir && exitDir) {
      dirErr = Math.acos(Math.max(-1, Math.min(1, exitDir.x * exitTarget.dir.x + exitDir.z * exitTarget.dir.z)));
    }
    if (exitTarget && exitTarget.speed) speedErr = Math.abs(exitSpeed - exitTarget.speed);
    return { frames: masks.length, arc, minY, impulse, exitDist, dirErr, speedErr, done: arc >= seedArc };
  };

  process.on("message", (msg) => {
    if (msg.type === "window") {
      sim.resetCar(carId);
      for (let f = 0; f < msg.prefix.length; f++) sim.step(carId, maskToCtrl(msg.prefix[f]), 1);
      snap = sim.snapshot();
      windowFrames = msg.windowFrames;
      seedArc = msg.seedArc;
      exitTarget = msg.exitTarget || null;
      process.send({ type: "ready" });
    } else if (msg.type === "eval") {
      const results = msg.batch.map((b) => ({ idx: b.idx, res: evaluate(b.vec) }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const seedVer = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedVer.finished) {
    console.error("seed does not finish");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });
  let masks = masksFromToggles(seedT, seedVer.fin);
  let bestMasks = masks.slice();
  let bestFrames = seedVer.fin;

  const verify = (arr) => {
    const rec = new ReplayRecorder();
    for (let f = 0; f < arr.length; f++) rec.recordFrame(maskToCtrl(arr[f]));
    const toggles = ReplayRecorder.deserialize(rec.serialize());
    const ver = verifyReplay(sim0, track0, toggles, { maxSec: 120 });
    return { ver, rec };
  };

  const save = (rec, ver) => {
    const timeS = ver.fin / 1000;
    fs.writeFileSync(path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY }));
    return timeS;
  };

  /** Cumulative arc length the current lap covers over frames [a, b). */
  const arcCar = sim0.createCar(track0);
  const exitOf = (arr, frame) => {
    sim0.resetCar(arcCar);
    let st = null, prev = null;
    for (let f = 0; f < frame; f++) {
      prev = st;
      st = sim0.step(arcCar, maskToCtrl(arr[f]), 1);
    }
    if (!st) return null;
    let dir = null;
    if (prev) {
      const dx = st.position.x - prev.position.x, dz = st.position.z - prev.position.z;
      const len = Math.hypot(dx, dz);
      if (len > 0.01) dir = { x: dx / len, z: dz / len };
    }
    return { x: st.position.x, y: st.position.y, z: st.position.z, speed: st.speedKmh / 3.6, dir };
  };
  const arcOf = (arr) => {
    sim0.resetCar(arcCar);
    const carId = arcCar;
    const arcs = new Float64Array(arr.length + 1);
    let px = null, py = null, pz = null, acc = 0;
    for (let f = 0; f < arr.length; f++) {
      const st = sim0.step(carId, maskToCtrl(arr[f]), 1);
      const p = st.position;
      if (px !== null) acc += Math.hypot(p.x - px, p.y - py, p.z - pz);
      px = p.x; py = p.y; pz = p.z;
      arcs[f + 1] = acc;
    }
    return arcs;
  };

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_PACE_WORKER: "1" } }));

  const setWindow = (prefix, windowFrames, seedArc, exitTarget) => Promise.all(workers.map((w) => new Promise((resolve) => {
    const onMsg = (m) => { if (m.type === "ready") { w.off("message", onMsg); resolve(); } };
    w.on("message", onMsg);
    w.send({ type: "window", prefix: Array.from(prefix), windowFrames, seedArc, exitTarget });
  })));

  const evalBatch = (vecs) => new Promise((resolve) => {
    const out = new Array(vecs.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    vecs.forEach((vec, idx) => chunks[idx % N_PROCS].push({ idx, vec }));
    workers.forEach((w, wi) => {
      const onMsg = (m) => {
        if (m.type !== "res") return;
        w.off("message", onMsg);
        for (const it of m.results) out[it.idx] = it.res;
        if (++done === workers.length) resolve(out);
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi] });
    });
  });

  const randn = () => {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  const score = (res, budget) => {
    if (res.minY < (track0.bounds.min.y * 5 + 0.22) - 4) return 1e9;    // fell off the track
    if (Math.abs(res.impulse) > 120) return 5e8 + Math.abs(res.impulse); // smashed a wall
    // Hard terminal constraint first, then pace: a line that leaves the window 20 m off the
    // reference cannot be repaired by the next window, however fast it was.
    const bad = res.exitDist > 6 ? res.exitDist : 0;
    const badDir = res.dirErr > 0.35 ? res.dirErr : 0;
    const badSpeed = res.speedErr > 5 ? res.speedErr : 0;
    if (bad || badDir || badSpeed) return 1e8 + bad * 10 + badDir * 100 + badSpeed * 10;
    return (budget - res.arc) + 4 * res.exitDist + 2 * res.dirErr + res.speedErr + Math.abs(res.impulse) * 0.02;
  };

  console.log(JSON.stringify({ event: "start", track: TRACK, seedFin: bestFrames, passes: PASSES, window: WINDOW, step: STEP, knots: KNOTS, gens: GENS, procs: N_PROCS, out: path.relative(REPO, OUT_DIR) }));

  for (let pass = 1; pass <= PASSES; pass++) {
    const arcs = arcOf(masks);
    for (let a = 0; a + 200 < masks.length; a += STEP) {
      const b = Math.min(masks.length, a + WINDOW);
      const windowFrames = b - a;
      const seedArc = arcs[b] - arcs[a];
      if (!(seedArc > 5)) continue;
      const exitTarget = exitOf(masks, b);
      await setWindow(masks.slice(0, a), windowFrames, seedArc, exitTarget);

      const mean = extractWindow(masks.slice(0, a), masks.slice(a, b));
      let sigma = SIGMA0;
      let bestVec = mean;
      let bestScore = Infinity;
      for (let gen = 0; gen < GENS; gen++) {
        const cands = [bestVec];
        for (let k = 1; k < N_PROCS * 3; k++) {
          cands.push(bestVec.map((v) => Math.max(-1, Math.min(1, v + sigma * randn()))));
        }
        const results = await evalBatch(cands);
        const scored = results.map((r, i) => ({ i, s: score(r, seedArc) }));
        scored.sort((x, y) => x.s - y.s);
        if (scored[0].s < bestScore) {
          bestScore = scored[0].s;
          bestVec = cands[scored[0].i];
          sigma = Math.max(0.005, sigma * 0.92);
        } else {
          sigma = Math.min(0.4, sigma * 1.25);
        }
      }

      // write the winning knots back into the lap and re-verify globally
      const rendered = renderWindow(bestVec, windowFrames);
      const next = masks.slice();
      for (let i = 0; i < windowFrames; i++) next[a + i] = rendered[i];
      // Take the pace improvement unconditionally: downstream windows are re-optimised from
      // the new state in the same pass, and the pass boundary is where the lap has to prove
      // itself. That is what lets changes compound instead of dying one window at a time.
      masks = next;
      const { ver, rec } = verify(masks);
      if (!ver.finished) {
        console.log(JSON.stringify({ event: "window-dnf", pass, from: a, to: b, minY: +ver.minY.toFixed(2), gates: ver.gates }));
      }
      if (ver.finished && ver.fin < bestFrames) {
        bestFrames = ver.fin;
        bestMasks = masks.slice();
        const t = save(rec, ver);
        console.log(JSON.stringify({ event: "improve", pass, from: a, to: b, timeS: t, gates: ver.gates, minY: +ver.minY.toFixed(2) }));
      }
    }
    // end of pass: a lap that no longer completes is rolled back to the last good one
    const endCheck = verify(masks);
    if (endCheck.ver.finished) {
      if (endCheck.ver.fin < bestFrames) {
        bestFrames = endCheck.ver.fin;
        bestMasks = masks.slice();
        const t = save(endCheck.rec, endCheck.ver);
        console.log(JSON.stringify({ event: "improve", pass, from: "pass-end", timeS: t, gates: endCheck.ver.gates }));
      }
    } else {
      console.log(JSON.stringify({ event: "rollback", pass, minY: +endCheck.ver.minY.toFixed(2) }));
      masks = bestMasks.slice();
    }
    console.log(JSON.stringify({ event: "pass", pass, bestFrames }));
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(JSON.stringify({ event: "done", track: TRACK, seedFin: seedVer.fin, bestFrames, out: path.relative(REPO, OUT_DIR) }));
}

// Chained section search: keep the human's line as the map, but let each stretch be driven
// faster and re-optimise the next stretch from whatever the previous one produced.
//
// Each window is scored by "reach the place the human was at the end of this window, in fewer
// frames, without leaving the track". That is a local objective that can be verified in one
// window, and because the next window starts from the new state the gains chain instead of
// snapping back to the recording. The whole lap is verified at the end before anything is saved.
//
//   node scripts/wr/chain.mjs --track summer2 --seed replays/summer2_wr_17.704s.replay \
//        --from 7200 --window 1400 --step 1200 --knots 16 --gens 120 --procs 8 --out runs/summer2/chain/a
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
const FROM = Number(argOf("from", 0));
const WINDOW = Number(argOf("window", 1400));
const STEP = Number(argOf("step", 1200));
const KNOTS = Number(argOf("knots", 16));
const GENS = Number(argOf("gens", 120));
const QUANTUM = Number(argOf("quantum", 4));
const N_PROCS = Number(argOf("procs", 8));
const SIGMA0 = Number(argOf("sigma", 0.08));
const REACH = Number(argOf("reach", 9));           // metres to count as "reached the target"
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/chain/${Date.now()}`));
const DIMS = KNOTS * 2;

function renderFrames(vec, frames, out) {
  const steer = vec.slice(0, KNOTS), thr = vec.slice(KNOTS);
  let sErr = 0, tErr = 0, dir = 0, t = 0;
  for (let f = 0; f < frames; f++) {
    if (f % QUANTUM === 0) {
      const at = Math.min(1, f / Math.max(1, frames - 1)) * (KNOTS - 1);
      const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), fr = at - i0;
      const sv = Math.max(-1, Math.min(1, steer[i0] * (1 - fr) + steer[i1] * fr));
      sErr += sv;
      if (sErr >= 0.5) { dir = 1; sErr -= 1; } else if (sErr <= -0.5) { dir = -1; sErr += 1; } else dir = 0;
      const tv = Math.max(-1, Math.min(1, thr[i0] * (1 - fr) + thr[i1] * fr));
      tErr += tv;
      if (tErr >= 0.5) { t = 1; tErr -= 1; } else if (tErr <= -0.5) { t = -1; tErr += 1; } else t = 0;
    }
    out[f] = (t > 0 ? 1 : 0) | (dir > 0 ? 2 : 0) | (t < 0 ? 4 : 0) | (dir < 0 ? 8 : 0);
  }
}

function extractKnots(masks, a, b) {
  const steer = new Array(KNOTS).fill(0), thr = new Array(KNOTS).fill(0);
  const n = b - a;
  for (let k = 0; k < KNOTS; k++) {
    const s0 = Math.floor((k * n) / KNOTS), s1 = Math.floor(((k + 1) * n) / KNOTS);
    let s = 0, t = 0, c = 0;
    for (let f = s0; f < s1; f++) {
      const m = masks[a + f];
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
if (process.env.WR_CHAIN_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const floorY = track.bounds.min.y * 5 + 0.22;
  let snap = null, windowFrames = WINDOW, target = null, maxFrames = 0;
  let route = null, routeStart = 0, targetDir = null;

  const evaluate = (vec) => {
    sim.restore(snap);
    const masks = new Uint8Array(windowFrames);
    renderFrames(vec, windowFrames, masks);
    let minY = Infinity, best = Infinity, reachF = -1, speed = 0;
    let prevP = null, dirErr = 0;
    for (let f = 0; f < maxFrames; f++) {
      if (f < windowFrames) {
        const m = masks[f];
        const s = sim.step(carId, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
        if (s.position.y < minY) minY = s.position.y;
        if (minY < floorY - 4) break;
        const d = Math.hypot(s.position.x - target.x, s.position.y - target.y, s.position.z - target.z);
        if (d < best) best = d;
        // Arriving at the target pointing the wrong way hands the next window an
        // unrecoverable state, so the arrival heading is part of the objective.
        if (prevP && targetDir) {
          const vx = s.position.x - prevP.x, vz = s.position.z - prevP.z;
          const vl = Math.hypot(vx, vz);
          if (vl > 0.02) {
            const dot = (vx / vl) * targetDir.x + (vz / vl) * targetDir.z;
            dirErr = Math.acos(Math.max(-1, Math.min(1, dot)));
          }
        }
        prevP = { x: s.position.x, z: s.position.z };
        if (d <= REACH) { reachF = f + 1; speed = s.speedKmh; break; }
        if (s.hasFinished) { reachF = f + 1; speed = s.speedKmh; break; }
      } else break;
    }
    return { reachF, best, minY, speed, dirErr };
  };

  process.on("message", (msg) => {
    if (msg.type === "state") {
      sim.resetCar(carId);
      for (let f = 0; f < msg.prefix.length; f++) {
        const m = msg.prefix[f];
        sim.step(carId, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
      }
      snap = sim.snapshot();
      windowFrames = msg.windowFrames;
      maxFrames = msg.maxFrames;
      route = msg.route;
      // Targets are route-relative, not frame-relative: once the car is ahead of the recording,
      // frame-indexed targets point at geometry the car has already passed.
      const p = msg.startPos;
      let near = msg.guess;
      let bd = Infinity;
      for (let i = Math.max(0, msg.guess - 400); i < Math.min(route.length, msg.guess + 400); i++) {
        const d = Math.hypot(route[i].x - p.x, route[i].y - p.y, route[i].z - p.z);
        if (d < bd) { bd = d; near = i; }
      }
      routeStart = near;
      const tIdx = Math.min(route.length - 1, near + windowFrames);
      target = route[tIdx];
      const t0 = route[Math.max(0, tIdx - 3)], t1 = route[Math.min(route.length - 1, tIdx + 3)];
      const dx = t1.x - t0.x, dz = t1.z - t0.z, dl = Math.hypot(dx, dz) || 1;
      targetDir = { x: dx / dl, z: dz / dl };
      process.send({ type: "ready" });
    } else if (msg.type === "eval") {
      process.send({ type: "res", results: msg.batch.map((b) => ({ idx: b.idx, res: evaluate(b.vec) })) });
    } else if (msg.type === "exit") process.exit(0);
  });
} else if (import.meta.url === `file://${process.argv[1]}`) {
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const seedVer = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedVer.finished) {
    console.error("seed does not finish");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const frames = seedVer.fin;

  // seed masks + the per-frame positions that define each window's target
  const masks = new Uint8Array(frames);
  const pos = new Array(frames);
  const carRef = sim0.createCar(track0);
  sim0.resetCar(carRef);
  for (let f = 0; f < frames; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    masks[f] = (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
    const s = sim0.step(carRef, c, 1);
    pos[f] = { x: s.position.x, y: s.position.y, z: s.position.z };
  }

  console.log(JSON.stringify({ event: "start", track: TRACK, seedFin: frames, from: FROM, window: WINDOW, step: STEP, knots: KNOTS, gens: GENS, procs: N_PROCS }));

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_CHAIN_WORKER: "1" } }));

  const setState = (prefix, windowFrames, startPos, guess, maxFrames) => Promise.all(workers.map((w) => new Promise((resolve) => {
    const onMsg = (m) => { if (m.type === "ready") { w.off("message", onMsg); resolve(); } };
    w.on("message", onMsg);
    w.send({ type: "state", prefix: Array.from(prefix), windowFrames, maxFrames, route: pos, startPos, guess });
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
  // reaching the target in fewer frames wins; not reaching it is scored by how close the car got
  const score = (r) => {
    if (r.reachF > 0) {
      if (r.dirErr > 0.6) return 5e5 + r.dirErr * 1000;   // arrived badly: not a usable window
      return r.reachF - (r.speed - 300) * 0.01 + r.dirErr * 30;
    }
    return 1e6 + r.best;
  };

  // full-lap gate: a window only survives if the whole lap still finishes, which is the only
  // acceptance test this track respects
  const lapCar = sim0.createCar(track0);
  const lapFinish = (arr) => {
    sim0.resetCar(lapCar);
    let minY = Infinity;
    for (let f = 0; f < arr.length; f++) {
      const m = arr[f];
      const st = sim0.step(lapCar, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
      if (st.position.y < minY) minY = st.position.y;
      if (st.hasFinished) return { fin: f + 1, minY };
      if (minY < track0.bounds.min.y * 5 + 0.22 - 4 && f > 100) break;
    }
    return { fin: -1, minY };
  };
  let bestFrames = frames;
  let cursor = FROM;
  let gained = 0;
  const chainLog = [];
  while (cursor < frames - 200) {
    const windowFrames = Math.min(WINDOW, frames - cursor);
    const maxFrames = Math.round(windowFrames * 1.6);
    const startPos = pos[Math.min(frames - 1, cursor)];
    await setState(masks.slice(0, cursor), windowFrames, startPos, cursor, maxFrames);

    let vec = extractKnots(masks, cursor, cursor + windowFrames);
    let sigma = SIGMA0;
    let bestScore = score((await evalBatch([vec]))[0]);
    const seedScore = bestScore;
    let bestVec = vec.slice();

    for (let gen = 1; gen <= GENS; gen++) {
      const cands = [bestVec];
      for (let k = 1; k < N_PROCS * 4; k++) cands.push(bestVec.map((v) => Math.max(-1, Math.min(1, v + sigma * randn()))));
      const results = await evalBatch(cands);
      const scored = results.map((r, i) => ({ i, r, s: score(r) })).sort((a, b) => a.s - b.s);
      if (scored[0].s < bestScore) {
        bestScore = scored[0].s;
        bestVec = cands[scored[0].i];
        sigma = Math.max(0.004, sigma * 0.94);
      } else sigma = Math.min(0.5, sigma * 1.2);
    }

    const rendered = new Uint8Array(windowFrames);
    renderFrames(bestVec, windowFrames, rendered);
    // keep the change only if it actually reached the target sooner than the recording did
    const reached = bestScore < seedScore;
    let kept = false;
    if (reached) {
      let bestTrial = null;
      let bestTrialFin = bestFrames;
      // Try pasting with tail time-shift dt in [-180..+40] ms (step 5ms, plus 0)
      const shifts = [0];
      for (let d = -5; d >= -180; d -= 5) shifts.push(d);
      for (let d = 5; d <= 40; d += 5) shifts.push(d);
      for (const dt of shifts) {
        const trial = new Uint8Array(masks.length);
        trial.set(masks.subarray(0, cursor), 0);
        const pasteLen = Math.max(1, Math.min(windowFrames, windowFrames + dt));
        for (let i = 0; i < pasteLen; i++) trial[cursor + i] = rendered[i];
        const dstTailStart = cursor + pasteLen;
        const srcTailStart = cursor + windowFrames;
        const copyLen = Math.min(masks.length - srcTailStart, trial.length - dstTailStart);
        if (copyLen > 0) trial.set(masks.subarray(srcTailStart, srcTailStart + copyLen), dstTailStart);
        for (let i = dstTailStart + Math.max(0, copyLen); i < trial.length; i++) trial[i] = 1;
        const check = lapFinish(trial);
        if (check.fin > 0 && check.fin < bestTrialFin) {
          bestTrialFin = check.fin;
          bestTrial = trial;
        }
      }
      if (bestTrial) {
        masks.set(bestTrial);
        kept = true;
        bestFrames = bestTrialFin;
        gained += Math.max(0, Math.round(seedScore - bestScore));
      }
    }
    chainLog.push({ cursor, windowFrames, seedScore: +seedScore.toFixed(1), bestScore: +bestScore.toFixed(1), kept, lapFin: bestFrames });
    console.log(JSON.stringify({ event: "window", cursor, seedScore: +seedScore.toFixed(1), bestScore: +bestScore.toFixed(1), kept, lapFin: bestFrames }));
    cursor += STEP;
  }

  for (const w of workers) w.send({ type: "exit" });

  const rec = new ReplayRecorder();
  for (let f = 0; f < masks.length; f++) {
    const m = masks[f];
    rec.recordFrame({ up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false });
  }
  const toggles = ReplayRecorder.deserialize(rec.serialize());
  const ver = verifyReplay(sim0, track0, toggles, { maxSec: 120 });
  const summary = { event: "done", finished: ver.finished, fin: ver.fin, gates: ver.gates, minY: +(+ver.minY).toFixed(2), seedFin: frames, framesGainedApprox: gained };
  if (ver.finished && ver.fin < frames) {
    const timeS = ver.fin / 1000;
    fs.writeFileSync(path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY, log: chainLog }));
    summary.saved = timeS;
  }
  console.log(JSON.stringify(summary));
}

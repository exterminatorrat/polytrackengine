import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.947s.replay");
const START_FRAME = Number(process.argv[3] || 18480);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 180);
const KNOTS = Number(process.argv[6] || 16);
const PWM_QUANTUM = Number(process.argv[7] || 15); // 15ms PWM period for smooth analog-equivalent steering!
const OUT_DIR = path.join(REPO, "runs/pwm_s4");

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Extract initial continuous steering duty-cycle knots u[0..KNOTS-1] in [-1, +1] from seed replay!
function extractKnots(toggles, startF, endF, nKnots) {
  const u = new Array(nKnots).fill(0);
  const span = (endF - startF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(startF + k * span);
    const b = Math.floor(startF + (k + 1) * span);
    let sum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      cnt++;
    }
    u[k] = cnt > 0 ? sum / cnt : 0;
  }
  return u;
}

// Interpolate continuous steer(f) in [-1, +1] and render via Sigma-Delta PWM with quantum PWM_QUANTUM!
function evalPwmS4(sim, carId, baseSnap, startF, endSpan, u, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0;
  let curDir = 0; // -1=left, 0=straight, +1=right
  let finishF = -1, finV = 0, finZ = 0, minY = 999;
  const n = u.length;

  for (let f = startF; f < cutoffF; f++) {
    const dt = f - startF;
    if (dt % PWM_QUANTUM === 0) {
      const pos = Math.min(n - 1, Math.max(0, (dt / endSpan) * (n - 1)));
      const i0 = Math.floor(pos);
      const i1 = Math.min(n - 1, i0 + 1);
      const frac = pos - i0;
      const target = u[i0] * (1 - frac) + u[i1] * frac;
      err += target;
      if (err >= 0.5) { curDir = 1; err -= 1.0; }
      else if (err <= -0.5) { curDir = -1; err += 1.0; }
      else { curDir = 0; }
    }
    const c = { up: true, down: false, right: curDir === 1, left: curDir === -1, reset: false };
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, minY };
}

function mutateKnots(inU, mode, rng) {
  const u = inU.slice();
  const n = u.length;
  if (mode === "global") {
    // Smooth correlated Gaussian-like bump across 2-5 neighboring knots!
    const center = Math.floor(rng() * n);
    const width = 1 + rng() * 3.0;
    const amp = (rng() * 2 - 1) * 0.28;
    for (let k = 0; k < n; k++) {
      const d = (k - center) / width;
      u[k] = Math.max(-1, Math.min(1, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
    const step = mode === "macro" ? 0.22 : 0.05;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      u[idx] = Math.max(-1, Math.min(1, u[idx] + (rng() * 2 - 1) * step));
    }
  }
  return u;
}

if (process.env.PWM4_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const endSpan = 21950 - START_FRAME;
  const initU = extractKnots(seedT, START_FRAME, 21950, KNOTS);
  const initRes = evalPwmS4(sim, carId, baseSnap, START_FRAME, endSpan, initU, 22200);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [initU];
  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const r = rng();
    const mode = r < 0.35 ? "global" : r < 0.70 ? "macro" : "fine";
    const cand = mutateKnots(parent, mode, rng);
    const res = evalPwmS4(sim, carId, baseSnap, START_FRAME, endSpan, cand, bestFin + 45);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin) {
        bestFin = res.finishF;
        process.send({ type: "pb", u: cand, res });
      } else if (res.finishF <= bestFin + 10) {
        process.send({ type: "diverse", u: cand, res });
      }
    }
    if (evals % 40 === 0) await new Promise(r => setImmediate(r));
    if (evals % 400 === 0) {
      process.send({ type: "stat", evals: 400, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const endSpan = 21950 - START_FRAME;
  const initU = extractKnots(seedT, START_FRAME, 21950, KNOTS);
  const initRes = evalPwmS4(sim0, car0, baseSnap, START_FRAME, endSpan, initU, 22200);

  console.log(`MP Sigma-Delta PWM Continuous Steering S4 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${KNOTS} knots | Q=${PWM_QUANTUM}ms`);
  console.log(`  PWM Baseline: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3)+"s @ "+initRes.finV.toFixed(1)+" | finZ="+initRes.finZ.toFixed(1) : "DNF"}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let pool = [{ u: initU, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(u, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalPwmS4(sim0, car0, baseSnap, START_FRAME, endSpan, u, 22200, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `pwm4_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_pwm4.replay"), str);
      console.log(`  💾 SAVED -> runs/pwm_s4/pwm4_${tag}.replay`);
    }
  }

  if (initRes.finishF > 0 && initRes.finishF < 21947) saveWR(initU, `${(initRes.finishF/1000).toFixed(3)}s`);

  function syncAll() {
    const uPool = pool.map(p => p.u);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: uPool, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWM4_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 4000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) | bestWR=${(bestFin/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb" || msg.type === "diverse") {
        const r = msg.res;
        let improved = false;
        if (r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW PWM-S4 WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
          saveWR(msg.u, `${(r.finishF/1000).toFixed(3)}s`);
        }
        pool.push({ u: msg.u, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 14) pool.length = 14;
        if (improved || totalFins % 60 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${(bestFin/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

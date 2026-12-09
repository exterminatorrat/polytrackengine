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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.939s.replay");
const START_FRAME = Number(process.argv[3] || 10800);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 360);
const PWM_Q = Number(process.argv[6] || 10);
const OUT_DIR = path.join(REPO, "runs/pwm_s3s4");

function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function extractKnots(toggles, aF, bF, nKnots) {
  const u = new Array(nKnots).fill(0);
  const span = (bF - aF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(aF + k * span);
    const b = Math.floor(aF + (k + 1) * span);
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

// Joint S3 + Air + S4 PWM Genome:
// - S3 (10800..airStart): uS3[20] + DS pulse [bStart, bDur, bMask]
// - Air (airStart..deckStart): WS until airLeftF, then WAS until deckStart
// - Deck (deckStart..Finish): uS4[20]
function evalJointPwm(sim, carId, baseSnap, startF, g, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  let err3 = 0, dir3 = 0, err4 = 0, dir4 = 0;
  let cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, finishF = -1, finV = 0, finZ = 0, minY = 999, minZLeft = 0;
  const n3 = g.uS3.length, n4 = g.uS4.length;
  const s3Span = Math.max(100, g.airStart - startF);
  const s4Span = 3500;
  const bEnd = g.bStart + g.bDur;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (f < g.airStart) {
      if (g.bDur > 0 && f >= g.bStart && f < bEnd) {
        c = maskToCtrl(g.bMask);
      } else {
        const dt = f - startF;
        if (dt % PWM_Q === 0) {
          const pos = Math.min(n3 - 1, Math.max(0, (dt / s3Span) * (n3 - 1)));
          const i0 = Math.floor(pos), i1 = Math.min(n3 - 1, i0 + 1), frac = pos - i0;
          err3 += g.uS3[i0] * (1 - frac) + g.uS3[i1] * frac;
          if (err3 >= 0.5) { dir3 = 1; err3 -= 1.0; }
          else if (err3 <= -0.5) { dir3 = -1; err3 += 1.0; }
          else { dir3 = 0; }
        }
        c = { up: true, down: false, right: dir3 === 1, left: dir3 === -1, reset: false };
      }
    } else if (f < g.deckStart) {
      // Mid-air attitude control: WS -> WAS (or W if airBrake=false)
      if (f < g.airLeftF) c = { up: true, down: g.airBrake, right: false, left: false, reset: false };
      else c = { up: true, down: g.airBrake, right: false, left: true, reset: false };
    } else {
      const dt = f - g.deckStart;
      if (dt % PWM_Q === 0) {
        const pos = Math.min(n4 - 1, Math.max(0, (dt / s4Span) * (n4 - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(n4 - 1, i0 + 1), frac = pos - i0;
        err4 += g.uS4[i0] * (1 - frac) + g.uS4[i1] * frac;
        if (err4 >= 0.5) { dir4 = 1; err4 -= 1.0; }
        else if (err4 <= -0.5) { dir4 = -1; err4 += 1.0; }
        else { dir4 = 0; }
      }
      c = { up: true, down: false, right: dir4 === 1, left: dir4 === -1, reset: false };
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52) break;
    if (x >= -205 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
    if (cp2F > 0 && launchF === -1 && z >= -25.0) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { cp2F, cp2V, launchF, launchV, finishF, finV, finZ, minY, minZLeft };
}

function bumpVec(vec, mode, rng) {
  const u = vec.slice();
  const n = u.length;
  if (rng() < 0.45) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 3.0;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.28 : 0.06);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      u[k] = Math.max(-1, Math.min(1, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 2)) : 1;
    const step = mode === "macro" ? 0.22 : 0.05;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      u[idx] = Math.max(-1, Math.min(1, u[idx] + (rng() * 2 - 1) * step));
    }
  }
  return u;
}

function mutateJoint(inG, mode, rng) {
  const g = { ...inG, uS3: inG.uS3.slice(), uS4: inG.uS4.slice() };
  const r = rng();
  if (r < 0.38) {
    g.uS3 = bumpVec(g.uS3, mode, rng);
  } else if (r < 0.72) {
    g.uS4 = bumpVec(g.uS4, mode, rng);
  } else if (r < 0.86) {
    // Co-mutate BOTH S3 and S4 together!
    g.uS3 = bumpVec(g.uS3, mode, rng);
    g.uS4 = bumpVec(g.uS4, mode, rng);
  } else {
    const scale = mode === "macro" ? 100 : 12;
    const sub = rng();
    if (sub < 0.30) g.bStart = Math.max(11600, Math.min(13500, g.bStart + Math.round((rng() * 2 - 1) * scale)));
    else if (sub < 0.55) g.bDur = Math.max(0, Math.min(240, g.bDur + Math.round((rng() * 2 - 1) * (scale * 0.4))));
    else if (sub < 0.75) g.airStart = Math.max(15100, Math.min(15800, g.airStart + Math.round((rng() * 2 - 1) * scale)));
    else if (sub < 0.90) g.airLeftF = Math.max(15500, Math.min(18400, g.airLeftF + Math.round((rng() * 2 - 1) * scale * 2)));
    else g.deckStart = Math.max(18200, Math.min(18800, g.deckStart + Math.round((rng() * 2 - 1) * scale)));
  }
  return g;
}

if (process.env.PWM34_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const initG = {
    uS3: new Array(20).fill(1.0),
    bStart: 12472, bDur: 111, bMask: 6,
    airStart: 15473, airLeftF: 17219, deckStart: 18505, airBrake: true,
    uS4: extractKnots(seedT, 18505, 21940, 20),
  };
  const initRes = evalJointPwm(sim, carId, baseSnap, START_FRAME, initG, 22200);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [initG];
  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateJoint(parent, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalJointPwm(sim, carId, baseSnap, START_FRAME, cand, bestFin + 65);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin) {
        bestFin = res.finishF;
        process.send({ type: "pb", g: cand, res });
      } else if (res.finishF <= bestFin + 12) {
        process.send({ type: "diverse", g: cand, res });
      }
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, fins });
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

  const initG = {
    uS3: new Array(20).fill(1.0),
    bStart: 12472, bDur: 111, bMask: 6,
    airStart: 15473, airLeftF: 17219, deckStart: 18505, airBrake: true,
    uS4: extractKnots(seedT, 18505, 21940, 20),
  };
  const initRes = evalJointPwm(sim0, car0, baseSnap, START_FRAME, initG, 22200);

  console.log(`MP JOINT Sigma-Delta PWM S3+S4 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | Q=${PWM_Q}ms`);
  console.log(`  Baseline: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3)+"s @ "+initRes.finV.toFixed(1) : "DNF"} | CP2=${(initRes.cp2F/1000).toFixed(3)}s@${initRes.cp2V.toFixed(1)} | launch=${(initRes.launchF/1000).toFixed(3)}s@${initRes.launchV.toFixed(1)}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(g, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalJointPwm(sim0, car0, baseSnap, START_FRAME, g, 22300, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `pwm34_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_pwm34.replay"), str);
      console.log(`  💾 SAVED VERIFIED WR -> runs/pwm_s3s4/pwm34_${tag}.replay!!`);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWM34_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) | bestWR=${(bestFin/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb" || msg.type === "diverse") {
        const r = msg.res;
        let improved = false;
        if (r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW JOINT PWM WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
          saveWR(msg.g, `${(r.finishF/1000).toFixed(3)}s`);
        }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 14) pool.length = 14;
        if (improved || totalFins % 35 === 0) syncAll();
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

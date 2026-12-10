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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.931s.replay");
const START_FRAME = Number(process.argv[3] || 8800);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 360);
const PWM_Q = Number(process.argv[6] || 10);
const OUT_DIR = path.join(REPO, "runs/pwm_s3_entry");

function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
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

// Extract continuous [steer, brake, throttle] duty-cycle curves from seed replay!
function extractCurves(toggles, aF, bF, nKnots) {
  const steer = new Array(nKnots).fill(0);
  const brake = new Array(nKnots).fill(0);
  const up = new Array(nKnots).fill(1);
  const span = (bF - aF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(aF + k * span);
    const b = Math.floor(aF + (k + 1) * span);
    let sSum = 0, bSum = 0, uSum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sSum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      bSum += c.down ? 1 : 0;
      uSum += c.up ? 1 : 0;
      cnt++;
    }
    steer[k] = cnt > 0 ? sSum / cnt : 0;
    brake[k] = cnt > 0 ? bSum / cnt : 0;
    up[k] = cnt > 0 ? uSum / cnt : 1;
  }
  return { steer, brake, up };
}

function extractS4Tail(sim, carId, toggles) {
  sim.resetCar(carId);
  let lipF = -1, px = 0, py = 0, pz = 0;
  for (let f = 0; f < 22200; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (lipF === -1 && s.nextCheckpointIndex >= 3 && s.position.z >= -52.0) {
      lipF = f + 1; px = s.position.x; py = s.position.y; pz = s.position.z; break;
    }
  }
  let arc = 0, curM = -1;
  const tail = [];
  for (let f = lipF; f < 22200; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curM) { if (curM !== -1) tail.push({ dEnd: arc, mask: curM }); curM = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.hasFinished) { tail.push({ dEnd: arc + 250, mask: curM }); break; }
  }
  return tail;
}

function sampleCurve(arr, frac01) {
  const n = arr.length;
  const pos = Math.min(n - 1, Math.max(0, frac01 * (n - 1)));
  const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), t = pos - i0;
  return arr[i0] * (1 - t) + arr[i1] * t;
}

// Evaluate Sigma-Delta PWM [steer, brake, up] across ENTIRE S3 (8800..z=-52) + 21.931s S4 tail!
function evalPwmEntry(sim, carId, baseSnap, startF, g, s4Tail, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  let eS = 0, dS = 0, eB = 0, dB = false, eU = 0, dU = true;
  let inS4 = false, ti = 0, arc = 0, px = 0, py = 0, pz = 0;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, finishF = -1, finV = 0;
  let minY = 999, minBankV = 999, minZLeft = 0;
  const span = 15250 - startF;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (!inS4) {
      const dt = f - startF;
      if (dt % PWM_Q === 0) {
        const p = dt / span;
        eS += sampleCurve(g.steer, p);
        if (eS >= 0.5) { dS = 1; eS -= 1.0; }
        else if (eS <= -0.5) { dS = -1; eS += 1.0; }
        else { dS = 0; }

        eB += sampleCurve(g.brake, p);
        if (eB >= 0.5) { dB = true; eB -= 1.0; }
        else { dB = false; }

        eU += sampleCurve(g.up, p);
        if (eU >= 0.5) { dU = true; eU -= 1.0; }
        else { dU = false; }
      }
      c = { up: dU, down: dB, right: dS === 1, left: dS === -1, reset: false };
    } else {
      while (ti < s4Tail.length - 1 && arc >= s4Tail[ti].dEnd) ti++;
      c = maskToCtrl(s4Tail[ti].mask);
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (cp1F > 0 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (x >= -205 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    if (!inS4 && cp2F > 0 && z >= -52.0) {
      inS4 = true; px = x; py = y; pz = z; arc = 0;
    } else if (inS4) {
      arc += Math.hypot(x - px, y - py, z - pz);
      px = x; py = y; pz = z;
    }
    if (cp2F > 0 && launchF === -1 && z >= -25.0) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; break; }
    if (!inS4 && f > 15250 && cp2F === -1) break;
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 267.1) * 7.5 : 99999;
  return { cp1F, cp1V, cp2F, cp2V, launchF, launchV, effLaunch, finishF, finV, minY, minBankV, minZLeft };
}

function bumpCurve(arr, lo, hi, mode, rng, bias = 0) {
  const u = arr.slice();
  const n = u.length;
  if (rng() < 0.50) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 3.5;
    const amp = ((rng() * 2 - 1) + bias) * (mode === "macro" ? 0.28 : 0.06);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      u[k] = Math.max(lo, Math.min(hi, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 2)) : 1;
    const step = mode === "macro" ? 0.22 : 0.05;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      u[idx] = Math.max(lo, Math.min(hi, u[idx] + ((rng() * 2 - 1) + bias) * step));
    }
  }
  return u;
}

function mutateCurves(inG, mode, rng) {
  const g = { steer: inG.steer.slice(), brake: inG.brake.slice(), up: inG.up.slice() };
  const r = rng();
  if (r < 0.42) g.steer = bumpCurve(g.steer, -1, 1, mode, rng, 0);
  else if (r < 0.70) g.brake = bumpCurve(g.brake, 0, 1, mode, rng, -0.25); // gentle bias toward LESS braking!
  else if (r < 0.86) g.up = bumpCurve(g.up, 0, 1, mode, rng, +0.30);       // gentle bias toward MORE throttle!
  else {
    g.steer = bumpCurve(g.steer, -1, 1, mode, rng, 0);
    g.brake = bumpCurve(g.brake, 0, 1, mode, rng, -0.2);
  }
  return g;
}

if (process.env.PWME_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const s4Tail = extractS4Tail(sim, carId, seedT);
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const initG = extractCurves(seedT, START_FRAME, 15250, 80);
  const initRes = evalPwmEntry(sim, carId, baseSnap, START_FRAME, initG, s4Tail, 22200);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [initG];
  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let bestEff = initRes.effLaunch;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, launches = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateCurves(parent, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalPwmEntry(sim, carId, baseSnap, START_FRAME, cand, s4Tail, bestFin + 80);
    evals++;
    if (res.launchF > 0 && res.minY >= 0.22) {
      launches++;
      if (res.finishF > 0) fins++;
      if ((res.finishF > 0 && res.finishF < bestFin + 20) || res.effLaunch < bestEff + 25) {
        process.send({ type: "hit", g: cand, res });
      }
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, launches, fins });
      launches = 0; fins = 0;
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
  const s4Tail = extractS4Tail(sim0, car0, seedT);
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const initG = extractCurves(seedT, START_FRAME, 15250, 80);
  const initRes = evalPwmEntry(sim0, car0, baseSnap, START_FRAME, initG, s4Tail, 22200);

  console.log(`MP Full-S3 Continuous PWM [steer, brake, up] (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | 80 knots | Q=${PWM_Q}ms`);
  console.log(`  Baseline: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3)+"s @ "+initRes.finV.toFixed(1) : "DNF"} | CP1=${(initRes.cp1F/1000).toFixed(3)}s@${initRes.cp1V.toFixed(1)} | CP2=${(initRes.cp2F/1000).toFixed(3)}s@${initRes.cp2V.toFixed(1)} | launch=${(initRes.launchF/1000).toFixed(3)}s@${initRes.launchV.toFixed(1)} | eff=${initRes.effLaunch.toFixed(1)}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let bestEff = initRes.effLaunch;
  let bestCp2 = initRes.cp2F > 0 ? initRes.cp2F : 99999;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalLaunches = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveHit(g, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalPwmEntry(sim0, car0, baseSnap, START_FRAME, g, s4Tail, 22300, rec);
    if (v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `pwme_${tag}.replay`), str);
      if (v.finishF > 0) fs.writeFileSync(path.join(OUT_DIR, "best_pwme_wr.replay"), str);
      else fs.writeFileSync(path.join(OUT_DIR, "best_pwme_s3.replay"), str);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestFin, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWME_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalLaunches += msg.launches; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) launches=${totalLaunches} fins=${totalFins} | bestWR=${(bestFin/1000).toFixed(3)}s | bestEff=${bestEff.toFixed(1)} | bestCP2=${(bestCp2/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp2F > 0 && r.cp2F < bestCp2) bestCp2 = r.cp2F;
        if (r.finishF > 0 && r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW FULL-S3 PWM WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | bankV=${r.minBankV.toFixed(1)}`);
          saveHit(msg.g, `wr_${(r.finishF/1000).toFixed(3)}s`);
        }
        if (r.effLaunch < bestEff) {
          bestEff = r.effLaunch; improved = true;
          console.log(`★★★ NEW FULL-S3 PWM EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | fin=${r.finishF > 0 ? (r.finishF/1000).toFixed(3)+"s" : "DNF"}`);
          saveHit(msg.g, `eff${Math.round(r.effLaunch)}`);
        }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => {
          const sa = a.res.finishF > 0 ? a.res.finishF - 5000 : a.res.effLaunch;
          const sb = b.res.finishF > 0 ? b.res.finishF - 5000 : b.res.effLaunch;
          return sa - sb;
        });
        if (pool.length > 16) pool.length = 16;
        if (improved || totalLaunches % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${(bestFin/1000).toFixed(3)}s | bestEff=${bestEff.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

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
const START_FRAME = Number(process.argv[3] || 10800);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const KNOTS = Number(process.argv[6] || 20);
const PWM_QUANTUM = Number(process.argv[7] || 15);
const OUT_DIR = path.join(REPO, "runs/pwm_s3");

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

// Extract donor S4 tail from z >= -52 (so ANY faster PWM S3 immediately finishes!)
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

// Genome: { u: Float[KNOTS] in [-1, 1], bStart: frame, bDur: ms, bMask: 6(DS)|7(WSD)|2(D) }
// Baseline matches 21.947s EXACTLY: u = all +1.0 (WD), bStart=12472, bDur=111, bMask=6 (DS)!
function evalPwmS3(sim, carId, baseSnap, startF, endSpan, genome, s4Tail, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0, curDir = 0;
  let inS4 = false, ti = 0, arc = 0, px = 0, py = 0, pz = 0;
  let cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, finishF = -1, finV = 0, finZ = 0, minY = 999, minZLeft = 0;
  const u = genome.u;
  const n = u.length;
  const bEnd = genome.bStart + genome.bDur;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (!inS4) {
      if (genome.bDur > 0 && f >= genome.bStart && f < bEnd) {
        c = maskToCtrl(genome.bMask);
      } else {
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
        c = { up: true, down: false, right: curDir === 1, left: curDir === -1, reset: false };
      }
    } else {
      while (ti < s4Tail.length - 1 && arc >= s4Tail[ti].dEnd) ti++;
      c = maskToCtrl(s4Tail[ti].mask);
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52) break;
    if (x >= -205 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    if (!inS4 && cp2F > 0 && z >= -52.0) {
      inS4 = true; px = x; py = y; pz = z; arc = 0;
    } else if (inS4) {
      arc += Math.hypot(x - px, y - py, z - pz);
      px = x; py = y; pz = z;
    }
    if (cp2F > 0 && launchF === -1 && z >= -25.0) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
    if (!inS4 && f > 15150 && cp2F === -1) break;
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 267.1) * 7.5 : 99999;
  return { cp2F, cp2V, launchF, launchV, effLaunch, finishF, finV, finZ, minY, minZLeft };
}

function mutateGenome(inG, mode, rng) {
  const g = { u: inG.u.slice(), bStart: inG.bStart, bDur: inG.bDur, bMask: inG.bMask };
  const n = g.u.length;
  const r = rng();
  if (r < 0.35) {
    // Smooth correlated Gaussian bump across 2-6 knots (discovers smooth analog steering curves!)
    const center = Math.floor(rng() * n);
    const width = 1.0 + rng() * 3.5;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.35 : 0.08);
    for (let k = 0; k < n; k++) {
      const d = (k - center) / width;
      g.u[k] = Math.max(-1, Math.min(1, g.u[k] + amp * Math.exp(-d * d)));
    }
  } else if (r < 0.78) {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
    const step = mode === "macro" ? 0.28 : 0.06;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      g.u[idx] = Math.max(-1, Math.min(1, g.u[idx] + (rng() * 2 - 1) * step));
    }
  } else {
    // Mutate the DS rotation pulse timing/duration (including shrinking it to 0ms!)
    if (rng() < 0.5) g.bStart = Math.max(11500, Math.min(13800, g.bStart + Math.round((rng() * 2 - 1) * (mode === "macro" ? 180 : 20))));
    if (rng() < 0.7) g.bDur = Math.max(0, Math.min(280, g.bDur + Math.round((rng() * 2 - 1) * (mode === "macro" ? 60 : 10))));
    if (rng() < 0.2) g.bMask = [6, 7, 2, 3][Math.floor(rng() * 4)];
  }
  return g;
}

if (process.env.PWM3_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const s4Tail = extractS4Tail(sim, carId, seedT);
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const endSpan = 15250 - START_FRAME;
  const initG = { u: new Array(KNOTS).fill(1.0), bStart: 12472, bDur: 111, bMask: 6 };
  const initRes = evalPwmS3(sim, carId, baseSnap, START_FRAME, endSpan, initG, s4Tail, 22200);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [initG];
  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let bestEff = initRes.effLaunch;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateGenome(parent, rng() < 0.55 ? "macro" : "fine", rng);
    const res = evalPwmS3(sim, carId, baseSnap, START_FRAME, endSpan, cand, s4Tail, bestFin + 80);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin || res.effLaunch < bestEff + 15) {
        process.send({ type: "hit", g: cand, res });
      }
    } else if (res.launchF > 0 && res.effLaunch < bestEff - 5) {
      process.send({ type: "hit", g: cand, res });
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
  const s4Tail = extractS4Tail(sim0, car0, seedT);
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const endSpan = 15250 - START_FRAME;
  const initG = { u: new Array(KNOTS).fill(1.0), bStart: 12472, bDur: 111, bMask: 6 };
  const initRes = evalPwmS3(sim0, car0, baseSnap, START_FRAME, endSpan, initG, s4Tail, 22200);

  console.log(`MP Sigma-Delta PWM Continuous Steering S3 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${KNOTS} knots | Q=${PWM_QUANTUM}ms`);
  console.log(`  PWM Baseline: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3)+"s @ "+initRes.finV.toFixed(1) : "DNF"} | CP2=${(initRes.cp2F/1000).toFixed(3)}s@${initRes.cp2V.toFixed(1)} | launch=${(initRes.launchF/1000).toFixed(3)}s@${initRes.launchV.toFixed(1)} | eff=${initRes.effLaunch.toFixed(1)}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let bestEff = initRes.effLaunch;
  let bestCp2V = initRes.cp2V;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveHit(g, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalPwmS3(sim0, car0, baseSnap, START_FRAME, endSpan, g, s4Tail, 22300, rec);
    if (v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `pwm3_${tag}.replay`), str);
      if (v.finishF > 0) fs.writeFileSync(path.join(OUT_DIR, "best_pwm3_wr.replay"), str);
      else fs.writeFileSync(path.join(OUT_DIR, "best_pwm3_s3.replay"), str);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestFin, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWM3_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) | bestWR=${(bestFin/1000).toFixed(3)}s | bestEff=${bestEff.toFixed(1)} | maxCP2V=${bestCp2V.toFixed(1)}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp2V > bestCp2V) bestCp2V = r.cp2V;
        if (r.finishF > 0 && r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW PWM-S3 WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | b=${msg.g.bStart}+${msg.g.bDur}ms`);
          saveHit(msg.g, `wr_${(r.finishF/1000).toFixed(3)}s`);
        }
        if (r.effLaunch < bestEff) {
          bestEff = r.effLaunch; improved = true;
          console.log(`★★★ NEW PWM-S3 EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | fin=${r.finishF > 0 ? (r.finishF/1000).toFixed(3)+"s" : "DNF"}`);
          saveHit(msg.g, `eff${Math.round(r.effLaunch)}`);
        }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => {
          const sa = a.res.finishF > 0 ? a.res.finishF - 5000 : a.res.effLaunch;
          const sb = b.res.finishF > 0 ? b.res.finishF - 5000 : b.res.effLaunch;
          return sa - sb;
        });
        if (pool.length > 16) pool.length = 16;
        if (improved || totalFins % 35 === 0) syncAll();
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

import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/mp_cmaes_s3_wide.mjs <seedReplay> <nProcs> <p1Gens> <p2Gens> <tag>
// Two-Phase 1000Hz Sigma-Delta PWM CMA-ES for the Wide-Sweep Straight-Shot S3 U-Turn:
//   Phase 1 (f=9350 -> 13150): Optimize U-turn entry + brake (9350..10350) to exit WIDE on the
//     far-left curb A=(-205.8, 10.31, -144.6) @ >=221 km/h, aligned toward inner-right apex B=(-108.9, -97.6).
//   Phase 2 (f=9350 -> 15650): Extend from Phase 1 winner with gentle ~2° -> 1° right PWM steering
//     directly through CP2 and up the Jump-2 ramp minimizing calibrated effCP2!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const P1_GENS = Number(process.argv[4] || 220);
const P2_GENS = Number(process.argv[5] || 450);
const TAG = process.argv[6] || "s3wide_r1";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3_wide", TAG);

const START_FRAME = 9350;
const KNOT_STEP = 100;
const N_BRK = 10; // 9350..10350 (1000ms early entry brake window)
const P1_END = 13200;
const P2_END = 15650;
const N_STEER_1 = Math.ceil((P1_END - START_FRAME) / KNOT_STEP) + 1; // 40 knots

// Target outer-curb exit A and inner-apex B (pure track geometry)
const AX = -205.8, AZ = -144.6;
const BX = -108.9, BZ = -97.6;
const AB_LEN = Math.hypot(BX - AX, BZ - AZ);
const UX = (BX - AX) / AB_LEN;
const UZ = (BZ - AZ) / AB_LEN;

function stepPWM(vec, nSteer, i, accS, accB) {
  const kf = Math.min(nSteer - 1.0001, i / KNOT_STEP);
  const k0 = Math.floor(kf);
  const frac = kf - k0;
  const steer = Math.max(-1, Math.min(1, vec[k0] * (1 - frac) + vec[k0 + 1] * frac));

  let down = false;
  if (i < N_BRK * 100) {
    const bf = Math.min(N_BRK - 1.0001, i / 100);
    const b0 = Math.floor(bf);
    const bfrac = bf - b0;
    const brk = Math.max(0, Math.min(1, vec[nSteer + b0] * (1 - bfrac) + vec[nSteer + b0 + 1] * bfrac));
    accB += brk;
    if (accB >= 0.5) { down = true; accB -= 1; }
  }

  accS += steer;
  let left = false, right = false;
  if (accS >= 0.5) { right = true; accS -= 1; }
  else if (accS <= -0.5) { left = true; accS += 1; }

  return { c: { up: !down, down, left, right }, accS, accB };
}

function evalPhase1(sim, carId, baseSnap, vec, rec = null) {
  sim.restore(baseSnap);
  let accS = 0, accB = 0;
  let minY = 999, minDistA = 999, bestAtA = null;
  let prevX = 0, prevZ = 0;
  let maxZNeg = 0;

  for (let i = 0; i <= P1_END - START_FRAME; i++) {
    const f = START_FRAME + i;
    const st = stepPWM(vec, N_STEER_1, i, accS, accB);
    accS = st.accS; accB = st.accB;
    const s = sim.step(carId, st.c, 1);
    if (rec) rec.recordFrame(st.c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.z < maxZNeg) maxZNeg = p.z;

    if (i > 1500 && p.y >= 9.0 && p.y <= 12.0) {
      const vx = (p.x - prevX) * 1000;
      const vz = (p.z - prevZ) * 1000;
      const v = Math.hypot(vx, vz);
      const distA = Math.hypot(p.x - AX, p.z - AZ);
      if (distA < minDistA) minDistA = distA;
      // Check when car crosses x >= -212 on the bottom straight headed in +x AND already rotating toward B!
      if (p.x >= -212 && p.x <= -194 && p.z <= -135 && vx > 30) {
        const align = (vx * UX + vz * UZ) / (v + 1e-6);
        const zErr = Math.abs(p.z - AZ);
        const xErr = Math.abs(p.x - AX);
        const vCap = Math.min(228.0, s.speedKmh);
        const alignPen = Math.max(0, 0.96 - align) * 4500.0;
        const score = f + zErr * 45.0 + xErr * 10.0 + (224.0 - vCap) * 20.0 + alignPen;
        if (!bestAtA || score < bestAtA.score) {
          bestAtA = { score, f, x: p.x, z: p.z, v: s.speedKmh, align };
        }
      }
    }
    prevX = p.x; prevZ = p.z;
    if (p.y < 0.1 || (i > 600 && s.speedKmh < 40)) break;
  }

  let fitness = 1e6 + minDistA * 1000 - maxZNeg * 10;
  if (bestAtA && minY >= 0.22) {
    fitness = bestAtA.score;
  }
  return { fitness, bestAtA, minDistA, minY };
}

const P2_START = 12650;
const N_STEER_2 = Math.ceil((P2_END - P2_START) / KNOT_STEP) + 1; // 31 knots (12650..15750)

function stepPWM2(vec, i, accS) {
  const kf = Math.min(N_STEER_2 - 1.0001, i / KNOT_STEP);
  const k0 = Math.floor(kf);
  const frac = kf - k0;
  const steer = Math.max(-1, Math.min(1, vec[k0] * (1 - frac) + vec[k0 + 1] * frac));
  accS += steer;
  let left = false, right = false;
  if (accS >= 0.5) { right = true; accS -= 1; }
  else if (accS <= -0.5) { left = true; accS += 1; }
  return { c: { up: true, down: false, left, right }, accS };
}

function evalPhase2(sim, carId, p2Snap, vec, rec = null) {
  sim.restore(p2Snap);
  let accS = 0;
  let cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minY = 999, minZLeft = 999, maxProg = -9999;
  let prevX = 0;

  for (let i = 0; i <= (P2_END - P2_START) + 150; i++) {
    const f = P2_START + i;
    const st = stepPWM2(vec, i, accS);
    accS = st.accS;
    const s = sim.step(carId, st.c, 1);
    if (rec) rec.recordFrame(st.c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.x < -150 && p.z < minZLeft) minZLeft = p.z;

    // Smooth dense progress: first towards B=(-108.9,-97.6), then past CP2 towards z=-25!
    let prog = -p.z;
    if (s.nextCheckpointIndex >= 3) {
      prog = 800 + (p.z + 82) * 4.0;
    } else if (p.z < -110 || p.x > -180) {
      const distB = Math.hypot(p.x - BX, p.z - BZ);
      prog = 500 - distB * 2.5;
    }
    if (prog > maxProg) maxProg = prog;

    if (cp2F < 0 && s.nextCheckpointIndex >= 3) {
      cp2F = f + 1;
      cp2V = s.speedKmh;
    }
    if (cp2F > 0 && launchF < 0 && p.z >= -25.0 && p.y >= 15.0) {
      launchF = f + 1;
      launchV = s.speedKmh;
      launchX = p.x;
      launchVx = (p.x - prevX) * 1000;
      break;
    }
    prevX = p.x;
    if (p.y < 0.1 || (i > 400 && s.speedKmh < 40)) break;
  }

  let fitness = 1e6 - maxProg * 100;
  let effCP2 = 99999, projX = 0;
  if (launchF > 0 && minY >= 0.22 && launchV >= 240.0) {
    projX = launchX + 3.5 * launchVx;
    const aimPen = Math.max(0, projX - (-155.5)) * 7.5 + Math.max(0, (-160.5) - projX) * 6.0;
    effCP2 = (launchF - 821) + (266.5 - launchV) * 5.0 + aimPen;
    fitness = effCP2;
  } else if (cp2F > 0 && minY >= 0.22) {
    fitness = 30000 + (cp2F - 14000) - cp2V * 2.0 - maxProg;
  }
  return { fitness, effCP2, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY, maxProg };
}

function extractP1Seed(toggles) {
  const vec = new Float64Array(N_STEER_1 + N_BRK);
  for (let k = 0; k < N_STEER_1; k++) {
    const f0 = START_FRAME + k * KNOT_STEP;
    let sum = 0;
    for (let f = f0; f < f0 + KNOT_STEP; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
    }
    vec[k] = sum / KNOT_STEP;
  }
  for (let b = 0; b < N_BRK; b++) {
    const f0 = START_FRAME + b * 100;
    let sum = 0;
    for (let f = f0; f < f0 + 100; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      if (c.down) sum += 1;
    }
    vec[N_STEER_1 + b] = sum / 100;
  }
  return vec;
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  let p2Snap = null;
  process.on("message", (msg) => {
    if (msg.type === "eval1") {
      const results = msg.batch.map(({ idx, vec }) => ({ idx, res: evalPhase1(sim, carId, baseSnap, vec) }));
      process.send({ type: "res", results });
    } else if (msg.type === "setP1") {
      sim.restore(baseSnap);
      let accS = 0, accB = 0;
      for (let i = 0; i < P2_START - START_FRAME; i++) {
        const st = stepPWM(msg.p1Best, N_STEER_1, i, accS, accB);
        accS = st.accS; accB = st.accB;
        sim.step(carId, st.c, 1);
      }
      p2Snap = sim.snapshot();
      process.send({ type: "p1Ready" });
    } else if (msg.type === "eval2") {
      const results = msg.batch.map(({ idx, vec }) => ({ idx, res: evalPhase2(sim, carId, p2Snap, vec) }));
      process.send({ type: "res", results });
    } else if (msg.type === "stop") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const car0 = sim0.createCar(sim0.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim0.snapshot();

  const workers = [];
  await Promise.all(Array.from({ length: N_PROCS }, () => new Promise((resolve) => {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, MP_WORKER: "1" } });
    w.once("message", (m) => { if (m.type === "ready") resolve(); });
    workers.push(w);
  })));

  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  let p1Winner = null, p2Snap0 = null;
  function saveP2Replay(vec, fname, latestName) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    let accS = 0, accB = 0;
    for (let i = 0; i < P2_START - START_FRAME; i++) {
      const st = stepPWM(p1Winner, N_STEER_1, i, accS, accB);
      accS = st.accS; accB = st.accB;
      sim0.step(car0, st.c, 1); rec.recordFrame(st.c);
    }
    evalPhase2(sim0, car0, p2Snap0, vec, rec);
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, latestName), str);
  }

  async function runCMA(phase, initMean, nSteer, maxGens, sigma0) {
    const N_DIM = initMean.length;
    const mean = Float64Array.from(initMean);
    const LAMBDA = 48, MU = 24;
    const weights = new Float64Array(MU);
    let sumW = 0;
    for (let i = 0; i < MU; i++) { weights[i] = Math.log(MU + 0.5) - Math.log(i + 1); sumW += weights[i]; }
    for (let i = 0; i < MU; i++) weights[i] /= sumW;
    let sumW2 = 0;
    for (let i = 0; i < MU; i++) sumW2 += weights[i] * weights[i];
    const muEff = 1 / sumW2;
    const cc = (4 + muEff / N_DIM) / (N_DIM + 4 + 2 * muEff / N_DIM);
    const cs = (muEff + 2) / (N_DIM + muEff + 5);
    const c1 = 2 / ((N_DIM + 1.3) ** 2 + muEff);
    const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N_DIM + 2) ** 2 + muEff));
    const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N_DIM + 1)) - 1) + cs;
    const chiN = Math.sqrt(N_DIM) * (1 - 1 / (4 * N_DIM) + 1 / (21 * N_DIM * N_DIM));
    let sigma = sigma0;
    const pc = new Float64Array(N_DIM);
    const ps = new Float64Array(N_DIM);
    const C = new Float64Array(N_DIM).fill(1.0);
    const D = new Float64Array(N_DIM).fill(1.0);

    let bestVec = Array.from(mean);
    let bestFit = 1e12, bestEff = 99999, bestCP2 = 99999;
    const t0 = Date.now();

    for (let gen = 1; gen <= maxGens; gen++) {
      const pop = [];
      for (let i = 0; i < LAMBDA; i++) {
        const x = new Float64Array(N_DIM);
        for (let d = 0; d < N_DIM; d++) {
          const lo = d < nSteer ? -1 : 0;
          x[d] = Math.max(lo, Math.min(1, mean[d] + sigma * D[d] * randn()));
        }
        pop.push({ idx: i, vec: Array.from(x) });
      }
      const batches = Array.from({ length: N_PROCS }, () => []);
      pop.forEach((p, i) => batches[i % N_PROCS].push({ idx: p.idx, vec: p.vec }));

      const allRes = new Array(LAMBDA);
      await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
        if (batches[wi].length === 0) return resolve();
        w.once("message", (msg) => { for (const r of msg.results) allRes[r.idx] = r.res; resolve(); });
        w.send({ type: phase === 1 ? "eval1" : "eval2", batch: batches[wi] });
      })));

      const order = pop.map((p, i) => ({ ...p, res: allRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
      let hits = 0;
      for (const o of order) {
        if (phase === 1) {
          if (o.res.bestAtA) hits++;
          if (o.res.fitness < bestFit) {
            bestFit = o.res.fitness; bestVec = o.vec;
            if (o.res.bestAtA) {
              const a = o.res.bestAtA;
              console.log(`🎯 [P1 gen ${gen}] A-HIT f=${(a.f/1000).toFixed(3)}s pos=(${a.x.toFixed(1)},${a.z.toFixed(1)}) v=${a.v.toFixed(1)} align=${a.align.toFixed(3)} score=${bestFit.toFixed(1)}`);
            }
          }
        } else {
          if (o.res.launchF > 0) hits++;
          if (o.res.effCP2 < bestEff - 0.5) {
            bestEff = o.res.effCP2; bestVec = o.vec;
            const r = o.res;
            console.log(`🔥🏆 [P2 gen ${gen}] WIDE effCP2=${bestEff.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)}`);
            saveP2Replay(o.vec, `wide_eff_${Math.round(bestEff)}_cp2_${(r.cp2F/1000).toFixed(3)}s.replay`, "best_wide_effcp2.replay");
          }
          if (o.res.cp2F > 0 && o.res.cp2F < bestCP2 - 3 && o.res.launchV >= 245) {
            bestCP2 = o.res.cp2F;
            const r = o.res;
            console.log(`⚡ [P2 gen ${gen}] WIDE minCP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)}`);
            saveP2Replay(o.vec, `wide_mincp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_wide_mincp2.replay");
          }
        }
      }

      const oldMean = Float64Array.from(mean);
      mean.fill(0);
      for (let i = 0; i < MU; i++) {
        const v = order[i].vec;
        for (let d = 0; d < N_DIM; d++) mean[d] += weights[i] * v[d];
      }
      let psNorm2 = 0;
      for (let d = 0; d < N_DIM; d++) {
        const step = (mean[d] - oldMean[d]) / (sigma * D[d]);
        ps[d] = (1 - cs) * ps[d] + Math.sqrt(cs * (2 - cs) * muEff) * step;
        psNorm2 += ps[d] * ps[d];
      }
      const hsig = Math.sqrt(psNorm2) / Math.sqrt(1 - (1 - cs) ** (2 * gen)) < (1.4 + 2 / (N_DIM + 1)) * chiN ? 1 : 0;
      for (let d = 0; d < N_DIM; d++) {
        const step = (mean[d] - oldMean[d]) / sigma;
        pc[d] = (1 - cc) * pc[d] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * step;
        let rankMu = 0;
        for (let i = 0; i < MU; i++) { const diff = (order[i].vec[d] - oldMean[d]) / sigma; rankMu += weights[i] * diff * diff; }
        C[d] = (1 - c1 - cmu) * C[d] + c1 * (pc[d] * pc[d] + (1 - hsig) * cc * (2 - cc) * C[d]) + cmu * rankMu;
        D[d] = Math.sqrt(Math.max(1e-6, Math.min(4.0, C[d])));
      }
      sigma = Math.max(0.005, Math.min(0.45, sigma * Math.exp((cs / damps) * (Math.sqrt(psNorm2) / chiN - 1))));

      if (gen % 25 === 0 || gen === maxGens) {
        const dt = (Date.now() - t0) / 1000;
        console.log(`[P${phase} gen ${gen}/${maxGens} | ${dt.toFixed(1)}s | ${((gen*LAMBDA)/dt).toFixed(0)}/s] hits=${hits}/${LAMBDA} | best=${phase===1?bestFit.toFixed(1):bestEff.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
      }
    }
    return bestVec;
  }

  console.log(`=== S3 WIDE-SWEEP 2-PHASE PWM CMA-ES (${N_PROCS} procs) | P1=${P1_GENS}g P2=${P2_GENS}g ===`);
  const p1Seed = extractP1Seed(toggles);
  const p1Best = await runCMA(1, p1Seed, N_STEER_1, P1_GENS, 0.22);
  p1Winner = p1Best;

  // Freeze Phase 1 up to P2_START=12650 in master & workers so P2 NEVER breaks the wide-sweep exit!
  sim0.restore(baseSnap);
  let aS = 0, aB = 0;
  for (let i = 0; i < P2_START - START_FRAME; i++) {
    const st = stepPWM(p1Best, N_STEER_1, i, aS, aB);
    aS = st.accS; aB = st.accB;
    sim0.step(car0, st.c, 1);
  }
  p2Snap0 = sim0.snapshot();
  await Promise.all(workers.map(w => new Promise(resolve => {
    w.once("message", m => { if (m.type === "p1Ready") resolve(); });
    w.send({ type: "setP1", p1Best });
  })));

  // Phase 2 optimizes ONLY the 31 steering knots from 12650..15750 (pure W, zero brake!)
  const p2Seed = new Float64Array(N_STEER_2).fill(0.45);
  for (let k = 12; k < N_STEER_2; k++) p2Seed[k] = 0.20;

  console.log(`\n=== STARTING PHASE 2 (FROZEN P1 @ f=${P2_START}): STRAIGHT-SHOT A -> B -> CP2 -> JUMP-2 LIP ===`);
  await runCMA(2, p2Seed, N_STEER_2, P2_GENS, 0.28);

  for (const w of workers) w.send({ type: "stop" });
  console.log(`=== S3 WIDE-SWEEP DONE ===`);
}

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

// CLI: node scripts/tas/mp_cmaes_uturn20.mjs <openerReplay> <startF> <nProcs> <gens> <sigma0> [outTag]
// Clean 20-param Pure-TAS U-turn + Left-Wall Hug (z=-144.8) + CP2 Right-Corner (x=-108.9) + Diagonal Jump-2 Touchdown CMA-ES!
const OPENER_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const START_FRAME = Number(process.argv[3] || 8750);
const N_PROCS = Number(process.argv[4] || 16);
const GENS = Number(process.argv[5] || 1000);
const SIGMA0 = Number(process.argv[6] || 0.22);
const OUT_TAG = process.argv[7] || "uturn20_9439";
const OUT_DIR = path.join(REPO, "runs/cmaes_uturn20", OUT_TAG);

// 20 normalized parameters x in [-1, 1]:
//  0: tBrake1  -> [START_FRAME, START_FRAME + 900]  (primary U-turn entry brake start)
//  1: dBrake1  -> [0, 950] ms                       (primary brake duration, S+steer)
//  2: tCoast1  -> [0, 600] ms                       (coast duration before/after brake)
//  3: tBrake2  -> [START_FRAME + 700, START_FRAME + 2200] (optional secondary micro-brake in U-turn)
//  4: dBrake2  -> [0, 450] ms                       (secondary micro-brake duration)
//  5: tBrake3  -> [START_FRAME + 3000, START_FRAME + 4200] (optional exit/left-wall micro-brake)
//  6: dBrake3  -> [0, 220] ms
//  7..19: 13 smooth steering knots u[0..12] in [-1, +1] spanning START_FRAME .. 15750 (500Hz Sigma-Delta PWM!)
const N = 20;
const CTRL_END_F = 15750;
const CTRL_SPAN = CTRL_END_F - START_FRAME;
const K_STEER = 13;

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
function map01(x, lo, hi) { return lo + 0.5 * (clamp(x, -1, 1) + 1) * (hi - lo); }

function evalUturn(sim, carId, baseSnap, startF, xVec, recordRec = null) {
  sim.restore(baseSnap);
  const tB1 = startF + map01(xVec[0], 0, 900);
  const dB1 = map01(xVec[1], 0, 950);
  const dC1 = map01(xVec[2], 0, 500);
  const tB2 = startF + map01(xVec[3], 700, 2200);
  const dB2 = map01(xVec[4], 0, 450);
  const tB3 = startF + map01(xVec[5], 3000, 4200);
  const dB3 = map01(xVec[6], 0, 220);

  let errS = 0, dir = 0;
  let stage = 0; // 0: U-turn apex, 1: left-wall exit, 2: CP2, 3: Jump-2 flight -> Final Deck landing
  let bestDist = 1e9;
  let minY = 999, minZ = 999, maxZAfterCP2 = -999;
  let cp2F = -1, cp2V = 0;
  let landF = -1, landX = 0, landZ = 0, landV = 0;
  const maxF = 19500;

  for (let f = startF; f < maxF; f++) {
    const dt = f - startF;
    let c;
    if (f < CTRL_END_F) {
      // 500Hz Sigma-Delta steering from 13 smooth knots
      if (dt % 2 === 0) {
        const pos = Math.min(K_STEER - 1, Math.max(0, (dt / CTRL_SPAN) * (K_STEER - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(K_STEER - 1, i0 + 1), frac = pos - i0;
        const val = clamp(xVec[7 + i0] * (1 - frac) + xVec[7 + i1] * frac, -1, 1);
        errS += val;
        if (errS >= 0.5) { dir = 1; errS -= 1.0; }
        else if (errS <= -0.5) { dir = -1; errS += 1.0; }
        else { dir = 0; }
      }
      const inB1 = f >= tB1 && f < tB1 + dB1;
      const inC1 = !inB1 && f >= tB1 + dB1 && f < tB1 + dB1 + dC1;
      const inB2 = dB2 > 15 && f >= tB2 && f < tB2 + dB2;
      const inB3 = dB3 > 15 && f >= tB3 && f < tB3 + dB3;
      const down = inB1 || inB2 || inB3;
      const up = !down && !inC1;
      c = { up, down, right: dir === 1, left: dir === -1, reset: false };
    } else {
      c = { up: true, down: false, right: false, left: false, reset: false };
    }

    const s = sim.step(carId, c, 1, maxF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (z < minZ) minZ = z;

    if (stage === 0) {
      const d = Math.hypot(x - (-241), z - (-43));
      if (d < bestDist) bestDist = d;
      if (z < -40 && x < -195) { stage = 1; bestDist = 1e9; }
    } else if (stage === 1) {
      // Reward getting close to left wall (z=-144) on U-turn exit
      const d = Math.hypot(x - (-190), z - (-142));
      if (d < bestDist) bestDist = d;
      if (z < -125 && x > -210) { stage = 2; bestDist = 1e9; }
    } else if (stage === 2) {
      const d = Math.hypot(x - (-100), z - (-82));
      if (d < bestDist) bestDist = d;
      if (x > -115 && x < -85 && z > -86 && z < -68 && y > 6) {
        cp2F = f + 1;
        cp2V = s.speedKmh;
        stage = 3;
        bestDist = 1e9;
      }
    } else if (stage === 3) {
      if (z > maxZAfterCP2) maxZAfterCP2 = z;
      if (z >= 158 && y >= 19.8 && y <= 21.5 && x >= -175 && x <= -110) {
        landF = f + 1;
        landX = x;
        landZ = z;
        landV = s.speedKmh;
        break;
      }
    }
  }

  let fitness;
  if (landF > 0 && minY >= 0.22) {
    // True Final Deck touchdown predictor (21.909s baseline = 19006.8!)
    fitness = landF + (landX - (-140.0)) * 13.5 - (landV - 180.0) * 8.0 - (landZ - 160.0) * 2.0;
  } else if (stage === 3) {
    // Passed CP2! Reward getting further along Jump-2 toward z=158 + faster CP2
    fitness = 26000 + (158 - Math.max(-90, maxZAfterCP2)) * 25.0 + (cp2F - 14650) * 1.5;
  } else {
    fitness = 45000 - stage * 6000 + Math.min(bestDist, 500) * 10.0;
  }
  return { fitness, landF, landX, landZ, landV, cp2F, cp2V, minZ, minY, stage, maxZAfterCP2 };
}

function jacobiEigen(A) {
  const n = A.length;
  const M = A.map(row => row.slice());
  const V = Array.from({ length: n }, (_, i) => {
    const r = new Array(n).fill(0); r[i] = 1; return r;
  });
  for (let sweep = 0; sweep < 40; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = M[p][q];
        if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
        if (Math.abs(apq) < 1e-12) continue;
        const tau = (M[q][q] - M[p][p]) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t), s = t * c;
        M[p][p] -= t * apq;
        M[q][q] += t * apq;
        M[p][q] = M[q][p] = 0;
        for (let k = 0; k < n; k++) {
          if (k !== p && k !== q) {
            const mkp = M[k][p], mkq = M[k][q];
            M[k][p] = M[p][k] = c * mkp - s * mkq;
            M[k][q] = M[q][k] = s * mkp + c * mkq;
          }
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    if (maxOff < 1e-10) break;
  }
  const D = new Array(n);
  for (let i = 0; i < n; i++) D[i] = Math.sqrt(Math.max(1e-12, M[i][i]));
  return { B: V, D };
}

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

if (process.env.CMA_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalUturn(sim, carId, baseSnap, START_FRAME, item.x),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim0.snapshot();

  // Clean physics-informed initial prior for U-turn + left-wall hug + CP2 right turn + Jump-2 left aim:
  // Brake at ~9150 for ~450ms, turn right (+1) through U-turn, straighten at left wall, right (+0.8) into CP2, slight left (-0.2) on Jump-2!
  const mean = [
    -0.1,  // tBrake1 ~ startF + 400
    0.0,   // dBrake1 ~ 475ms
    -0.6,  // dCoast1 ~ 100ms
    0.0,   // tBrake2
    -0.8,  // dBrake2 ~ 45ms
    0.0,   // tBrake3
    -0.9,  // dBrake3 ~ 11ms
    // 13 steering knots from startF (8750) .. 15750 (~540ms apart):
    0.8, 1.0, 1.0, 0.9, 0.6, 0.2, 0.0, 0.3, 0.8, 0.9, 0.4, -0.1, -0.25,
  ];
  const baseRes = evalUturn(sim0, car0, baseSnap, START_FRAME, mean);

  const lambda = Math.max(N_PROCS * 3, 48);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const muEff = 1 / weights.reduce((a, w) => a + w * w, 0);

  const cc = (4 + muEff / N) / (N + 4 + 2 * muEff / N);
  const cs = (muEff + 2) / (N + muEff + 5);
  const c1 = 2 / ((N + 1.3) * (N + 1.3) + muEff);
  const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N + 2) * (N + 2) + muEff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  let sigma = SIGMA0;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== 20-Param Pure-TAS U-Turn + Wall-Hug + Touchdown CMA-ES (${N_PROCS} procs) | N=${N} | lambda=${lambda} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | f=${START_FRAME} | Prior: stage=${baseRes.stage} CP2=${(baseRes.cp2F/1000).toFixed(3)}s Land=${(baseRes.landF/1000).toFixed(3)}s leftZ=${baseRes.minZ.toFixed(1)} fit=${baseRes.fitness.toFixed(1)}`);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CMA_WORKER: "1", MP_WID: String(i + 1) },
    }));
  }

  function evalBatchParallel(pop) {
    return new Promise((resolve) => {
      const out = new Array(pop.length);
      let done = 0;
      const chunks = Array.from({ length: N_PROCS }, () => []);
      pop.forEach((x, idx) => chunks[idx % N_PROCS].push({ idx, x }));
      workers.forEach((w, wi) => {
        const onMsg = (m) => {
          w.off("message", onMsg);
          for (const item of m.results) out[item.idx] = item.res;
          if (++done === workers.length) resolve(out);
        };
        w.on("message", onMsg);
        w.send({ type: "eval", batch: chunks[wi] });
      });
    });
  }

  function saveBest(xVec) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalUturn(sim0, car0, baseSnap, START_FRAME, xVec, rec);
    if (v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, "best_uturn20.replay"), str);
      if (v.landF > 0) fs.writeFileSync(path.join(OUT_DIR, `land_${Math.round(v.fitness)}.replay`), str);
    }
  }

  let bestFit = baseRes.fitness;
  let bestLand = baseRes.landF > 0 ? baseRes.fitness : 99999;
  const t0 = Date.now();

  for (let gen = 1; gen <= GENS; gen++) {
    const zs = [], ys = [], pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += B[i][j] * D[j] * z[j];
        y[i] = s;
      }
      const x = y.map((yi, i) => clamp(mean[i] + sigma * yi, -1, 1));
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);

    let lands = 0;
    for (const o of order) if (o.r.landF > 0) lands++;

    const top = order[0];
    if (top.r.fitness < bestFit) {
      bestFit = top.r.fitness;
      if (top.r.landF > 0) {
        bestLand = Math.min(bestLand, bestFit);
        console.log(`✈️🏆 [gen ${gen}] NEW PURE-TAS TOUCHDOWN: CP2=${(top.r.cp2F/1000).toFixed(3)}s @ ${top.r.cp2V.toFixed(1)} | Land=${(top.r.landF/1000).toFixed(3)}s @ ${top.r.landV.toFixed(1)} (x=${top.r.landX.toFixed(1)}, z=${top.r.landZ.toFixed(1)}) | leftZ=${top.r.minZ.toFixed(1)} | fit=${bestFit.toFixed(1)}`);
        saveBest(pop[top.i]);
      } else if (top.r.cp2F > 0 && gen % 5 === 0) {
        console.log(`🚀 [gen ${gen}] CP2=${(top.r.cp2F/1000).toFixed(3)}s @ ${top.r.cp2V.toFixed(1)} | maxZ=${top.r.maxZAfterCP2.toFixed(1)} | leftZ=${top.r.minZ.toFixed(1)} | fit=${bestFit.toFixed(1)}`);
        saveBest(pop[top.i]);
      }
    }

    const kMu = lands >= 4 ? Math.min(mu, lands) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0);
    const zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = clamp(mean[i] + sigma * yMean[i], -1, 1);

    const Bz = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let s = 0;
      for (let j = 0; j < N; j++) s += B[i][j] * zMean[j];
      Bz[i] = s;
    }
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) {
      ps[i] = (1 - cs) * ps[i] + Math.sqrt(cs * (2 - cs) * muEff) * Bz[i];
      psNorm2 += ps[i] * ps[i];
    }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let rankMu = 0;
        for (let m = 0; m < kMu; m++) {
          const idx = order[m].i;
          rankMu += (weights[m] / kwSum) * ys[idx][i] * ys[idx][j];
        }
        const val = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
        C[i][j] = C[j][i] = val;
      }
    }

    if (bestLand < 99999 && lands < lambda * 0.25) sigma *= 0.88;
    else sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.004, Math.min(0.32, sigma));

    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] lands=${lands}/${lambda} | bestFit=${bestFit.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  const dt = (Date.now() - t0) / 1000;
  console.log(`UTURN20 CMA-ES DONE in ${dt.toFixed(1)}s | bestFit=${bestFit.toFixed(1)}`);
  process.exit(0);
}

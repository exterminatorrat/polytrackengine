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

// CLI: node scripts/tas/mp_cmaes_jump2_air.mjs <seedReplay> <nProcs> <gens> <sigma0> [outTag]
// Optimizes the exact Jump-2 Ramp + Mid-Air WD/WS/WSD/WSA timings + Final-Deck tail shift (N=8 params!)
// Eval #0 reproduces the seed's exact Jump-2 + Final Deck!
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/cmaes_pwm/best_cma.replay");
const N_PROCS = Number(process.argv[3] || 16);
const GENS = Number(process.argv[4] || 400);
const SIGMA0 = Number(process.argv[5] || 35.0);
const OUT_TAG = process.argv[6] || "jump2_273";
const OUT_DIR = path.join(REPO, "runs/cmaes_jump2", OUT_TAG);

const START_F = 14400;
const IS_21909 = SEED_PATH.includes("21.909");
const DECK_START_BASE = IS_21909 ? 18378 : 18395; // handoff to seed's 1000Hz Final Deck

// 8 parameters (in milliseconds!):
//  0: dStart   (~14550) - start of WD on Jump-2 approach/ramp
//  1: tWS      (~15490) - release D, start WS (air pitch stabilization)
//  2: tWSD     (~17025) - start of mid-air WSD yaw trim
//  3: dWSD     (~79)    - duration of mid-air WSD
//  4: tWSA     (~17236) - start of mid-air WSA pre-rotation for Final Deck
//  5: tDeck    (~18395) - end of WSA / handoff to Final Deck
//  6: deckShift (~0)    - shift into seed's Final Deck playback (ms)
//  7: preD     (~0)     - optional short WA (-ms) or extra WD (+ms) right before tWS
const N = 8;

function evalJump2(sim, carId, baseSnap, seedT, p, cutoffF = 22300, recordRec = null) {
  sim.restore(baseSnap);
  const dStart = Math.round(p[0]);
  const tWS = Math.round(p[1]);
  const tWSD = Math.round(p[2]);
  const dWSD = Math.max(0, Math.round(p[3]));
  const tWSA = Math.round(p[4]);
  const tDeck = Math.round(p[5]);
  const deckShift = Math.round(p[6]);
  const preA = Math.round(p[7]); // if < 0, hold WA for -preA ms right before tWS

  let minY = 999, minX = 999, finF = -1, finV = 0, finZ = 0;
  let f176 = 0, x176 = 0, v176 = 0;

  for (let f = START_F; f < cutoffF; f++) {
    let c;
    if (f < dStart) {
      c = ReplayRecorder.getControlsAtFrame(seedT, f);
    } else if (f < tWS) {
      if (preA < 0 && f >= tWS + preA) c = { up: true, down: false, left: true, right: false, reset: false };
      else c = { up: true, down: false, left: false, right: true, reset: false };
    } else if (f < tDeck) {
      if (f >= tWSD && f < tWSD + dWSD) c = { up: true, down: true, left: false, right: true, reset: false };
      else if (f >= tWSA) c = { up: true, down: true, left: true, right: false, reset: false };
      else c = { up: true, down: true, left: false, right: false, reset: false };
    } else {
      c = ReplayRecorder.getControlsAtFrame(seedT, DECK_START_BASE + (f - tDeck) + deckShift);
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (f176 === 0 && f > 18000 && z >= 176 && y < 21.5) { f176 = f + 1; x176 = x; v176 = s.speedKmh; }
    if (z > 140 && x < minX) minX = x;
    if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }

  const fitness = (finF > 0 && minY >= 0.22)
    ? finF - (finV - 300.0) * 0.02
    : 25000 + (minX < 999 ? minX * 10.0 : 5000);
  return { fitness, finF, finV, finZ, minY, f176, x176, v176 };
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
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_F; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalJump2(sim, carId, baseSnap, seedT, item.x, msg.cutoffF),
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
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_F; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const mean = IS_21909
    ? [14700, 15473, 17008, 79, 17219, 18378, 0, 0]
    : [14550, 15490, 17025, 79, 17236, 18395, 0, 0];
  const baseRes = evalJump2(sim0, car0, baseSnap, seedT, mean, 22300);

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

  console.log(`=== 8-Param Jump-2 Ramp+Air (WD/WS/WSD/WSA) CMA-ES (${N_PROCS} procs) | N=${N} | lambda=${lambda} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base=${baseRes.finF > 0 ? (baseRes.finF/1000).toFixed(3)+"s @ "+baseRes.finV.toFixed(1)+" | x176="+baseRes.x176.toFixed(1)+" v176="+baseRes.v176.toFixed(1) : "DNF"}`);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CMA_WORKER: "1", MP_WID: String(i + 1) },
    }));
  }

  function evalBatchParallel(pop, cutoffF) {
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
        w.send({ type: "eval", batch: chunks[wi], cutoffF });
      });
    });
  }

  function saveWR(pVec, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_F; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalJump2(sim0, car0, baseSnap, seedT, pVec, 22350, rec);
    if (v.finF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `j2_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_j2.replay"), str);
      console.log(`  💾 SAVED JUMP2 WR -> runs/cmaes_jump2/${OUT_TAG}/j2_${tag}.replay!!`);
    }
  }

  let bestFin = baseRes.finF > 0 ? baseRes.finF : 22300;
  let bestX = mean.slice();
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
      const x = y.map((yi, i) => mean[i] + sigma * yi);
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop, bestFin + 100);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);

    let fins = 0;
    for (const o of order) if (o.r.finF > 0) fins++;

    const top = order[0];
    if (top.r.finF > 0 && top.r.finF < bestFin) {
      bestFin = top.r.finF;
      bestX = pop[top.i].slice();
      console.log(`🏆✈️ [gen ${gen}] NEW JUMP-2 WR: ${(top.r.finF/1000).toFixed(3)}s @ ${top.r.finV.toFixed(1)} | f176=${top.r.f176} x176=${top.r.x176.toFixed(1)} v176=${top.r.v176.toFixed(1)} | p=[${bestX.map(v=>Math.round(v)).join(",")}]`);
      saveWR(bestX, `${(top.r.finF/1000).toFixed(3)}s`);
    }

    if (fins === 0) {
      for (let i = 0; i < N; i++) mean[i] = 0.5 * mean[i] + 0.5 * bestX[i];
      sigma = Math.max(1.0, sigma * 0.78);
      continue;
    }

    const kMu = fins >= 3 ? Math.min(mu, fins) : fins;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0);
    const zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] += sigma * yMean[i];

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

    if (fins < lambda * 0.25) sigma *= 0.88;
    else sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(1.0, Math.min(120.0, sigma));

    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 20 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${(bestFin/1000).toFixed(3)}s | sigma=${sigma.toFixed(1)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  const dt = (Date.now() - t0) / 1000;
  console.log(`JUMP2 CMA-ES DONE in ${dt.toFixed(1)}s | bestWR=${(bestFin/1000).toFixed(3)}s`);
  process.exit(0);
}

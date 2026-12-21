// Summer 2 Time-Warp + Coupled Toggle-Edge CMA-ES Optimizer.
// At x = 0, reproduces the seed replay BIT-EXACTLY (100% finish rate on Gen 0!).
// Parameterizes 48D:
//   - warp[0..15]: smooth piecewise-linear cumulative time-warp Δt(f) across f=START_FRAME..seedFin
//     (compressing an early window automatically shifts ALL downstream toggles earlier!)
//   - dDurDown[0..15]: per-bin shift of `down` (brake) release edges (shortens/lengthens brake pulses)
//   - dDurSteer[0..15]: per-bin shift of `right`/`left` edges (adjusts turn/exit angles)
// Full 48x48 CMA-ES covariance matrix learns coupled upstream/downstream timing simultaneously!
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer2.track");

const SEED_PATH = path.resolve(process.argv[2] || path.join(REPO, "replays/summer2_wr_15.341s.replay"));
const START_FRAME = Number(process.argv[3] || 5400);
const N_PROCS = Number(process.argv[4] || 8);
const GENS = Number(process.argv[5] || 300);
const SIGMA0 = Number(process.argv[6] || 6.0); // ms
const OUT_DIR = path.resolve(process.argv[7] || path.join(REPO, "runs/summer2/warp_cmaes_r1"));

const K = 16;
const DIMS = K * 3; // 48D

function interp(arr, u) {
  const at = Math.max(0, Math.min(1, u)) * (arr.length - 1);
  const i0 = Math.floor(at), i1 = Math.min(arr.length - 1, i0 + 1), fr = at - i0;
  return arr[i0] * (1 - fr) + arr[i1] * fr;
}

function warpToggles(seedT, startF, endF, vec) {
  const span = Math.max(1, endF - startF);
  // Cumulative warp: warp[k] is local stretch/compress in bin k; integrate so upstream compression shifts downstream!
  const cumWarp = new Array(K);
  let acc = 0;
  for (let k = 0; k < K; k++) {
    acc += vec[k];
    cumWarp[k] = acc;
  }
  const dDown = vec.slice(K, 2 * K);
  const dSteer = vec.slice(2 * K, 3 * K);

  const out = { up: [], right: [], down: [], left: [], reset: [] };
  for (const ch of ["up", "right", "down", "left"]) {
    const arr = seedT[ch];
    const warped = [];
    for (let i = 0; i < arr.length; i++) {
      const f = arr[i];
      if (f < startF) {
        warped.push(f);
        continue;
      }
      const u = (f - startF) / span;
      let nf = f + interp(cumWarp, u);
      const isOff = (i & 1) === 1;
      if (ch === "down") {
        // Shift off-edge (or on-edge oppositely) to cleanly shorten/lengthen brake pulses
        nf += isOff ? interp(dDown, u) : -0.3 * interp(dDown, u);
      } else if (ch === "right") {
        nf += isOff ? interp(dSteer, u) : -0.3 * interp(dSteer, u);
      } else if (ch === "left") {
        nf -= isOff ? interp(dSteer, u) : -0.3 * interp(dSteer, u);
      } else if (ch === "up") {
        // Allow compressing coasting gaps (up-off followed by up-on)
        nf += isOff ? -0.5 * interp(dDown, u) : 0.5 * interp(dDown, u);
      }
      warped.push(Math.max(startF, Math.round(nf)));
    }
    // Clean non-decreasing and cancel zero-length pairs
    const cleaned = [];
    for (let i = 0; i < warped.length; i++) {
      let f = warped[i];
      if (cleaned.length > 0 && f <= cleaned[cleaned.length - 1]) {
        // Zero or inverted pulse: cancel the pair if both >= startF
        if (cleaned[cleaned.length - 1] >= startF) {
          cleaned.pop();
          continue;
        }
        f = cleaned[cleaned.length - 1] + 1;
      }
      cleaned.push(f);
    }
    out[ch] = cleaned;
  }
  return out;
}

function evalToggles(sim, carId, baseSnap, startF, toggles, cutoffF, finishPos) {
  sim.restore(baseSnap);
  let finishF = -1, finV = 0, finZ = 0, minY = 999, bestDist = 1e9, maxCp = 0;
  let cp0F = -1, cp1F = -1, cp1Z = 0, maxY = 0;
  // Pointer-based fast toggle lookup (O(1) per frame!)
  const idx = { up: 0, right: 0, down: 0, left: 0 };
  const state = { up: false, right: false, down: false, left: false, reset: false };
  for (const ch of ["up", "right", "down", "left"]) {
    const arr = toggles[ch];
    while (idx[ch] < arr.length && arr[idx[ch]] < startF) {
      state[ch] = !state[ch];
      idx[ch]++;
    }
  }

  for (let f = startF; f < cutoffF; f++) {
    for (const ch of ["up", "right", "down", "left"]) {
      const arr = toggles[ch];
      while (idx[ch] < arr.length && arr[idx[ch]] === f) {
        state[ch] = !state[ch];
        idx[ch]++;
      }
    }
    const s = sim.step(carId, state, 1);
    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
    if (p.y < 0.25) break;
    if (s.nextCheckpointIndex > maxCp) {
      maxCp = s.nextCheckpointIndex;
      if (maxCp === 1) cp0F = f + 1;
      if (maxCp === 2) { cp1F = f + 1; cp1Z = p.z; }
    }
    if (maxCp >= 2) {
      const d = Math.hypot(p.x - finishPos.x, p.y - finishPos.y, p.z - finishPos.z);
      if (d < bestDist) bestDist = d;
    }
    if (s.hasFinished) {
      finishF = f + 1; finV = s.speedKmh; finZ = p.z;
      break;
    }
  }
  let fitness;
  if (finishF > 0 && minY >= 0.25) {
    fitness = finishF - (finV - 300) * 0.005;
  } else {
    fitness = 40000 - maxCp * 8000 + Math.min(bestDist, 500) * 10;
  }
  return { fitness, finishF, finV, finZ, minY, maxY, cp0F, cp1F, cp1Z, maxCp, bestDist };
}

function jacobiEigen(A) {
  const n = A.length;
  const M = A.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => { const r = new Array(n).fill(0); r[i] = 1; return r; });
  for (let sw = 0; sw < 25; sw++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = M[p][q];
      if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
      if (Math.abs(apq) < 1e-12) continue;
      const tau = (M[q][q] - M[p][p]) / (2 * apq);
      const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t), s = t * c;
      M[p][p] -= t * apq; M[q][q] += t * apq; M[p][q] = M[q][p] = 0;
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
    if (maxOff < 1e-10) break;
  }
  return { B: V, D: new Array(n).fill(0).map((_, i) => Math.sqrt(Math.max(1e-12, M[i][i]))) };
}

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

if (process.env.S2_WARP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const finishPos = track.finishes[0];
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((it) => {
        const wt = warpToggles(seedT, START_FRAME, msg.seedFin, it.vec);
        return { idx: it.idx, res: evalToggles(sim, carId, baseSnap, START_FRAME, wt, msg.cutoffF, finishPos) };
      });
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim0.resetCar(car0);
  let seedFin = -1;
  for (let f = 0; f < 20000; f++) {
    const s = sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    if (s.hasFinished) { seedFin = f + 1; break; }
  }
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const finishPos = track0.finishes[0];
  const zeroVec = new Array(DIMS).fill(0);
  const baseRes = evalToggles(sim0, car0, baseSnap, START_FRAME, warpToggles(seedT, START_FRAME, seedFin, zeroVec), seedFin + 200, finishPos);
  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log(`START Warp-CMAES | seed=${path.basename(SEED_PATH)} (${(seedFin/1000).toFixed(3)}s) from=${START_FRAME} dims=${DIMS} gens=${GENS} sig0=${SIGMA0}ms | zeroCheck=${(baseRes.finishF/1000).toFixed(3)}s`);

  const N = DIMS;
  const lambda = Math.max(N_PROCS * 4, 32);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const muEff = 1 / weights.reduce((a, w) => a + w * w, 0);
  const cc = (4 + muEff / N) / (N + 4 + 2 * muEff / N);
  const cs = (muEff + 2) / (N + muEff + 5);
  const c1 = 2 / ((N + 1.3) ** 2 + muEff);
  const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N + 2) ** 2 + muEff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  const mean = new Array(N).fill(0);
  let sigma = SIGMA0;
  const pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  const C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, S2_WARP_WORKER: "1" } }));
  }

  let bestFin = seedFin;
  let cutoff = seedFin + 150;
  const t0 = Date.now();

  const saveVerified = (vec, expectedFin) => {
    const wt = warpToggles(seedT, START_FRAME, seedFin, vec);
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    let vFin = -1, vMinY = 999, vSpd = 0, vFinZ = 0, cp0F = -1, cp1F = -1, cp1Z = 0, maxY = 0;
    for (let f = 0; f < expectedFin + 30; f++) {
      const c = ReplayRecorder.getControlsAtFrame(wt, f);
      rec.recordFrame(c);
      const s = sim0.step(car0, c, 1);
      if (s.position.y < vMinY) vMinY = s.position.y;
      if (s.position.y > maxY) maxY = s.position.y;
      if (cp0F < 0 && s.nextCheckpointIndex >= 1) cp0F = f + 1;
      if (cp1F < 0 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1Z = s.position.z; }
      if (s.hasFinished) { vFin = f + 1; vSpd = s.speedKmh; vFinZ = s.position.z; break; }
    }
    if (vFin <= 0 || vMinY < 0.25) return null;
    const str = rec.serialize();
    fs.writeFileSync(path.join(OUT_DIR, `s2_warp_${(vFin/1000).toFixed(3)}s.replay`), str + "\n");
    fs.writeFileSync(path.join(OUT_DIR, "latest.replay"), str + "\n");
    return { vFin, vSpd, vFinZ, cp0F, cp1F, cp1Z, maxY };
  };

  for (let gen = 1; gen <= GENS; gen++) {
    const pop = [];
    for (let i = 0; i < lambda; i++) {
      const z = Array.from({ length: N }, () => randn());
      const x = new Array(N);
      for (let r = 0; r < N; r++) {
        let sum = 0;
        for (let k = 0; k < N; k++) sum += B[r][k] * D[k] * z[k];
        x[r] = Math.max(-180, Math.min(180, mean[r] + sigma * sum));
      }
      pop.push({ idx: i, z, x });
    }
    const chunks = Array.from({ length: N_PROCS }, () => []);
    for (let i = 0; i < lambda; i++) chunks[i % N_PROCS].push({ idx: i, vec: pop[i].x });
    const resArr = new Array(lambda);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      if (chunks[wi].length === 0) return resolve();
      const onMsg = (msg) => {
        if (msg.type === "res") {
          w.off("message", onMsg);
          for (const it of msg.results) resArr[it.idx] = it.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi], seedFin, cutoffF: cutoff });
    })));

    const ranked = pop.map((p, i) => ({ ...p, res: resArr[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    const finCount = ranked.filter((r) => r.res.finishF > 0).length;
    const top = ranked[0];
    if (top.res.finishF > 0 && top.res.finishF < bestFin) {
      const v = saveVerified(top.x, top.res.finishF);
      if (v && v.vFin < bestFin) {
        bestFin = v.vFin;
        cutoff = bestFin + 100;
        console.log(`GEN ${String(gen).padStart(3)} *** NEW PB ${(v.vFin/1000).toFixed(3)}s *** | CP0=${(v.cp0F/1000).toFixed(3)} CP1=${(v.cp1F/1000).toFixed(3)}(z=${v.cp1Z.toFixed(1)}) maxY=${v.maxY.toFixed(1)} finZ=${v.vFinZ.toFixed(1)} spd=${v.vSpd.toFixed(1)} (${((Date.now()-t0)/1000).toFixed(0)}s)`);
      }
    }

    // CMA-ES update (prefer finishers when >= 4 finish)
    const kMu = finCount >= 4 ? Math.min(mu, finCount) : mu;
    const wLocal = weights.slice(0, kMu);
    const wLocSum = wLocal.reduce((a, b) => a + b, 0);
    for (let i = 0; i < kMu; i++) wLocal[i] /= wLocSum;

    const oldMean = mean.slice();
    for (let r = 0; r < N; r++) {
      let sum = 0;
      for (let i = 0; i < kMu; i++) sum += wLocal[i] * ranked[i].x[r];
      mean[r] = sum;
    }
    const zMean = new Array(N).fill(0);
    for (let i = 0; i < kMu; i++) for (let r = 0; r < N; r++) zMean[r] += wLocal[i] * ranked[i].z[r];
    const Bz = new Array(N).fill(0);
    for (let r = 0; r < N; r++) for (let k = 0; k < N; k++) Bz[r] += B[r][k] * zMean[k];
    const cPs = Math.sqrt(cs * (2 - cs) * muEff);
    for (let r = 0; r < N; r++) ps[r] = (1 - cs) * ps[r] + cPs * Bz[r];
    const psNorm = Math.sqrt(ps.reduce((a, v) => a + v * v, 0));
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    const cPc = Math.sqrt(cc * (2 - cc) * muEff);
    for (let r = 0; r < N; r++) pc[r] = (1 - cc) * pc[r] + hsig * cPc * (mean[r] - oldMean[r]) / sigma;
    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let r = 0; r < N; r++) for (let c = r; c < N; c++) {
      let rankMu = 0;
      for (let i = 0; i < kMu; i++) rankMu += wLocal[i] * ((ranked[i].x[r] - oldMean[r]) / sigma) * ((ranked[i].x[c] - oldMean[c]) / sigma);
      C[r][c] = C[c][r] = (1 - c1a - cmu) * C[r][c] + c1 * pc[r] * pc[c] + cmu * rankMu;
    }
    sigma = Math.max(0.3, Math.min(25.0, sigma * Math.exp((cs / damps) * (psNorm / chiN - 1))));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 15 === 0 || gen === 1) {
      const topStr = top.res.finishF > 0 ? `${(top.res.finishF/1000).toFixed(3)}s(z=${top.res.finZ.toFixed(1)},y=${top.res.maxY.toFixed(1)})` : `DNF(cp=${top.res.maxCp},d=${top.res.bestDist.toFixed(1)})`;
      console.log(`gen=${String(gen).padStart(3)} best=${(bestFin/1000).toFixed(3)}s genBest=${topStr} fin=${finCount}/${lambda} sig=${sigma.toFixed(2)}ms (${((Date.now()-t0)/1000).toFixed(0)}s)`);
    }
  }
  for (const w of workers) w.send({ type: "exit" });
  console.log(`DONE | best=${(bestFin/1000).toFixed(3)}s`);
}

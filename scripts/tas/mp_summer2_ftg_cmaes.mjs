// Summer 2 Full-Throttle-Always + WSR Drift-Brake + Steer ΣΔ-PWM CMA-ES Optimizer.
// Always holds W (up=true, zero coasting) while optimizing continuous steer [-1,1] and
// brake/drift duty [0,1] knots jointly from START_FRAME to finish on N_PROCS cores.
//
// Usage:
//   node scripts/tas/mp_summer2_ftg_cmaes.mjs --seed replays/summer2_wr_15.341s.replay \
//        --from 5400 --knots 48 --quantum 4 --gens 300 --procs 8 --sigma 0.12 --out runs/summer2/ftg_cmaes_1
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

const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

const SEED_PATH = path.resolve(argOf("seed", path.join(REPO, "replays/summer2_wr_15.341s.replay")));
const START_FRAME = Number(argOf("from", 5400));
const N_PROCS = Number(argOf("procs", 8));
const GENS = Number(argOf("gens", 300));
const KNOTS = Number(argOf("knots", 48));
const PWM_Q = Number(argOf("quantum", 4));
const SIGMA0 = Number(argOf("sigma", 0.12));
const OUT_DIR = path.resolve(argOf("out", path.join(REPO, "runs/summer2/ftg_cmaes_1")));
const DIMS = KNOTS * 2; // [steer_0..K-1, brake_0..K-1]

function controlsFor(f, dt, endSpan, uSteer, uBrake, quantum, state) {
  if (f % quantum === 0) {
    const pos = Math.min(1, dt / Math.max(1, endSpan));
    const at = pos * (KNOTS - 1);
    const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), frac = at - i0;
    const sv = Math.max(-1, Math.min(1, uSteer[i0] * (1 - frac) + uSteer[i1] * frac));
    state.steerErr += sv;
    if (state.steerErr >= 0.5) { state.dir = 1; state.steerErr -= 1; }
    else if (state.steerErr <= -0.5) { state.dir = -1; state.steerErr += 1; }
    else state.dir = 0;

    // Brake duty in [0, 1]; negative values mean deadzone (0% brake)
    const bv = Math.max(0, Math.min(1, uBrake[i0] * (1 - frac) + uBrake[i1] * frac));
    state.brkErr += bv;
    if (state.brkErr >= 0.5) { state.brk = 1; state.brkErr -= 1; }
    else state.brk = 0;
  }
  return {
    up: true,
    down: state.brk > 0,
    left: state.dir < 0,
    right: state.dir > 0,
    reset: false,
  };
}

function evalCandidate(sim, carId, baseSnap, startF, endSpan, uSteer, uBrake, cutoffF, finishPos, recordRec = null) {
  sim.restore(baseSnap);
  const state = { steerErr: 0, dir: 0, brkErr: 0, brk: 0 };
  let finishF = -1, finV = 0, minY = 999, bestDist = 1e9, maxCp = 0;
  let cp0F = -1, cp1F = -1, cp1Z = 0, maxY = 0;
  for (let f = startF; f < cutoffF; f++) {
    const c = controlsFor(f, f - startF, endSpan, uSteer, uBrake, PWM_Q, state);
    const s = sim.step(carId, c, 1);
    if (recordRec) recordRec.recordFrame(c);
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
      finishF = f + 1;
      finV = s.speedKmh;
      break;
    }
  }
  let fitness;
  if (finishF > 0 && minY >= 0.25) {
    fitness = finishF - (finV - 300) * 0.01;
  } else {
    fitness = 40000 - maxCp * 8000 + Math.min(bestDist, 500) * 10;
  }
  return { fitness, finishF, finV, minY, maxY, cp0F, cp1F, cp1Z, maxCp, bestDist };
}

function extractKnots(toggles, aF, bF, n) {
  const uSteer = new Array(n).fill(0);
  const uBrake = new Array(n).fill(0);
  const span = (bF - aF) / n;
  for (let k = 0; k < n; k++) {
    const a = Math.floor(aF + k * span), b = Math.floor(aF + (k + 1) * span);
    let sSum = 0, bSum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sSum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      bSum += c.down ? 1 : 0;
      cnt++;
    }
    uSteer[k] = cnt ? sSum / cnt : 0;
    uBrake[k] = cnt ? bSum / cnt : 0;
  }
  return { uSteer, uBrake };
}

function jacobiEigen(A) {
  const n = A.length;
  const M = A.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => { const r = new Array(n).fill(0); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 30; sweep++) {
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

if (process.env.S2_FTG_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const finishPos = track.finishes[0];
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((item) => ({
        idx: item.idx,
        res: evalCandidate(sim, carId, baseSnap, START_FRAME, msg.endSpan, item.uSteer, item.uBrake, msg.cutoffF, finishPos),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  // Verify seed
  sim0.resetCar(car0);
  let seedFin = -1;
  for (let f = 0; f < 20000; f++) {
    const s = sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    if (s.hasFinished) { seedFin = f + 1; break; }
  }
  if (seedFin < 0) { console.error("Seed did not finish"); process.exit(1); }

  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const finishPos = track0.finishes[0];
  const endSpan = seedFin - START_FRAME;
  let cutoff = seedFin + 300;

  const { uSteer: s0, uBrake: b0 } = extractKnots(seedT, START_FRAME, seedFin, KNOTS);
  const mean = [...s0, ...b0];
  const baseRes = evalCandidate(sim0, car0, baseSnap, START_FRAME, endSpan, s0, b0, cutoff, finishPos);
  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log(`START seed=${path.basename(SEED_PATH)} (${(seedFin/1000).toFixed(3)}s) from=${START_FRAME} knots=${KNOTS} q=${PWM_Q} procs=${N_PROCS} gens=${GENS} | knotBase=${baseRes.finishF > 0 ? (baseRes.finishF/1000).toFixed(3)+'s' : 'DNF(cp='+baseRes.maxCp+')'}`);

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

  let sigma = SIGMA0;
  const pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  const C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, S2_FTG_WORKER: "1" } }));
  }

  let bestFin = seedFin;
  let bestFit = baseRes.finishF > 0 ? baseRes.fitness : 1e9;
  const t0 = Date.now();

  const saveVerified = (vec, expectedFin) => {
    const uS = vec.slice(0, KNOTS), uB = vec.slice(KNOTS);
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      rec.recordFrame(c);
      sim0.step(car0, c, 1);
    }
    const freshSnap = sim0.snapshot();
    const r = evalCandidate(sim0, car0, freshSnap, START_FRAME, endSpan, uS, uB, expectedFin + 100, finishPos, rec);
    if (r.finishF <= 0 || r.minY < 0.25) return null;
    // Full frame-0 re-verification
    const str = rec.serialize();
    const tCheck = ReplayRecorder.deserialize(str);
    sim0.resetCar(car0);
    let vFin = -1, vMinY = 999, vSpd = 0;
    for (let f = 0; f < r.finishF + 50; f++) {
      const s = sim0.step(car0, ReplayRecorder.getControlsAtFrame(tCheck, f), 1);
      if (s.position.y < vMinY) vMinY = s.position.y;
      if (s.hasFinished) { vFin = f + 1; vSpd = s.speedKmh; break; }
    }
    if (vFin <= 0 || vMinY < 0.25) return null;
    const fname = `s2_ftg_${(vFin / 1000).toFixed(3)}s.replay`;
    fs.writeFileSync(path.join(OUT_DIR, fname), str + "\n");
    fs.writeFileSync(path.join(OUT_DIR, "latest.replay"), str + "\n");
    return { vFin, vSpd, fname, cp0F: r.cp0F, cp1F: r.cp1F, cp1Z: r.cp1Z, maxY: r.maxY };
  };

  if (baseRes.finishF > 0 && baseRes.finishF < bestFin) {
    const v = saveVerified(mean, baseRes.finishF);
    if (v) { bestFin = v.vFin; cutoff = bestFin + 200; console.log(`GEN 0 NEW PB ${(v.vFin/1000).toFixed(3)}s | CP0=${(v.cp0F/1000).toFixed(3)} CP1=${(v.cp1F/1000).toFixed(3)}(z=${v.cp1Z.toFixed(1)}) maxY=${v.maxY.toFixed(1)} spd=${v.vSpd.toFixed(1)}`); }
  }

  for (let gen = 1; gen <= GENS; gen++) {
    const pop = [];
    for (let i = 0; i < lambda; i++) {
      const z = Array.from({ length: N }, () => randn());
      const x = new Array(N);
      for (let r = 0; r < N; r++) {
        let sum = 0;
        for (let k = 0; k < N; k++) sum += B[r][k] * D[k] * z[k];
        x[r] = mean[r] + sigma * sum;
      }
      // Keep steer in [-1.2, 1.2], brake in [-0.5, 1.1]
      for (let k = 0; k < KNOTS; k++) {
        x[k] = Math.max(-1.2, Math.min(1.2, x[k]));
        x[KNOTS + k] = Math.max(-0.5, Math.min(1.1, x[KNOTS + k]));
      }
      pop.push({ idx: i, z, x });
    }

    const chunks = Array.from({ length: N_PROCS }, () => []);
    for (let i = 0; i < lambda; i++) {
      chunks[i % N_PROCS].push({ idx: i, uSteer: pop[i].x.slice(0, KNOTS), uBrake: pop[i].x.slice(KNOTS) });
    }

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
      w.send({ type: "eval", batch: chunks[wi], endSpan, cutoffF: cutoff });
    })));

    const ranked = pop.map((p, i) => ({ ...p, res: resArr[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    const finCount = ranked.filter((r) => r.res.finishF > 0).length;
    const top = ranked[0];

    if (top.res.finishF > 0 && top.res.finishF < bestFin) {
      const v = saveVerified(top.x, top.res.finishF);
      if (v && v.vFin < bestFin) {
        bestFin = v.vFin;
        cutoff = bestFin + 180;
        console.log(`GEN ${String(gen).padStart(3)} *** NEW PB ${(v.vFin/1000).toFixed(3)}s *** | CP0=${(v.cp0F/1000).toFixed(3)} CP1=${(v.cp1F/1000).toFixed(3)}(z=${v.cp1Z.toFixed(1)}) maxY=${v.maxY.toFixed(1)} spd=${v.vSpd.toFixed(1)} (${((Date.now()-t0)/1000).toFixed(0)}s)`);
      }
    }
    if (top.res.fitness < bestFit) bestFit = top.res.fitness;

    // CMA-ES update
    const oldMean = mean.slice();
    for (let r = 0; r < N; r++) {
      let sum = 0;
      for (let i = 0; i < mu; i++) sum += weights[i] * ranked[i].x[r];
      mean[r] = sum;
    }
    const zMean = new Array(N).fill(0);
    for (let i = 0; i < mu; i++) for (let r = 0; r < N; r++) zMean[r] += weights[i] * ranked[i].z[r];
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
      for (let i = 0; i < mu; i++) {
        rankMu += weights[i] * ((ranked[i].x[r] - oldMean[r]) / sigma) * ((ranked[i].x[c] - oldMean[c]) / sigma);
      }
      C[r][c] = C[c][r] = (1 - c1a - cmu) * C[r][c] + c1 * pc[r] * pc[c] + cmu * rankMu;
    }
    sigma = Math.max(0.008, Math.min(0.45, sigma * Math.exp((cs / damps) * (psNorm / chiN - 1))));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 10 === 0 || gen === 1) {
      const topStr = top.res.finishF > 0 ? `${(top.res.finishF/1000).toFixed(3)}s(cp0=${(top.res.cp0F/1000).toFixed(3)},cp1=${(top.res.cp1F/1000).toFixed(3)},z=${top.res.cp1Z.toFixed(1)},y=${top.res.maxY.toFixed(1)})` : `DNF(cp=${top.res.maxCp},d=${top.res.bestDist.toFixed(1)})`;
      console.log(`gen=${String(gen).padStart(3)} best=${(bestFin/1000).toFixed(3)}s genBest=${topStr} fin=${finCount}/${lambda} sig=${sigma.toFixed(3)} (${((Date.now()-t0)/1000).toFixed(0)}s)`);
    }
  }
  for (const w of workers) w.send({ type: "exit" });
  console.log(`DONE best=${(bestFin/1000).toFixed(3)}s`);
}

// Summer 2 Stage 1 CMA-ES: Loop Top (f=5400) -> CP0 -> Jump -> CP1 (x=200, y=15, z in [-289,-251]).
// Always full throttle (up=true, zero coasting!) with 24 analogue steer knots + optional brake duty.
// Targets earliest CP1 with high speed (280+ km/h) and clean inside landing (z in [-285, -270], fwdZ >= 0)
// so Stage 2 (100Hz FTG PPO from CP1) immediately drives a sub-15.15s lap!
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { forwardVectorFromQuat } from "../../sim/geometry.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer2.track");

const SEED_PATH = path.resolve(process.argv[2] || path.join(REPO, "replays/summer2_wr_15.341s.replay"));
const START_FRAME = Number(process.argv[3] || 5400);
const N_PROCS = Number(process.argv[4] || 8);
const GENS = Number(process.argv[5] || 200);
const OUT_DIR = path.resolve(process.argv[6] || path.join(REPO, "runs/summer2/s1_cp1_cmaes"));
const KNOTS = 24;
const SPAN = 4500; // 5400..9900
const QUANTUM = 4;
const DIMS = KNOTS; // Pure full-throttle steer knots!

function evalCand(sim, carId, baseSnap, startF, uSteer, recordRec = null) {
  sim.restore(baseSnap);
  let sErr = 0, dir = 0;
  let cp0F = -1, cp0V = 0, cp0Z = 0;
  let cp1F = -1, cp1V = 0, cp1Z = 0, cp1Y = 0, cp1FwdZ = 0;
  let minY = 999, maxX = -999;
  for (let f = startF; f < startF + SPAN; f++) {
    const dt = f - startF;
    if (f % QUANTUM === 0) {
      const at = Math.min(1, dt / (SPAN - 1)) * (KNOTS - 1);
      const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), fr = at - i0;
      const sv = Math.max(-1, Math.min(1, uSteer[i0] * (1 - fr) + uSteer[i1] * fr));
      sErr += sv;
      if (sErr >= 0.5) { dir = 1; sErr -= 1; }
      else if (sErr <= -0.5) { dir = -1; sErr += 1; }
      else dir = 0;
    }
    const c = { up: true, down: false, left: dir < 0, right: dir > 0, reset: false };
    const s = sim.step(carId, c, 1);
    if (recordRec) recordRec.recordFrame(c);
    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y < 0.25) break;
    if (cp0F < 0 && s.nextCheckpointIndex >= 1) {
      cp0F = f + 1; cp0V = s.speedKmh; cp0Z = p.z;
    }
    if (cp1F < 0 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh; cp1Z = p.z; cp1Y = p.y;
      const fwd = forwardVectorFromQuat(s.quaternion);
      cp1FwdZ = fwd[2];
      break;
    }
  }
  if (cp1F < 0 || minY < 0.25) {
    const pen = cp0F > 0 ? 15000 - maxX * 15 : 25000 - maxX * 15;
    return { fitness: pen, cp0F, cp1F, cp1Z, cp1V, cp1FwdZ, maxX, minY };
  }
  // Reward earliest CP1, high speed, inside Z (avoiding z < -286 wall-hug), and positive fwdZ (turning toward wallride!)
  const wallPen = Math.max(0, -285.5 - cp1Z) * 18.0;
  const insideBonus = Math.min(12, Math.max(0, cp1Z - (-287.7))) * 3.0;
  const spdBonus = (cp1V - 275) * 2.5;
  const yawBonus = cp1FwdZ * 60.0; // +0.20 fwdZ = turning right toward wallride = +12ms value
  const fitness = cp1F + wallPen - insideBonus - spdBonus - yawBonus;
  return { fitness, cp0F, cp0V, cp0Z, cp1F, cp1V, cp1Z, cp1Y, cp1FwdZ, minY };
}

function extractSteerKnots(toggles, aF, span, n) {
  const u = new Array(n).fill(0);
  const step = span / n;
  for (let k = 0; k < n; k++) {
    const a = Math.floor(aF + k * step), b = Math.floor(aF + (k + 1) * step);
    let s = 0, c = 0;
    for (let f = a; f < b; f++) {
      const ctrl = ReplayRecorder.getControlsAtFrame(toggles, f);
      s += (ctrl.right ? 1 : 0) - (ctrl.left ? 1 : 0);
      c++;
    }
    u[k] = c ? s / c : 0;
  }
  return u;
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

if (process.env.S2_CP1_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((it) => ({ idx: it.idx, res: evalCand(sim, carId, baseSnap, START_FRAME, it.u) }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const mean = extractSteerKnots(seedT, START_FRAME, SPAN, KNOTS);
  const base = evalCand(sim0, car0, baseSnap, START_FRAME, mean);
  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log(`START S1->CP1 CMA-ES | from=${START_FRAME} knots=${KNOTS} gens=${GENS} | base: CP0=${base.cp0F} CP1=${base.cp1F} z=${base.cp1Z?.toFixed(1)} v=${base.cp1V?.toFixed(1)} fit=${base.fitness.toFixed(1)}`);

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

  let sigma = 0.20;
  const pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  const C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, S2_CP1_WORKER: "1" } }));
  }

  let bestFit = 1e9, bestCp1 = 99999;
  const t0 = Date.now();

  const saveVec = (vec, label) => {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      rec.recordFrame(c);
      sim0.step(car0, c, 1);
    }
    const snap = sim0.snapshot();
    const r = evalCand(sim0, car0, snap, START_FRAME, vec, rec);
    if (r.cp1F <= 0) return null;
    // Append 2s of WR so prefix-replay always has enough frames
    for (let k = 0; k < 2000; k++) rec.recordFrame({ up: true, down: false, left: false, right: true, reset: false });
    const str = rec.serialize();
    fs.writeFileSync(path.join(OUT_DIR, `${label}.replay`), str + "\n");
    fs.writeFileSync(path.join(OUT_DIR, "latest.replay"), str + "\n");
    return r;
  };

  for (let gen = 1; gen <= GENS; gen++) {
    const pop = [];
    for (let i = 0; i < lambda; i++) {
      const z = Array.from({ length: N }, () => randn());
      const x = new Array(N);
      for (let r = 0; r < N; r++) {
        let sum = 0;
        for (let k = 0; k < N; k++) sum += B[r][k] * D[k] * z[k];
        x[r] = Math.max(-1.2, Math.min(1.2, mean[r] + sigma * sum));
      }
      pop.push({ idx: i, z, x });
    }
    const chunks = Array.from({ length: N_PROCS }, () => []);
    for (let i = 0; i < lambda; i++) chunks[i % N_PROCS].push({ idx: i, u: pop[i].x });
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
      w.send({ type: "eval", batch: chunks[wi] });
    })));

    const ranked = pop.map((p, i) => ({ ...p, res: resArr[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    const top = ranked[0];
    if (top.res.cp1F > 0 && top.res.fitness < bestFit) {
      bestFit = top.res.fitness;
      if (top.res.cp1F < bestCp1) bestCp1 = top.res.cp1F;
      saveVec(top.x, `cp1_${(top.res.cp1F/1000).toFixed(3)}s`);
      console.log(`GEN ${String(gen).padStart(3)} ★ CP0=${(top.res.cp0F/1000).toFixed(3)}s | CP1=${(top.res.cp1F/1000).toFixed(3)}s (z=${top.res.cp1Z.toFixed(1)}, v=${top.res.cp1V.toFixed(1)}, fwdZ=${top.res.cp1FwdZ.toFixed(2)}) | fit=${bestFit.toFixed(1)} (${((Date.now()-t0)/1000).toFixed(0)}s)`);
    }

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
      for (let i = 0; i < mu; i++) rankMu += weights[i] * ((ranked[i].x[r] - oldMean[r]) / sigma) * ((ranked[i].x[c] - oldMean[c]) / sigma);
      C[r][c] = C[c][r] = (1 - c1a - cmu) * C[r][c] + c1 * pc[r] * pc[c] + cmu * rankMu;
    }
    sigma = Math.max(0.01, Math.min(0.45, sigma * Math.exp((cs / damps) * (psNorm / chiN - 1))));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));
  }
  for (const w of workers) w.send({ type: "exit" });
  console.log(`DONE | bestCP1=${(bestCp1/1000).toFixed(3)}s | bestFit=${bestFit.toFixed(1)}`);
}

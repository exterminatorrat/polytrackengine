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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.914s.replay");
const N_PROCS = Number(process.argv[3] || 16);
const GENS = Number(process.argv[4] || 500);
const KNOTS = Number(process.argv[5] || 16);
const PWM_Q = Number(process.argv[6] || 15);
const OUT_DIR = path.join(REPO, "runs/cmaes_s1");

// Exact 21.914s state at f=3500 on flat road BEFORE bevel hook:
const TGT_X = 213.767;
const TGT_Z = -3.267;
const TGT_V = 208.16;
const TGT_FZ = -0.1019;

function extractKnots(toggles, aF, bF, nKnots) {
  const u = new Array(nKnots).fill(0);
  const span = (bF - aF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(aF + k * span), b = Math.floor(aF + (k + 1) * span);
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

function evalS1Splice(sim, carId, baseSnap, seedT, u, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0, dir = 0, spliceF = -1, spZ = 0, spV = 0, spFz = 0, minX = 320, v2405 = 0;
  const n = u.length, span = 3500;

  for (let f = 0; f < 3650; f++) {
    if (f % PWM_Q === 0) {
      const pos = Math.min(n - 1, Math.max(0, (f / span) * (n - 1)));
      const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), frac = pos - i0;
      const val = Math.max(-1, Math.min(1, u[i0] * (1 - frac) + u[i1] * frac));
      err += val;
      if (err >= 0.5) { dir = 1; err -= 1.0; }
      else if (err <= -0.5) { dir = -1; err += 1.0; }
      else { dir = 0; }
    }
    const c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, 3650);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (x < minX) minX = x;
    if (y < 52.0 || y > 62.0) return { fitness: 50000 - (320 - minX) * 100, spliceF: -1, finF: -1 };
    if (f + 1 === 2405) v2405 = s.speedKmh;
    if (x <= TGT_X) {
      const q = s.quaternion;
      spFz = 1 - 2 * (q.x * q.x + q.y * q.y);
      spliceF = f + 1; spZ = z; spV = s.speedKmh;
      break;
    }
  }
  if (spliceF === -1) return { fitness: 45000 - (320 - minX) * 100, spliceF: -1, finF: -1 };

  const zErr = Math.abs(spZ - TGT_Z);
  const vErr = Math.abs(spV - TGT_V);
  const fzErr = Math.abs(spFz - TGT_FZ);
  // Smooth continuous fitness (lower is better!):
  let fitness = 25000 + (spliceF - 3500) * 10.0 + zErr * 600.0 + fzErr * 5000.0 + vErr * 60.0;

  let finF = -1, finV = 0, cp1F = -1, minY = 999;
  if (zErr < 0.8 && fzErr < 0.05 && vErr < 6.0) {
    for (let f = spliceF; f < 22100; f++) {
      const sf = 3500 + (f - spliceF);
      const c = ReplayRecorder.getControlsAtFrame(seedT, sf);
      const s = sim.step(carId, c, 1, 22100);
      if (recordRec) recordRec.recordFrame(c);
      if (s.position.y < minY) minY = s.position.y;
      if (s.position.y < 0.22) break;
      if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
      if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
    }
    if (finF > 0 && minY >= 0.22) {
      fitness = finF - (finV - 300.0) * 0.02;
    } else if (cp1F > 0) {
      fitness = 23000 + (cp1F - 9489) * 10.0 + zErr * 100 + fzErr * 1000;
    }
  }
  return { fitness, spliceF, spZ, spV, spFz, v2405, cp1F, finF, finV, minY };
}

function jacobiEigen(A) {
  const n = A.length;
  const M = A.map(row => row.slice());
  const V = Array.from({ length: n }, (_, i) => { const r = new Array(n).fill(0); r[i] = 1; return r; });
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

if (process.env.CMAS1_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalS1Splice(sim, carId, baseSnap, seedT, item.u),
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
  const baseSnap = sim0.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const N = KNOTS;
  const mean = extractKnots(seedT, 0, 3500, N);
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

  let sigma = 0.16;
  let pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== Parallel CMA-ES Smooth S1 Splice (${N_PROCS} OS procs) | N=${N} | lambda=${lambda} | Q=${PWM_Q}ms ===`);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CMAS1_WORKER: "1", MP_WID: String(i + 1) },
    }));
  }

  function evalBatchParallel(pop) {
    return new Promise((resolve) => {
      const out = new Array(pop.length);
      let done = 0;
      const chunks = Array.from({ length: N_PROCS }, () => []);
      pop.forEach((u, idx) => chunks[idx % N_PROCS].push({ idx, u }));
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

  function saveWR(u, tag) {
    const rec = new ReplayRecorder();
    const v = evalS1Splice(sim0, car0, baseSnap, seedT, u, rec);
    if (v.finF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `cma_s1_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_cma_s1_wr.replay"), str);
      console.log(`  💾 SAVED SMOOTH-START CMA-ES WR -> runs/cmaes_s1/cma_s1_${tag}.replay!!`);
    }
  }

  let bestFin = 99999, bestFit = 1e9;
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
      const x = y.map((yi, i) => Math.max(-1, Math.min(1, mean[i] + sigma * yi)));
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);
    let fins = 0;
    for (const o of order) if (o.r.finF > 0) fins++;

    const top = order[0];
    if (top.r.finF > 0 && top.r.finF < bestFin) {
      bestFin = top.r.finF; bestFit = top.r.fitness;
      console.log(`🏆🏆🏆 [gen ${gen}] NEW SMOOTH-START CMA-ES WR: ${(top.r.finF/1000).toFixed(3)}s @ ${top.r.finV.toFixed(1)} | splice=${top.r.spliceF}ms (gain=${3500-top.r.spliceF}ms!) | v2405=${top.r.v2405.toFixed(1)} | z=${top.r.spZ.toFixed(2)} fz=${top.r.spFz.toFixed(3)}`);
      saveWR(pop[top.i], `${(top.r.finF/1000).toFixed(3)}s`);
    } else if (top.r.fitness < bestFit) {
      bestFit = top.r.fitness;
      if (top.r.spliceF > 0 && bestFin === 99999 && gen % 5 === 0) {
        console.log(`🎯 [gen ${gen}] APPROACH: f=${top.r.spliceF} | z=${top.r.spZ.toFixed(2)} (tgt ${TGT_Z}) | v=${top.r.spV.toFixed(1)} (tgt ${TGT_V}) | fz=${top.r.spFz.toFixed(3)} (tgt ${TGT_FZ}) | CP1=${top.r.cp1F > 0 ? (top.r.cp1F/1000).toFixed(3)+"s" : "-"}`);
      }
    }

    const kMu = fins >= 3 ? Math.min(mu, fins) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0), zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1, Math.min(1, mean[i] + sigma * yMean[i]));

    const Bz = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let s = 0; for (let j = 0; j < N; j++) s += B[i][j] * zMean[j]; Bz[i] = s;
    }
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) { ps[i] = (1 - cs) * ps[i] + Math.sqrt(cs * (2 - cs) * muEff) * Bz[i]; psNorm2 += ps[i] * ps[i]; }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let rankMu = 0;
        for (let m = 0; m < kMu; m++) { const idx = order[m].i; rankMu += (weights[m] / kwSum) * ys[idx][i] * ys[idx][j]; }
        C[i][j] = C[j][i] = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
      }
    }
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.002, Math.min(0.25, sigma));
    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"} | fit=${bestFit.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`CMA-ES S1 DONE | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
  process.exit(0);
}

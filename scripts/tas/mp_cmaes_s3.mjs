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

// CLI: node scripts/tas/mp_cmaes_s3.mjs <openerReplay> <ctrlDonorReplay> <startF> <nProcs> <gens> <sigma0> [outTag]
const OPENER_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const DONOR_PATH = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const START_FRAME = Number(process.argv[4] || 8750);
const N_PROCS = Number(process.argv[5] || 16);
const GENS = Number(process.argv[6] || 600);
const SIGMA0 = Number(process.argv[7] || 0.12);
const OUT_TAG = process.argv[8] || "s3_9439";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3", OUT_TAG);

const K_STEER = 32;
const K_THROT = 16;
const N = K_STEER + K_THROT;
const SPAN_F = 6800; // START_FRAME .. START_FRAME + 6800 (~15550-15650)
const PWM_Q = 2;     // 500 Hz

function extractMeanFromDonor(donorT, donorStartF) {
  const m = new Array(N).fill(0);
  const sSpan = SPAN_F / K_STEER;
  for (let k = 0; k < K_STEER; k++) {
    const a = Math.floor(donorStartF + k * sSpan), b = Math.floor(donorStartF + (k + 1) * sSpan);
    let sum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(donorT, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      cnt++;
    }
    m[k] = cnt > 0 ? sum / cnt : 0;
  }
  const tSpan = SPAN_F / K_THROT;
  for (let k = 0; k < K_THROT; k++) {
    const a = Math.floor(donorStartF + k * tSpan), b = Math.floor(donorStartF + (k + 1) * tSpan);
    let sum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(donorT, f);
      sum += (c.up ? 1 : 0) - (c.down ? 1 : 0);
      cnt++;
    }
    m[K_STEER + k] = cnt > 0 ? sum / cnt : 1;
  }
  return m;
}

// Smooth S3 progress + Jump-2 lip launch evaluator (START_FRAME -> z >= -20 on Jump-2 ramp)
function evalS3(sim, carId, baseSnap, startF, xVec, recordRec = null) {
  sim.restore(baseSnap);
  let errS = 0, errT = 0, dir = 0, up = true, down = false;
  let stage = 0; // 0: heading to U-turn apex, 1: exiting to left wall, 2: heading to CP2, 3: heading to Jump-2 lip
  let minY = 999, minZ = 999, maxZAfterCP2 = -999;
  let cp1F = -1, cp2F = -1, cp2V = 0;
  let lipF = -1, lipV = 0, lipX = 0, lipVx = 0, prevX = 0;
  let bestDist = 1e9;
  const maxF = startF + SPAN_F + 300;

  for (let f = startF; f < maxF; f++) {
    const dt = f - startF;
    if (dt % PWM_Q === 0) {
      const posS = Math.min(K_STEER - 1, Math.max(0, (dt / SPAN_F) * (K_STEER - 1)));
      const i0 = Math.floor(posS), i1 = Math.min(K_STEER - 1, i0 + 1), fracS = posS - i0;
      const valS = Math.max(-1, Math.min(1, xVec[i0] * (1 - fracS) + xVec[i1] * fracS));
      errS += valS;
      if (errS >= 0.5) { dir = 1; errS -= 1.0; }
      else if (errS <= -0.5) { dir = -1; errS += 1.0; }
      else { dir = 0; }

      const posT = Math.min(K_THROT - 1, Math.max(0, (dt / SPAN_F) * (K_THROT - 1)));
      const t0 = Math.floor(posT), t1 = Math.min(K_THROT - 1, t0 + 1), fracT = posT - t0;
      const valT = Math.max(-1, Math.min(1, xVec[K_STEER + t0] * (1 - fracT) + xVec[K_STEER + t1] * fracT));
      errT += valT;
      if (errT >= 0.5) { up = true; down = false; errT -= 1.0; }
      else if (errT <= -0.5) { up = false; down = true; errT += 1.0; }
      else { up = false; down = false; }
    }

    const c = { up, down, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, maxF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (z < minZ) minZ = z;

    if (cp1F < 0 && x < -177.5 && y < 5 && z > -15) cp1F = f + 1;
    if (stage === 0) {
      const d = Math.hypot(x - (-241), z - (-43));
      if (d < bestDist) bestDist = d;
      if (z < -40 && x < -200) { stage = 1; bestDist = 1e9; }
    } else if (stage === 1) {
      const d = Math.hypot(x - (-190), z - (-138));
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
      const d = Math.hypot(x - (-96), z - (-20));
      if (d < bestDist) bestDist = d;
      if (z >= -20 && x > -106 && x < -86 && y >= 9) {
        lipF = f + 1;
        lipV = s.speedKmh;
        lipX = x;
        lipVx = (x - prevX) * 1000; // m/s lateral velocity
        break;
      }
    }
    prevX = x;
  }

  let fitness;
  if (lipF > 0 && minY >= 0.22) {
    // Effective Jump-2 launch score (lower is better!):
    // 1 ms earlier at lip = -1.0; +1 km/h faster at lip = -7.0; penalize off-center X and lateral vx
    const centerPen = Math.abs(lipX - (-96.2)) * 18.0 + Math.abs(lipVx) * 6.0;
    fitness = lipF - (lipV - 265.0) * 7.0 + centerPen;
  } else {
    // Smooth monotonic progress penalty toward Jump-2 lip
    fitness = 40000 - stage * 5000 + Math.min(bestDist, 500) * 10.0;
  }
  return { fitness, lipF, lipV, lipX, lipVx, cp1F, cp2F, cp2V, minZ, minY, stage };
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
        res: evalS3(sim, carId, baseSnap, START_FRAME, item.x),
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
  const donorT = ReplayRecorder.deserialize(fs.readFileSync(DONOR_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim0.snapshot();

  // Extract smooth 500Hz seed from donor's U-turn+S3 (aligned at 8850)
  const donorStart = OPENER_PATH === DONOR_PATH ? START_FRAME : 8850;
  const mean = extractMeanFromDonor(donorT, donorStart);
  const baseRes = evalS3(sim0, car0, baseSnap, START_FRAME, mean);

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

  console.log(`=== Parallel S3 Smooth 500Hz CMA-ES (${N_PROCS} procs) | N=${N} (S=${K_STEER}, T=${K_THROT}) | lambda=${lambda} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | f=${START_FRAME} | Baseline: stage=${baseRes.stage} lipF=${baseRes.lipF} cp2F=${baseRes.cp2F} leftZ=${baseRes.minZ.toFixed(1)}`);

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

  function saveBestS3(xVec, res) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalS3(sim0, car0, baseSnap, START_FRAME, xVec, rec);
    if (v.lipF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `s3_cp2_${(v.cp2F/1000).toFixed(3)}s_lip_${(v.lipF/1000).toFixed(3)}s.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_s3.replay"), str);
    }
  }

  let bestFit = baseRes.fitness;
  let bestLip = baseRes.lipF > 0 ? baseRes.lipF : 99999;
  let bestCp2 = baseRes.cp2F > 0 ? baseRes.cp2F : 99999;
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

    let lips = 0;
    for (const o of order) if (o.r.lipF > 0) lips++;

    const top = order[0];
    if (top.r.fitness < bestFit) {
      bestFit = top.r.fitness;
      if (top.r.lipF > 0) {
        bestLip = Math.min(bestLip, top.r.lipF);
        if (top.r.cp2F > 0) bestCp2 = Math.min(bestCp2, top.r.cp2F);
        console.log(`🚀 [gen ${gen}] NEW S3 LAUNCH: CP2=${(top.r.cp2F/1000).toFixed(3)}s @ ${top.r.cp2V.toFixed(1)} | Lip=${(top.r.lipF/1000).toFixed(3)}s @ ${top.r.lipV.toFixed(1)} (x=${top.r.lipX.toFixed(1)}, vx=${top.r.lipVx.toFixed(1)}) | leftZ=${top.r.minZ.toFixed(1)} | fit=${bestFit.toFixed(1)}`);
        saveBestS3(pop[top.i], top.r);
      }
    }

    const kMu = lips >= 4 ? Math.min(mu, lips) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0);
    const zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1, Math.min(1, mean[i] + sigma * yMean[i]));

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

    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.004, Math.min(0.30, sigma));

    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 20 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] lips=${lips}/${lambda} | bestCP2=${bestCp2<99999?(bestCp2/1000).toFixed(3)+"s":"--"} | bestLip=${bestLip<99999?(bestLip/1000).toFixed(3)+"s":"--"} | fit=${bestFit.toFixed(1)} | sigma=${sigma.toFixed(3)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  const dt = (Date.now() - t0) / 1000;
  console.log(`S3 CMA-ES DONE in ${dt.toFixed(1)}s | bestCP2=${(bestCp2/1000).toFixed(3)}s | bestLip=${(bestLip/1000).toFixed(3)}s`);
  process.exit(0);
}

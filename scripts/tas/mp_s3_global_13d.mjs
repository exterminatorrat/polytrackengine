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

// CLI: node scripts/tas/mp_s3_global_13d.mjs <openerReplay> <nProcs> <sprayEvals> <cmaGens> [outTag]
// TRUE GLOBAL SECTOR 3 DISCOVERY (zero legacy local-minimum seeding!):
// 13-parameter smooth 1000Hz Sigma-Delta PWM trajectory from f=8600 -> CP1 -> Banked U-Turn -> Left Wall -> Right Apex -> CP2 -> Jump-2 Lip:
//   p[0]: entry brake start frame (8700..9650)
//   p[1]: entry brake duration ms (0..450) — ONLY ONE entry brake, ZERO mid-turn f=12401 brake!
//   p[2..12]: 11 smooth steering duty knots u(t) in [-0.5, 1.0] spaced from f=8600..15550 (every ~630ms)
// Phase 1: Global random spray (sprayEvals) to discover ALL valid basins (including wide z=-144.8 high-speed lines!).
// Phase 2: Full-covariance 13-D CMA-ES from the best global basin to crush predFin below 21.824s!
const OPENER_PATH = process.argv[2] || path.join(REPO, "runs/mp_s1_opening/cp1_9.436s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const SPRAY_EVALS = Number(process.argv[4] || 8000);
const CMA_GENS = Number(process.argv[5] || 250);
const OUT_TAG = process.argv[6] || "global_13d";
const OUT_DIR = path.join(REPO, "runs/s3_global_13d", OUT_TAG);

const START_F = 8600;
const END_SPAN = 15550 - START_F; // 6950ms
const MAX_F = 16000;
const N_KNOTS = 11;
const N_DIM = 2 + N_KNOTS; // 13D

// Parameter bounds: p in [0, 1]^13 mapped to physical units
function decodeParams(p) {
  const bStart = 8700 + p[0] * 950;   // 8700..9650
  const bDur = p[1] * 480;            // 0..480 ms
  const u = new Array(N_KNOTS);
  for (let i = 0; i < N_KNOTS; i++) u[i] = -0.35 + p[2 + i] * 1.35; // [-0.35, +1.00]
  return { bStart, bEnd: bStart + bDur, bDur, u };
}

function evalGlobal13D(sim, carId, baseSnap, startPos, p, recordRec = null) {
  sim.restore(baseSnap);
  const { bStart, bEnd, bDur, u } = decodeParams(p);
  let px = startPos.x, py = startPos.y, pz = startPos.z;
  let err = 0;
  let cp1F = -1, cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999, maxZAfterCP2 = -999, maxUturnProg = 0, passedApex = false, lastX = px;

  for (let f = START_F; f < MAX_F; f++) {
    const dt = f - START_F;
    const pos = Math.min(N_KNOTS - 1, Math.max(0, (dt / END_SPAN) * (N_KNOTS - 1)));
    const i0 = Math.floor(pos), i1 = Math.min(N_KNOTS - 1, i0 + 1), fr = pos - i0;
    const val = Math.max(-1, Math.min(1, u[i0] * (1 - fr) + u[i1] * fr));
    err += val;
    let dir = 0;
    if (err >= 0.5) { dir = 1; err -= 1.0; }
    else if (err <= -0.5) { dir = -1; err += 1.0; }

    const inBrake = bDur > 1 && f >= bStart && f < bEnd;
    const c = { up: !inBrake, down: inBrake, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, MAX_F);
    if (recordRec) recordRec.recordFrame(c);

    const { x, y, z } = s.position;
    const vx = (x - px) * 1000;
    px = x; py = y; pz = z;
    lastX = x;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp1F > 0) {
      if (z < -115 && x < -180) passedApex = true;
      // Monotonic U-turn progress: first go -z down to -135 (0..135), then once around apex go toward CP2 (-100,-82) (135..300)
      let prog = passedApex ? (140 + Math.max(0, 140 - Math.hypot(x - (-100.4), z - (-82.3)))) : Math.min(135, -z);
      if (prog > maxUturnProg) maxUturnProg = prog;
      if (x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
    }
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
    if (cp2F > 0) {
      if (z > maxZAfterCP2) maxZAfterCP2 = z;
      if (z >= -25.0) {
        if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
          launchF = f + 1;
          launchV = s.speedKmh;
          launchX = x;
          launchVx = vx;
        }
        break;
      }
    }
  }

  const projX = launchX + 3.5 * launchVx;
  const aimPen = (Math.max(-155.5, projX) - (-150.0)) * 4.0;
  const valid = launchF > 0 && launchV >= 245.0 && minY >= 0.22;
  const predFin = valid
    ? cp2F + 7184.0 - (cp2V - 248.0) * 6.0 - (launchV - 267.0) * 3.5 + aimPen
    : 99999;

  let fitness;
  if (valid) fitness = predFin;
  else if (launchF > 0 && minY >= 0.22) fitness = 22500 + (245.0 - launchV) * 20.0;
  else if (cp2F > 0) fitness = 23500 - Math.max(-120, maxZAfterCP2) * 15.0 + Math.abs(lastX - (-95.5)) * 8.0;
  else if (cp1F > 0) fitness = 29000 - maxUturnProg * 15.0;
  else fitness = 35000;

  return { fitness, predFin, valid, cp1F, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY, bDur };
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

if (process.env.G13_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalGlobal13D(sim, carId, baseSnap, startPos, item.p),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, G13_WORKER: "1" } });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  async function evalBatch(items) {
    const perW = Math.ceil(items.length / N_PROCS);
    const out = new Array(items.length);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      const slice = items.slice(wi * perW, (wi + 1) * perW);
      if (!slice.length) return resolve();
      const onMsg = (m) => {
        if (m.type === "res") {
          w.off("message", onMsg);
          for (const r of m.results) out[r.idx] = r.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: slice });
    })));
    return out;
  }

  function saveReplay(p, fname) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_F; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(openerT, f));
    const vr = evalGlobal13D(sim, carId, baseSnap, startPos, p, rec);
    fs.writeFileSync(path.join(OUT_DIR, fname), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_latest.replay"), rec.serialize());
    return vr;
  }

  console.log(`=== Global 13-D Smooth Zero-Mid-Brake S3 Discovery (${N_PROCS} procs) | Opener=${path.basename(OPENER_PATH)} | Spray=${SPRAY_EVALS} + CMA=${CMA_GENS}g ===`);
  const t0 = Date.now();
  let bestFit = 99999, bestPred = 99999, bestP = new Array(N_DIM).fill(0.5);
  let validCount = 0;

  // Phase 1: Global random spray biased toward right-turn U-turn (u > 0)
  const chunk = N_PROCS * 20;
  for (let done = 0; done < SPRAY_EVALS; done += chunk) {
    const n = Math.min(chunk, SPRAY_EVALS - done);
    const batch = [];
    for (let k = 0; k < n; k++) {
      const p = new Array(N_DIM);
      p[0] = Math.random();                // bStart
      p[1] = Math.random() * 0.85;         // bDur (0..410ms)
      for (let i = 0; i < N_KNOTS; i++) {
        // U-turn (i=1..7) tends to turn right (p in [0.35..1.0]), entry & exit wider
        p[2 + i] = (i >= 1 && i <= 7) ? (0.35 + Math.random() * 0.65) : Math.random();
      }
      batch.push({ idx: k, p });
    }
    const res = await evalBatch(batch);
    for (let k = 0; k < n; k++) {
      const r = res[k];
      if (r.valid) validCount++;
      if (r.fitness < bestFit) {
        bestFit = r.fitness;
        bestP = batch[k].p.slice();
        if (r.valid && r.predFin < bestPred) {
          bestPred = r.predFin;
          const vr = saveReplay(bestP, `g13_pred_${Math.round(bestPred)}.replay`);
          console.log(`🌟 [spray ${done + k}] GLOBAL HIT predFin=${vr.predFin.toFixed(1)}ms | CP1=${(vr.cp1F/1000).toFixed(3)}s CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} | leftZ=${vr.minZLeft.toFixed(1)} | bDur=${vr.bDur.toFixed(0)}ms`);
        }
      }
    }
    if ((done + n) % 2000 === 0 || done + n >= SPRAY_EVALS) {
      const el = (Date.now() - t0) / 1000;
      console.log(`[spray ${done + n}/${SPRAY_EVALS} | ${el.toFixed(1)}s | ${((done + n) / el).toFixed(0)}/s] valids=${validCount} | bestFit=${bestFit.toFixed(1)} | bestPred=${bestPred.toFixed(1)}ms`);
    }
  }

  // Phase 2: 13-D Full-Covariance CMA-ES from bestP
  const N = N_DIM;
  const lambda = Math.max(40, N_PROCS * 4);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const mueff = 1 / weights.reduce((a, w) => a + w * w, 0);
  const cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N);
  const cs = (mueff + 2) / (N + mueff + 5);
  const c1 = 2 / ((N + 1.3) ** 2 + mueff);
  const cmu = Math.min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((mueff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  let mean = bestP.slice();
  let sigma = bestPred < 22500 ? 0.08 : 0.15;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  for (let gen = 1; gen <= CMA_GENS; gen++) {
    const pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let sum = 0;
        for (let j = 0; j < N; j++) sum += B[i][j] * D[j] * z[j];
        y[i] = sum;
      }
      const p = new Array(N);
      for (let i = 0; i < N; i++) p[i] = Math.max(0, Math.min(1, mean[i] + sigma * y[i]));
      pop.push({ idx: k, p, y });
    }
    const evalRes = await evalBatch(pop.map(x => ({ idx: x.idx, p: x.p })));
    const ranked = pop.map((x, i) => ({ ...x, res: evalRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let valids = 0;
    for (const r of ranked) if (r.res.valid) valids++;

    const top = ranked[0];
    if (top.res.valid && top.res.predFin < bestPred - 0.1) {
      bestPred = top.res.predFin;
      bestFit = top.res.fitness;
      bestP = top.p.slice();
      const vr = saveReplay(bestP, `g13_pred_${Math.round(bestPred)}.replay`);
      console.log(`🔥🏆 [cma ${gen}] NEW GLOBAL-13D predFin=${vr.predFin.toFixed(1)}ms | CP1=${(vr.cp1F/1000).toFixed(3)}s CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} | leftZ=${vr.minZLeft.toFixed(1)} | bDur=${vr.bDur.toFixed(0)}ms | sig=${sigma.toFixed(4)}`);
    }

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < mu; k++) sum += weights[k] * ranked[k].p[i];
      mean[i] = Math.max(0, Math.min(1, sum));
      yMean[i] = (mean[i] - oldMean[i]) / sigma;
    }
    const invCy = new Array(N).fill(0);
    for (let j = 0; j < N; j++) {
      let bt = 0;
      for (let i = 0; i < N; i++) bt += B[i][j] * yMean[i];
      const scaled = bt / D[j];
      for (let i = 0; i < N; i++) invCy[i] += B[i][j] * scaled;
    }
    const c1s = Math.sqrt(cs * (2 - cs) * mueff);
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) { ps[i] = (1 - cs) * ps[i] + c1s * invCy[i]; psNorm2 += ps[i] * ps[i]; }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = (psNorm / Math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN) < (1.4 + 2 / (N + 1)) ? 1 : 0;
    const c1c = Math.sqrt(cc * (2 - cc) * mueff);
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * c1c * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = 0; j <= i; j++) {
        let rankMu = 0;
        for (let k = 0; k < mu; k++) rankMu += weights[k] * ((ranked[k].p[i] - oldMean[i]) / sigma) * ((ranked[k].p[j] - oldMean[j]) / sigma);
        C[i][j] = C[j][i] = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
      }
    }
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    if (bestPred < 22500 && valids < lambda * 0.25) sigma *= 0.88;
    sigma = Math.max(0.002, Math.min(0.35, sigma));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0 || gen === CMA_GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[cma ${gen}/${CMA_GENS} | ${el.toFixed(1)}s] valid=${valids}/${lambda} | bestPred=${bestPred.toFixed(1)}ms | genTop=${b.valid ? b.predFin.toFixed(1) : "DNF(" + b.fitness.toFixed(0) + ")"} CP2=${(b.cp2F/1000).toFixed(3)}s@${b.cp2V.toFixed(1)} leftZ=${b.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`GLOBAL-13D DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestPred=${bestPred.toFixed(1)}ms -> ${path.join(OUT_DIR, "best_latest.replay")}`);
}

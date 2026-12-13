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

// CLI: node scripts/tas/mp_cmaes_s3_exit.mjs <seedReplay> <startF> <nProcs> <gens> <knots> <sigma0> <outTag>
// Dedicated 1000Hz Sigma-Delta PWM Full-Covariance CMA-ES for Sector 3 Exit (f=11800 -> leftZ=-144.8 -> right apex -> CP2 -> Jump-2 lip).
// ZERO braking (up=true, down=false) — eliminates the f=12401 SD brake + 2.4s full-lock WD scrub, enabling smooth 1.1-2.1 deg TAS micro-steering!
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/mp_s3_effcp2/mini_9436_wall_aim/best_effcp2.replay");
const START_FRAME = Number(process.argv[3] || 11800);
const N_PROCS = Number(process.argv[4] || 10);
const GENS = Number(process.argv[5] || 400);
const KNOTS = Number(process.argv[6] || 28);
const SIGMA0 = Number(process.argv[7] || 0.14);
const OUT_TAG = process.argv[8] || "s3_exit";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3_exit", OUT_TAG);
const MAX_LAUNCH_F = 16000;
const WALL_HUG = process.env.WALL_HUG === "1";

function extractSteerKnots(toggles, aF, bF, nKnots) {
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

function evalS3Exit(sim, carId, baseSnap, startPos, startF, endSpan, u, recordRec = null) {
  sim.restore(baseSnap);
  let px = startPos.x, py = startPos.y, pz = startPos.z;
  let err = 0;
  let cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999, maxZAfterCP2 = -999, minDistCP2 = 999, lastX = px;
  const n = u.length;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const dt = f - startF;
    const pos = Math.min(n - 1, Math.max(0, (dt / endSpan) * (n - 1)));
    const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), fr = pos - i0;
    const val = Math.max(-1, Math.min(1, u[i0] * (1 - fr) + u[i1] * fr));
    err += val;
    let dir = 0;
    if (err >= 0.5) { dir = 1; err -= 1.0; }
    else if (err <= -0.5) { dir = -1; err += 1.0; }

    const c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, MAX_LAUNCH_F);
    if (recordRec) recordRec.recordFrame(c);

    const { x, y, z } = s.position;
    const vx = (x - px) * 1000;
    px = x; py = y; pz = z;
    lastX = x;
    const dCP2 = Math.hypot(x - (-100.4), z - (-82.3));
    if (dCP2 < minDistCP2) minDistCP2 = dCP2;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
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
  const aimPen = (Math.max(-155.5, projX) - (-150.0)) * 5.0;
  const wallPen = WALL_HUG ? Math.max(0, minZLeft - (-144.4)) * 5.0 : 0;
  const valid = launchF > 0 && launchV >= 250.0 && minY >= 0.22;
  const predFin = valid
    ? cp2F + 7184.0 - (cp2V - 248.0) * 6.0 - (launchV - 267.0) * 3.5 + aimPen
    : 99999;

  let fitness;
  if (valid) {
    fitness = predFin + wallPen;
  } else if (launchF > 0 && minY >= 0.22) {
    fitness = 22400 + (250.0 - launchV) * 20.0;
  } else if (cp2F > 0) {
    fitness = 23500 - Math.max(-120, maxZAfterCP2) * 15.0 + Math.abs(lastX - (-95.5)) * 8.0;
  } else {
    fitness = 25000 + minDistCP2 * 25.0;
  }

  return { fitness, predFin, valid, cp2F, cp2V, launchF, launchV, launchX, launchVx, projX, minZLeft, minY };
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

if (process.env.S3E_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_FRAME; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };
  const endSpan = 15600 - START_FRAME;

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalS3Exit(sim, carId, baseSnap, startPos, START_FRAME, endSpan, item.u),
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
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_FRAME; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };
  const endSpan = 15600 - START_FRAME;

  const initScale = Number(process.env.INIT_SCALE || 1.0);
  const x0 = extractSteerKnots(seedT, START_FRAME, 15600, KNOTS).map(v => v * initScale);
  const baseRes = evalS3Exit(sim, carId, baseSnap, startPos, START_FRAME, endSpan, x0);

  const N = KNOTS;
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

  let mean = x0.slice();
  let sigma = SIGMA0;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => {
    const r = new Array(N).fill(0); r[i] = 1; return r;
  });
  let { B, D } = jacobiEigen(C);

  console.log(`=== S3 Exit 1000Hz Sigma-Delta PWM CMA-ES (NO BRAKE!) (${N_PROCS} procs) | f=${START_FRAME} | N=${N} | lambda=${lambda} | WALL_HUG=${WALL_HUG ? 1 : 0} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base(no-brake): valid=${baseRes.valid} predFin=${baseRes.predFin.toFixed(1)} CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} Lip=${baseRes.launchV.toFixed(1)} projX=${baseRes.projX.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)}`);

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), {
        env: { ...process.env, S3E_WORKER: "1" },
      });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  let bestPred = baseRes.valid ? baseRes.predFin : 99999;
  let bestU = x0.slice();
  const t0 = Date.now();
  let totalEvals = 0;

  function saveReplay(u, tagName) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedT, f));
    const vr = evalS3Exit(sim, carId, baseSnap, startPos, START_FRAME, endSpan, u, rec);
    fs.writeFileSync(path.join(OUT_DIR, tagName), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_latest.replay"), rec.serialize());
    return vr;
  }

  if (baseRes.valid) saveReplay(x0, `s3e_pred_${Math.round(baseRes.predFin)}.replay`);

  for (let gen = 1; gen <= GENS; gen++) {
    const pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let sum = 0;
        for (let j = 0; j < N; j++) sum += B[i][j] * D[j] * z[j];
        y[i] = sum;
      }
      const u = new Array(N);
      for (let i = 0; i < N; i++) u[i] = Math.max(-1, Math.min(1, mean[i] + sigma * y[i]));
      pop.push({ idx: k, u, y });
    }

    const perW = Math.ceil(lambda / N_PROCS);
    const evalRes = new Array(lambda);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      const slice = pop.slice(wi * perW, (wi + 1) * perW);
      if (!slice.length) return resolve();
      const onMsg = (m) => {
        if (m.type === "res") {
          w.off("message", onMsg);
          for (const r of m.results) evalRes[r.idx] = r.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: slice.map(p => ({ idx: p.idx, u: p.u })) });
    })));
    totalEvals += lambda;

    const ranked = pop.map((p, i) => ({ ...p, res: evalRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let valids = 0;
    for (const r of ranked) if (r.res.valid) valids++;

    const top = ranked[0];
    if (top.res.valid && top.res.predFin < bestPred - 0.1) {
      bestPred = top.res.predFin;
      bestU = top.u.slice();
      const vr = saveReplay(bestU, `s3e_pred_${Math.round(bestPred)}.replay`);
      console.log(`🔥🔥 [gen ${gen}] NEW S3-EXIT predFin=${vr.predFin.toFixed(1)}ms | CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${(vr.launchF/1000).toFixed(3)}s@${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} | leftZ=${vr.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < mu; k++) sum += weights[k] * ranked[k].u[i];
      mean[i] = Math.max(-1, Math.min(1, sum));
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
    for (let i = 0; i < N; i++) {
      ps[i] = (1 - cs) * ps[i] + c1s * invCy[i];
      psNorm2 += ps[i] * ps[i];
    }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = (psNorm / Math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN) < (1.4 + 2 / (N + 1)) ? 1 : 0;
    const c1c = Math.sqrt(cc * (2 - cc) * mueff);
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * c1c * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = 0; j <= i; j++) {
        let rankMu = 0;
        for (let k = 0; k < mu; k++) {
          const yki = (ranked[k].u[i] - oldMean[i]) / sigma;
          const ykj = (ranked[k].u[j] - oldMean[j]) / sigma;
          rankMu += weights[k] * yki * ykj;
        }
        const val = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
        C[i][j] = C[j][i] = val;
      }
    }

    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    if (bestPred < 22200 && valids < lambda * 0.25) sigma *= 0.88;
    sigma = Math.max(0.002, Math.min(0.45, sigma));

    if (gen % 5 === 0) {
      ({ B, D } = jacobiEigen(C));
    }

    if (gen % 25 === 0 || gen === GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals / el).toFixed(0)}/s] valid=${valids}/${lambda} | bestPred=${bestPred.toFixed(1)}ms | genTop=${b.valid ? b.predFin.toFixed(1) : "DNF(" + b.fitness.toFixed(0) + ")"} CP2=${(b.cp2F/1000).toFixed(3)}s@${b.cp2V.toFixed(1)} Lip=${b.launchV.toFixed(1)} leftZ=${b.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`S3-EXIT CMA-ES DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestPred=${bestPred.toFixed(1)}ms -> ${path.join(OUT_DIR, "best_latest.replay")}`);
}

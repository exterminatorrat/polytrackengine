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

// CLI: node scripts/tas/mp_s3_arcpwm_cmaes.mjs <openerReplay> <baseS3Replay> <startF> <nProcs> <gens> <sigma0> <outTag>
// Residual Arc-Length Sigma-Delta PWM Full-Covariance CMA-ES for Sector 3 (f=startF -> CP1 -> U-turn -> CP2 -> Jump-2 lip).
// N = K_STEER (24 smooth arc-length steering residual knots) + 2 brake-segment arc-length shift params (dBrakeStart, dBrakeEnd).
// At vec = 0: 100% exact reproduction of baseS3Replay. Includes elitist DNF guard so mean never drifts off-road!
const OPENER_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const SEED_PATH = process.argv[3] || OPENER_PATH;
const START_FRAME = Number(process.argv[4] || 8500);
const N_PROCS = Number(process.argv[5] || 10);
const GENS = Number(process.argv[6] || 400);
const SIGMA0 = Number(process.argv[7] || 0.015);
const OUT_TAG = process.argv[8] || "s3_arcpwm";
const OUT_DIR = path.join(REPO, "runs/s3_arcpwm", OUT_TAG);

const K_STEER = Number(process.env.K_STEER || 24);
const MAX_LAUNCH_F = 16000;
const WALL_HUG = process.env.WALL_HUG === "1";

function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }

function extractBaseArcSegs(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const segs = [];
  let curMask = -1, arc = 0;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) {
      if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
      curMask = m;
    }
    const s = sim.step(carId, c, 1);
    const { x, y, z } = s.position;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (s.nextCheckpointIndex >= 3 && z >= -25.0) {
      if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
      break;
    }
  }
  const spanArc = Math.max(250, arc * 1.02);
  segs.push({ dEnd: spanArc + 200, mask: 1 });
  const nSegBounds = Math.min(20, Math.max(0, segs.length - 1));
  return { segs, spanArc, nSegBounds };
}

function getOpenerBase(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  return { baseSnap: sim.snapshot(), startPos: { x: px, y: py, z: pz } };
}

function evalResidualArcPWM(sim, carId, baseSnap, startPos, startF, baseInfo, vec, recordRec = null) {
  sim.restore(baseSnap);
  const { segs: rawSegs, spanArc, nSegBounds } = baseInfo;
  // Build smoothly shifted segment boundaries (vec[K_STEER .. K_STEER+nSegBounds-1] * 25m)
  const dEnds = new Array(rawSegs.length);
  let prevD = 0.05;
  for (let i = 0; i < rawSegs.length - 1; i++) {
    const shift = i < nSegBounds ? vec[K_STEER + i] * 25.0 : 0;
    const d = Math.max(prevD, rawSegs[i].dEnd + shift);
    dEnds[i] = d;
    prevD = d;
  }
  dEnds[rawSegs.length - 1] = rawSegs[rawSegs.length - 1].dEnd;

  let px = startPos.x, py = startPos.y, pz = startPos.z;
  let arc = 0, si = 0, errSteer = 0;
  let cp1F = -1, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999, maxZAfterCP2 = -999, lastX = px;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    while (si < rawSegs.length - 1 && arc >= dEnds[si]) si++;
    const m = rawSegs[si].mask;
    const baseSteer = ((m & 2) ? 1 : 0) - ((m & 8) ? 1 : 0);
    const down = !!(m & 4);
    const up = !!(m & 1);

    const ps = Math.min(K_STEER - 1, Math.max(0, (arc / spanArc) * (K_STEER - 1)));
    const i0 = Math.floor(ps), i1 = Math.min(K_STEER - 1, i0 + 1), fr = ps - i0;
    const duSteer = vec[i0] * (1 - fr) + vec[i1] * fr;
    const uSteer = Math.max(-1, Math.min(1, baseSteer + duSteer));

    let dir = 0;
    if (uSteer >= 0.999) { dir = 1; errSteer = 0; }
    else if (uSteer <= -0.999) { dir = -1; errSteer = 0; }
    else if (Math.abs(uSteer) < 1e-6) { dir = 0; errSteer = 0; }
    else {
      errSteer += uSteer;
      if (errSteer >= 0.5) { dir = 1; errSteer -= 1.0; }
      else if (errSteer <= -0.5) { dir = -1; errSteer += 1.0; }
    }

    const c = { up, down, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, MAX_LAUNCH_F);
    if (recordRec) recordRec.recordFrame(c);

    const { x, y, z } = s.position;
    const vx = (x - px) * 1000;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    lastX = x;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp1F > 0 && x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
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
  const wallPen = WALL_HUG ? Math.max(0, minZLeft - (-144.2)) * 8.0 : 0;
  const valid = launchF > 0 && launchV >= 264.0 && minY >= 0.22;
  const predFin = valid
    ? cp2F + 7184.0 - (cp2V - 248.0) * 6.0 - (launchV - 267.0) * 3.5 + aimPen
    : 99999;

  let fitness;
  if (valid) {
    fitness = predFin + wallPen;
  } else if (launchF > 0 && minY >= 0.22) {
    fitness = 22500 + (264.0 - launchV) * 25.0 + (cp2F - 14700) * 0.5;
  } else if (cp2F > 0) {
    fitness = 24000 - Math.max(-120, maxZAfterCP2) * 15.0 + Math.abs(lastX - (-95.5)) * 8.0;
  } else if (cp1F > 0) {
    fitness = 28000 - arc * 10.0;
  } else {
    fitness = 34000 - arc * 10.0;
  }

  return { fitness, predFin, valid, cp1F, cp2F, cp2V, cp2X, launchF, launchV, launchX, launchVx, projX, minZLeft, minY };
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

if (process.env.S3_CMA_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const baseInfo = extractBaseArcSegs(sim, carId, seedT, START_FRAME);
  const { baseSnap, startPos } = getOpenerBase(sim, carId, openerT, START_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalResidualArcPWM(sim, carId, baseSnap, startPos, START_FRAME, baseInfo, item.vec),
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
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const baseInfo = extractBaseArcSegs(sim, carId, seedT, START_FRAME);
  const { baseSnap, startPos } = getOpenerBase(sim, carId, openerT, START_FRAME);
  const N = K_STEER + baseInfo.nSegBounds;
  const x0 = new Array(N).fill(0);
  const baseRes = evalResidualArcPWM(sim, carId, baseSnap, startPos, START_FRAME, baseInfo, x0);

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

  console.log(`=== Residual Arc-Length PWM CMA-ES v3 (${N_PROCS} OS procs) | N=${N} (${K_STEER}s+${baseInfo.nSegBounds}seg) | lambda=${lambda} | spanArc=${baseInfo.spanArc.toFixed(1)}m | WALL_HUG=${WALL_HUG ? 1 : 0} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | BaseS3=${path.basename(SEED_PATH)} (${baseInfo.segs.length} segs) | startF=${START_FRAME}`);
  console.log(`  Baseline: valid=${baseRes.valid} predFin=${baseRes.predFin.toFixed(1)} | CP1=${(baseRes.cp1F / 1000).toFixed(3)}s | CP2=${(baseRes.cp2F / 1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | Lip=${baseRes.launchV.toFixed(1)} projX=${baseRes.projX.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)}`);

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), {
        env: { ...process.env, S3_CMA_WORKER: "1" },
      });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  let bestPred = baseRes.valid ? baseRes.predFin : 99999;
  let bestFit = baseRes.fitness;
  let bestVec = x0.slice();
  const t0 = Date.now();
  let totalEvals = 0;

  function saveReplay(vec, tagName) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(openerT, f));
    const vr = evalResidualArcPWM(sim, carId, baseSnap, startPos, START_FRAME, baseInfo, vec, rec);
    const outPath = path.join(OUT_DIR, tagName);
    fs.writeFileSync(outPath, rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_latest.replay"), rec.serialize());
    return vr;
  }

  if (baseRes.valid) saveReplay(x0, `best_pred_${Math.round(baseRes.predFin)}.replay`);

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
      const vec = new Array(N);
      for (let i = 0; i < K_STEER; i++) vec[i] = Math.max(-1.5, Math.min(1.5, mean[i] + sigma * y[i]));
      for (let i = K_STEER; i < N; i++) vec[i] = Math.max(-0.5, Math.min(0.5, mean[i] + sigma * y[i]));
      pop.push({ idx: k, vec, y });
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
      w.send({ type: "eval", batch: slice.map(p => ({ idx: p.idx, vec: p.vec })) });
    })));
    totalEvals += lambda;

    const ranked = pop.map((p, i) => ({ ...p, res: evalRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let valids = 0;
    for (const r of ranked) if (r.res.valid) valids++;

    const top = ranked[0];
    if (top.res.valid && top.res.predFin < bestPred - 0.1) {
      bestPred = top.res.predFin;
      bestFit = top.res.fitness;
      bestVec = top.vec.slice();
      const vr = saveReplay(bestVec, `best_pred_${Math.round(bestPred)}.replay`);
      console.log(`🔥 [gen ${gen}] NEW S3 ARCPWM predFin=${vr.predFin.toFixed(1)}ms | CP1=${(vr.cp1F / 1000).toFixed(3)}s | CP2=${(vr.cp2F / 1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} leftZ=${vr.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    } else if (!top.res.valid && top.res.fitness < bestFit) {
      bestFit = top.res.fitness;
    }

    // ELITIST DNF GUARD: if we already have a valid solution and this gen had 0 valids,
    // snap mean back to bestVec and shrink sigma instead of jumping into a DNF basin!
    if (bestPred < 22500 && valids === 0) {
      mean = bestVec.slice();
      sigma = Math.max(0.002, sigma * 0.72);
      if (gen % 25 === 0 || gen === GENS) {
        const el = (Date.now() - t0) / 1000;
        console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals / el).toFixed(0)}/s] valid=0/${lambda} (guarded->bestVec) | bestPred=${bestPred.toFixed(1)}ms | sig=${sigma.toFixed(4)}`);
      }
      continue;
    }

    const useMu = (bestPred < 22500 && valids > 0 && valids < mu) ? valids : mu;
    const wLoc = Array.from({ length: useMu }, (_, i) => Math.log(useMu + 0.5) - Math.log(i + 1));
    const wLocSum = wLoc.reduce((a, b) => a + b, 0);
    for (let i = 0; i < useMu; i++) wLoc[i] /= wLocSum;

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < useMu; k++) sum += wLoc[k] * ranked[k].vec[i];
      mean[i] = i < K_STEER ? Math.max(-1.5, Math.min(1.5, sum)) : Math.max(-0.5, Math.min(0.5, sum));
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
        for (let k = 0; k < useMu; k++) {
          const yki = (ranked[k].vec[i] - oldMean[i]) / sigma;
          const ykj = (ranked[k].vec[j] - oldMean[j]) / sigma;
          rankMu += wLoc[k] * yki * ykj;
        }
        const val = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
        C[i][j] = C[j][i] = val;
      }
    }

    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    if (bestPred < 22500 && valids < lambda * 0.25) sigma *= 0.90;
    sigma = Math.max(0.002, Math.min(0.35, sigma));

    if (gen % 5 === 0) {
      ({ B, D } = jacobiEigen(C));
    }

    if (gen % 25 === 0 || gen === GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals / el).toFixed(0)}/s] valid=${valids}/${lambda} | bestPred=${bestPred.toFixed(1)}ms | genTop=${b.valid ? b.predFin.toFixed(1) : "DNF(" + b.fitness.toFixed(0) + ")"} CP2=${(b.cp2F / 1000).toFixed(3)}s@${b.cp2V.toFixed(1)} leftZ=${b.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`S3 ARCPWM CMA-ES DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestPred=${bestPred.toFixed(1)}ms -> ${path.join(OUT_DIR, "best_latest.replay")}`);
}

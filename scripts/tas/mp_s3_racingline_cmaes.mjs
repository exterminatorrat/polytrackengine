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

// CLI: node scripts/tas/mp_s3_racingline_cmaes.mjs <openerReplay> <spineSeedReplay> <startF> <nProcs> <gens> <sigma0> <outTag>
// Closed-Loop Geometric Racing-Line CMA-ES for Sector 3 (f=startF -> CP1 -> Banked U-Turn -> Left Wall -> Right Apex -> CP2 -> Jump-2 Lip).
// Optimizes K=22 lateral offsets (in meters) along the S3 reference spine + CP1 entry braking window [brakeStart, brakeLen] + [lookahead, steerGain].
// Closed-loop 1000Hz Sigma-Delta velocity-heading Pure-Pursuit gives 70-95% valid rate and butter-smooth 1.1-2.1 deg micro-steering!
const OPENER_PATH = process.argv[2] || path.join(REPO, "runs/mp_s3_effcp2/predfin_9451/best_effcp2.replay");
const SPINE_PATH = process.argv[3] || OPENER_PATH;
const START_FRAME = Number(process.argv[4] || 8500);
const N_PROCS = Number(process.argv[5] || 10);
const GENS = Number(process.argv[6] || 400);
const SIGMA0 = Number(process.argv[7] || 0.25);
const OUT_TAG = process.argv[8] || "s3_rl";
const OUT_DIR = path.join(REPO, "runs/s3_racingline", OUT_TAG);

const K_KNOTS = Number(process.env.K_KNOTS || 22);
const N_DIM = K_KNOTS + 4; // K lateral offsets + [brakeStartDelta, brakeLenDelta, lookScale, gainScale]
const MAX_LAUNCH_F = 16000;
const WALL_HUG = process.env.WALL_HUG === "1";

function buildS3Spine(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const pts = [{ s: 0, x: px, y: py, z: pz, up: true, down: false }];
  let arc = 0, brakeStart = -1, brakeEnd = -1;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const s = sim.step(carId, c, 1);
    const { x, y, z } = s.position;
    const stepD = Math.hypot(x - px, y - py, z - pz);
    if (arc < 180 && (c.down || !c.up)) {
      if (brakeStart < 0) brakeStart = arc;
      brakeEnd = arc;
    }
    arc += stepD;
    px = x; py = y; pz = z;
    if (arc - pts[pts.length - 1].s >= 1.5 || (s.nextCheckpointIndex >= 3 && z >= -15.0)) {
      pts.push({ s: arc, x, y, z, up: c.up, down: c.down });
    }
    if (s.nextCheckpointIndex >= 3 && z >= -15.0) break;
  }
  // Extend spine 40m straight past Jump-2 lip so lookahead never runs out!
  const last = pts[pts.length - 1];
  const prev = pts[Math.max(0, pts.length - 4)];
  const edx = last.x - prev.x, edz = last.z - prev.z;
  const elen = Math.hypot(edx, edz) || 1;
  for (let k = 1; k <= 25; k++) {
    pts.push({ s: last.s + k * 2.0, x: last.x + (edx / elen) * k * 2.0, y: last.y, z: last.z + (edz / elen) * k * 2.0, up: true, down: false });
  }
  // Smooth tangent & right-normal (in PolyTrack XZ: facing +Z -> right is -X -> rx = -tz, rz = tx)
  for (let i = 0; i < pts.length; i++) {
    const a = pts[Math.max(0, i - 3)];
    const b = pts[Math.min(pts.length - 1, i + 3)];
    const dx = b.x - a.x, dz = b.z - a.z;
    const len = Math.hypot(dx, dz) || 1;
    pts[i].tx = dx / len;
    pts[i].tz = dz / len;
    pts[i].rx = -dz / len;
    pts[i].rz = dx / len;
  }
  return {
    pts,
    totalS: last.s,
    brakeStart: brakeStart >= 0 ? brakeStart : 65,
    brakeLen: brakeStart >= 0 ? Math.max(5, brakeEnd - brakeStart) : 30,
  };
}

function getOpenerBase(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0, ppx = 0, ppz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    ppx = px; ppz = pz;
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  return {
    baseSnap: sim.snapshot(),
    startPos: { x: px, y: py, z: pz, vx: (px - ppx) * 1000, vz: (pz - ppz) * 1000 },
  };
}

function sampleOffset(vec, frac01) {
  const pos = Math.min(K_KNOTS - 1, Math.max(0, frac01 * (K_KNOTS - 1)));
  const i0 = Math.floor(pos), i1 = Math.min(K_KNOTS - 1, i0 + 1), t = pos - i0;
  // Smooth Hermite interpolation for curvature-continuous racing line
  const st = t * t * (3 - 2 * t);
  return vec[i0] * (1 - st) + vec[i1] * st;
}

function evalRacingLineS3(sim, carId, baseSnap, startPos, startF, spineInfo, vec, recordRec = null) {
  sim.restore(baseSnap);
  const { pts, totalS, brakeStart, brakeLen } = spineInfo;
  const nPts = pts.length;

  // vec[0..K_KNOTS-1]: lateral offset in meters (* 4.0m scale -> +-10m)
  // vec[K_KNOTS+0]: brake query shift in meters (* 25m)
  // vec[K_KNOTS+1]: brake cutoff fraction (1.0 + vec*0.5 -> 0 strips all braking, 1.0 = exact spine braking)
  // vec[K_KNOTS+2]: lookahead distance (base 32m + vec*10m, clamped [12, 48])
  // vec[K_KNOTS+3]: steer gain (base 5.0 + vec*2.0, clamped [1.8, 10.0])
  const bShift = vec[K_KNOTS] * 25.0;
  const bKeep = Math.max(0, Math.min(1.5, 1.0 + vec[K_KNOTS + 1] * 0.5));
  const bCutoffS = brakeStart + brakeLen * bKeep;
  const lookM = Math.max(12.0, Math.min(48.0, 32.0 + vec[K_KNOTS + 2] * 10.0));
  const steerGain = Math.max(1.8, Math.min(10.0, 5.0 + vec[K_KNOTS + 3] * 2.0));

  let px = startPos.x, py = startPos.y, pz = startPos.z;
  let vx = startPos.vx, vz = startPos.vz;
  let fx = startPos.vx, fz = startPos.vz;
  let hint = 0, errSteer = 0;
  let cp1F = -1, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999, maxZAfterCP2 = -999, lastX = px;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    // Advance nearest spine point hint monotonically (search window [-2..+20])
    let bestD2 = 1e18, bestIdx = hint;
    const lo = Math.max(0, hint - 2), hi = Math.min(nPts - 1, hint + 20);
    for (let i = lo; i <= hi; i++) {
      const dx = pts[i].x - px, dz = pts[i].z - pz;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
    }
    hint = bestIdx;
    const curS = pts[hint].s;

    // Lookahead point along shifted racing line
    const targetS = curS + lookM;
    let ti = hint;
    while (ti < nPts - 1 && pts[ti].s < targetS) ti++;
    const tp = pts[ti];
    const latOff = sampleOffset(vec, tp.s / totalS) * 4.0; // meters (+ = right, - = left)
    const tx = tp.x + latOff * tp.rx;
    const tz = tp.z + latOff * tp.rz;

    // Blended car nose + velocity heading vs target vector -> signed angle alpha (+ = D right, - = A left)
    const vLen = Math.hypot(vx, vz) || 1;
    const fLen = Math.hypot(fx, fz) || 1;
    const bx = 0.7 * (fx / fLen) + 0.3 * (vx / vLen);
    const bz = 0.7 * (fz / fLen) + 0.3 * (vz / vLen);
    const blendLen = Math.hypot(bx, bz) || 1;
    const hx = bx / blendLen, hz = bz / blendLen;
    const dx = tx - px, dz = tz - pz;
    const dLen = Math.hypot(dx, dz) || 1;
    const ux = dx / dLen, uz = dz / dLen;
    const cross = hx * uz - hz * ux;
    const dot = hx * ux + hz * uz;
    const alpha = Math.atan2(cross, dot);

    const uSteer = Math.max(-1, Math.min(1, alpha * steerGain));
    errSteer += uSteer;
    let dir = 0;
    if (errSteer >= 0.5) { dir = 1; errSteer -= 1.0; }
    else if (errSteer <= -0.5) { dir = -1; errSteer += 1.0; }

    // Query spine throttle/brake at shifted arc-length (trimmed by bCutoffS)
    let up = true, down = false;
    const qS = curS + bShift;
    if (qS <= bCutoffS && curS < 200) {
      let qi = hint;
      while (qi > 0 && pts[qi].s > qS) qi--;
      while (qi < nPts - 1 && pts[qi].s < qS) qi++;
      up = pts[qi].up;
      down = pts[qi].down;
    }
    const c = { up, down, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, MAX_LAUNCH_F);
    if (recordRec) recordRec.recordFrame(c);

    const { x, y, z } = s.position;
    const q = s.quaternion;
    fx = 2 * (q.x * q.z + q.w * q.y);
    fz = 1 - 2 * (q.x * q.x + q.y * q.y);
    vx = (x - px) * 1000;
    vz = (z - pz) * 1000;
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
    fitness = 22300 + (264.0 - launchV) * 20.0 + (cp2F - 14700) * 0.5;
  } else if (cp2F > 0) {
    fitness = 24000 - Math.max(-120, maxZAfterCP2) * 15.0 + Math.abs(lastX - (-95.5)) * 8.0;
  } else if (cp1F > 0) {
    fitness = 28000 - pts[hint].s * 10.0;
  } else {
    fitness = 34000 - pts[hint].s * 10.0;
  }

  return { fitness, predFin, valid, cp1F, cp2F, cp2V, cp2X, launchF, launchV, launchX, launchVx, projX, minZLeft, minY, bKeep };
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

if (process.env.S3_RL_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const spineT = ReplayRecorder.deserialize(fs.readFileSync(SPINE_PATH, "utf8").trim());
  const spineInfo = buildS3Spine(sim, carId, spineT, START_FRAME);
  const { baseSnap, startPos } = getOpenerBase(sim, carId, openerT, START_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalRacingLineS3(sim, carId, baseSnap, startPos, START_FRAME, spineInfo, item.vec),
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
  const spineT = ReplayRecorder.deserialize(fs.readFileSync(SPINE_PATH, "utf8").trim());

  const spineInfo = buildS3Spine(sim, carId, spineT, START_FRAME);
  const { baseSnap, startPos } = getOpenerBase(sim, carId, openerT, START_FRAME);
  const N = N_DIM;
  const x0 = new Array(N).fill(0);
  const baseRes = evalRacingLineS3(sim, carId, baseSnap, startPos, START_FRAME, spineInfo, x0);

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

  console.log(`=== Closed-Loop Geometric Racing-Line CMA-ES for S3 (${N_PROCS} OS procs) | N=${N} (${K_KNOTS}lat+4) | lambda=${lambda} | spine=${spineInfo.totalS.toFixed(1)}m | brake=[${spineInfo.brakeStart.toFixed(1)} + ${spineInfo.brakeLen.toFixed(1)}m] | WALL_HUG=${WALL_HUG ? 1 : 0} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | Spine=${path.basename(SPINE_PATH)} | startF=${START_FRAME}`);
  console.log(`  Baseline: valid=${baseRes.valid} predFin=${baseRes.predFin.toFixed(1)} | CP1=${(baseRes.cp1F / 1000).toFixed(3)}s | CP2=${(baseRes.cp2F / 1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | Lip=${baseRes.launchV.toFixed(1)} projX=${baseRes.projX.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)}`);

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), {
        env: { ...process.env, S3_RL_WORKER: "1" },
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
    const vr = evalRacingLineS3(sim, carId, baseSnap, startPos, START_FRAME, spineInfo, vec, rec);
    fs.writeFileSync(path.join(OUT_DIR, tagName), rec.serialize());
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
      for (let i = 0; i < K_KNOTS; i++) vec[i] = Math.max(-2.5, Math.min(2.5, mean[i] + sigma * y[i]));
      for (let i = K_KNOTS; i < N; i++) vec[i] = Math.max(-2.0, Math.min(2.0, mean[i] + sigma * y[i]));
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
      console.log(`🔥 [gen ${gen}] NEW S3 RACING-LINE predFin=${vr.predFin.toFixed(1)}ms | CP1=${(vr.cp1F / 1000).toFixed(3)}s | CP2=${(vr.cp2F / 1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} leftZ=${vr.minZLeft.toFixed(1)} | bKeep=${vr.bKeep.toFixed(2)} | sig=${sigma.toFixed(4)}`);
    } else if (!top.res.valid && top.res.fitness < bestFit) {
      bestFit = top.res.fitness;
    }

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < mu; k++) sum += weights[k] * ranked[k].vec[i];
      mean[i] = i < K_KNOTS ? Math.max(-2.5, Math.min(2.5, sum)) : Math.max(-2.0, Math.min(2.0, sum));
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
          const yki = (ranked[k].vec[i] - oldMean[i]) / sigma;
          const ykj = (ranked[k].vec[j] - oldMean[j]) / sigma;
          rankMu += weights[k] * yki * ykj;
        }
        const val = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
        C[i][j] = C[j][i] = val;
      }
    }

    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.004, Math.min(0.60, sigma));

    if (gen % 5 === 0) {
      ({ B, D } = jacobiEigen(C));
    }

    if (gen % 25 === 0 || gen === GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals / el).toFixed(0)}/s] valid=${valids}/${lambda} | bestPred=${bestPred.toFixed(1)}ms | genTop=${b.valid ? b.predFin.toFixed(1) : "DNF(" + b.fitness.toFixed(0) + ")"} CP2=${(b.cp2F / 1000).toFixed(3)}s@${b.cp2V.toFixed(1)} Lip=${b.launchV.toFixed(1)} leftZ=${b.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`S3 RACING-LINE CMA-ES DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestPred=${bestPred.toFixed(1)}ms -> ${path.join(OUT_DIR, "best_latest.replay")}`);
}

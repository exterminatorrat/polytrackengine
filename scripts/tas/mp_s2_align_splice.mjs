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

// CLI: node scripts/tas/mp_s2_align_splice.mjs <openerReplay> <tailReplay> <startF> <nProcs> <gens> [outTag]
// Aligns openerReplay from f=startF (e.g. 6000, AFTER CP0 bevel & ramp landing -> 100% valid!) to x=-100
// matching tailReplay's EXACT (z*, vz*, v*, fx*, fz*) state at x=-100, then splices tailReplay's S3+S4 tail
// for an INSTANT verified full-lap WR!
const OPENER_PATH = process.argv[2] || path.join(REPO, "runs/mp_s1_opening/cp1_9.436s.replay");
const TAIL_PATH = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const START_F = Number(process.argv[4] || 6000);
const N_PROCS = Number(process.argv[5] || 10);
const GENS = Number(process.argv[6] || 250);
const OUT_TAG = process.argv[7] || "s2_align";
const OUT_DIR = path.join(REPO, "runs/s2_align", OUT_TAG);

const TARGET_X = -177.8; // Match right at CP1 AFTER 200ms of tailT controls so front-wheel steering angle is 100% synced!
const HANDOFF_LEAD = 220; // Switch to tailT controls 220ms before tail's CP1
const K_STEER = 18;
const N_DIM = K_STEER + 1; // 18 steer knots + 1 handoff frame shift (+-60ms)

function getHeading(q) {
  return { fx: 2 * (q.x * q.z + q.w * q.y), fz: 1 - 2 * (q.x * q.x + q.y * q.y) };
}

function measureTailTarget(sim, carId, tailT) {
  sim.resetCar(carId);
  let pz = 0, pfx = 0, pfz = 0;
  for (let f = 0; f < 9500; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(tailT, f), 1);
    const { x, y, z } = s.position;
    const h = getHeading(s.quaternion);
    if (x <= TARGET_X && y < 5) {
      return { f: f + 1, x, y, z, vz: (z - pz) * 1000, v: s.speedKmh, fx: h.fx, fz: h.fz, dfx: (h.fx - pfx) * 1000, dfz: (h.fz - pfz) * 1000 };
    }
    pz = z; pfx = h.fx; pfz = h.fz;
  }
  throw new Error("Tail never reached TARGET_X");
}

function extractOpenerSteer(openerT, startF, len) {
  const arr = new Int8Array(len);
  for (let i = 0; i < len; i++) {
    const c = ReplayRecorder.getControlsAtFrame(openerT, startF + i);
    arr[i] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
  }
  return arr;
}

function evalAlign(sim, carId, baseSnap, startPos, baseSteer, tailT, target, vec, recordRec = null) {
  sim.restore(baseSnap);
  let pz = startPos.z, pfx = 0, pfz = 0, errS = 0;
  let hitF = -1, hitZ = 0, hitVz = 0, hitV = 0, hitFx = 0, hitFz = 0, hitDfx = 0, hitDfz = 0, minY = 999;
  const tailHandoffF = target.f - HANDOFF_LEAD;
  const opHandoffF = Math.max(START_F + 200, Math.round(tailHandoffF - 12 + vec[K_STEER] * 60));
  const spanF = opHandoffF - START_F;

  for (let f = START_F; f < opHandoffF + 400; f++) {
    let c;
    if (f < opHandoffF) {
      const dt = f - START_F;
      const baseS = dt < baseSteer.length ? baseSteer[dt] : 0;
      const pos = Math.min(K_STEER - 1, Math.max(0, (dt / spanF) * (K_STEER - 1)));
      const i0 = Math.floor(pos), i1 = Math.min(K_STEER - 1, i0 + 1), fr = pos - i0;
      const u = Math.max(-1, Math.min(1, baseS + vec[i0] * (1 - fr) + vec[i1] * fr));
      let dir = 0;
      if (u >= 0.999) { dir = 1; errS = 0; }
      else if (u <= -0.999) { dir = -1; errS = 0; }
      else if (Math.abs(u) < 1e-6) { dir = 0; errS = 0; }
      else {
        errS += u;
        if (errS >= 0.5) { dir = 1; errS -= 1.0; }
        else if (errS <= -0.5) { dir = -1; errS += 1.0; }
      }
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    } else {
      c = ReplayRecorder.getControlsAtFrame(tailT, tailHandoffF + (f - opHandoffF));
    }
    const s = sim.step(carId, c, 1, 9800);
    if (recordRec) recordRec.recordFrame(c);

    const { x, y, z } = s.position;
    const h = getHeading(s.quaternion);
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (x <= TARGET_X && y < 5) {
      hitF = f + 1; hitZ = z; hitVz = (z - pz) * 1000; hitV = s.speedKmh;
      hitFx = h.fx; hitFz = h.fz; hitDfx = (h.fx - pfx) * 1000; hitDfz = (h.fz - pfz) * 1000;
      break;
    }
    pz = z; pfx = h.fx; pfz = h.fz;
  }

  if (hitF < 0 || minY < 0.22) return { fitness: 99999, hitF: -1, stateErr: 9999, finF: -1 };

  const stateErr = Math.abs(hitZ - target.z) * 500.0
    + Math.abs(hitVz - target.vz) * 60.0
    + Math.abs(hitV - target.v) * 25.0
    + Math.hypot(hitFx - target.fx, hitFz - target.fz) * 4000.0
    + Math.hypot(hitDfx - target.dfx, hitDfz - target.dfz) * 400.0;

  let finF = -1, finV = 0;
  if (stateErr < 120 || recordRec) {
    const tailResumeF = tailHandoffF + (hitF - opHandoffF);
    for (let dt = 0; dt < 13000; dt++) {
      const c = ReplayRecorder.getControlsAtFrame(tailT, tailResumeF + dt);
      const s = sim.step(carId, c, 1, 22200);
      if (recordRec) recordRec.recordFrame(c);
      if (s.position.y < 0.22) break;
      if (s.hasFinished) { finF = hitF + dt + 1; finV = s.speedKmh; break; }
    }
  }

  const fitness = finF > 0 ? (finF - 20000) : (hitF + stateErr);
  return { fitness, hitF, hitZ, hitVz, hitV, stateErr, finF, finV };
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

if (process.env.S2A_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const tailT = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());
  const target = measureTailTarget(sim, carId, tailT);
  const baseSteer = extractOpenerSteer(openerT, START_F, 3500);

  sim.resetCar(carId);
  let pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { z: pz };

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalAlign(sim, carId, baseSnap, startPos, baseSteer, tailT, target, item.vec),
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
  const tailT = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());
  const target = measureTailTarget(sim, carId, tailT);
  const baseSteer = extractOpenerSteer(openerT, START_F, 3500);

  sim.resetCar(carId);
  let pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { z: pz };

  const N = N_DIM;
  const x0 = new Array(N).fill(0);
  const baseRes = evalAlign(sim, carId, baseSnap, startPos, baseSteer, tailT, target, x0);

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
  let sigma = 0.08;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== S2 Flat-Straight State-Align & Splice CMA-ES (${N_PROCS} procs) | f=${START_F}->x=${TARGET_X} | N=${N} ===`);
  console.log(`  Target(${path.basename(TAIL_PATH)}): f*=${target.f} z*=${target.z.toFixed(2)} vz*=${target.vz.toFixed(1)} v*=${target.v.toFixed(1)}`);
  console.log(`  Baseline(${path.basename(OPENER_PATH)}): hitF=${baseRes.hitF} z=${baseRes.hitZ.toFixed(2)} vz=${baseRes.hitVz.toFixed(1)} v=${baseRes.hitV.toFixed(1)} err=${baseRes.stateErr.toFixed(1)} fin=${baseRes.finF}`);

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, S2A_WORKER: "1" } });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  let bestFin = baseRes.finF > 0 ? baseRes.finF : 99999;
  let bestErr = baseRes.stateErr;
  const t0 = Date.now();
  let totalEvals = 0;

  function saveWR(vec, fname = null) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_F; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(openerT, f));
    const vr = evalAlign(sim, carId, baseSnap, startPos, baseSteer, tailT, target, vec, rec);
    const fn = fname || `s2a_${(vr.finF / 1000).toFixed(3)}s.replay`;
    fs.writeFileSync(path.join(OUT_DIR, fn), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_s2a.replay"), rec.serialize());
    return vr;
  }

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
      for (let i = 0; i < N; i++) vec[i] = Math.max(-1.5, Math.min(1.5, mean[i] + sigma * y[i]));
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
    let fins = 0;
    for (const r of ranked) if (r.res.finF > 0) fins++;

    const top = ranked[0];
    if (top.res.finF > 0 && top.res.finF < bestFin) {
      bestFin = top.res.finF;
      const vr = saveWR(top.vec);
      console.log(`🏆🔥 [gen ${gen}] NEW ALIGNED WR: ${(vr.finF/1000).toFixed(3)}s @ ${vr.finV.toFixed(1)} | hitF=${vr.hitF} (vs ${target.f}) err=${vr.stateErr.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    } else if (top.res.stateErr < bestErr - 2) {
      bestErr = top.res.stateErr;
      saveWR(top.vec, "best_err.replay");
      console.log(`🎯 [gen ${gen}] err=${bestErr.toFixed(1)} | hitF=${top.res.hitF} z=${top.res.hitZ.toFixed(2)} vz=${top.res.hitVz.toFixed(1)} v=${top.res.hitV.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < mu; k++) sum += weights[k] * ranked[k].vec[i];
      mean[i] = Math.max(-1.5, Math.min(1.5, sum));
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
        for (let k = 0; k < mu; k++) rankMu += weights[k] * ((ranked[k].vec[i] - oldMean[i]) / sigma) * ((ranked[k].vec[j] - oldMean[j]) / sigma);
        C[i][j] = C[j][i] = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
      }
    }
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.002, Math.min(0.35, sigma));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0 || gen === GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals/el).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${(bestFin/1000).toFixed(3)}s | genTop: hitF=${b.hitF} err=${b.stateErr.toFixed(1)} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`S2-ALIGN DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestWR=${(bestFin/1000).toFixed(3)}s -> ${path.join(OUT_DIR, "best_s2a.replay")}`);
}

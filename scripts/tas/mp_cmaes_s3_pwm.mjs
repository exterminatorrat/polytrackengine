import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/mp_cmaes_s3_pwm.mjs <seedReplay> <startFrame> <nProcs> <maxGens> <sigma0> <tag>
// Continuous 1000Hz Sigma-Delta PWM CMA-ES for Sector 3 (U-turn -> CP2 -> Jump-2 Lip).
// Replaces choppy discrete full-lock WD / SD brakes with smooth 1.1°-2.1° micro-PWM steering!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const START_FRAME = Number(process.argv[3] || 11800);
const N_PROCS = Number(process.argv[4] || 10);
const MAX_GENS = Number(process.argv[5] || 400);
const SIGMA0 = Number(process.argv[6] || 0.22);
const TAG = process.argv[7] || "s3pwm_default";
const NO_BRAKE = process.env.NO_BRAKE !== "0"; // default 1: pure W throttle, zero SD brake!

const END_FRAME = 15650;
const SPAN = END_FRAME - START_FRAME;
const KNOT_STEP = 100; // 100ms per knot -> 38 knots for 11800..15600
const N_STEER = Math.ceil(SPAN / KNOT_STEP) + 1;
const N_BRK = 10; // 1000ms brake window (10 x 100ms) when NO_BRAKE=0
const N_DIM = NO_BRAKE ? N_STEER : (N_STEER + N_BRK);
const OUT_DIR = path.join(REPO, "runs/cmaes_s3_pwm", TAG);

function evalCandidate(sim, carId, baseSnap, vec, rec = null) {
  sim.restore(baseSnap);
  let accS = 0, accB = 0;
  let cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minY = 999, minZLeft = 999, maxProg = -9999;
  let prevX = 0, prevZ = 0;

  for (let i = 0; i <= SPAN + 120; i++) {
    const f = START_FRAME + i;
    const kf = Math.min(N_STEER - 1.0001, i / KNOT_STEP);
    const k0 = Math.floor(kf);
    const frac = kf - k0;
    const steer = Math.max(-1, Math.min(1, vec[k0] * (1 - frac) + vec[k0 + 1] * frac));

    let down = false;
    if (!NO_BRAKE && i < N_BRK * 100) {
      const bf = Math.min(N_BRK - 1.0001, i / 100);
      const b0 = Math.floor(bf);
      const bfrac = bf - b0;
      const brk = Math.max(0, Math.min(1, vec[N_STEER + b0] * (1 - bfrac) + vec[N_STEER + b0 + 1] * bfrac));
      accB += brk;
      if (accB >= 0.5) { down = true; accB -= 1; }
    }

    accS += steer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }

    const c = { up: !down, down, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.x < -150 && p.z < minZLeft) minZLeft = p.z;

    // Smooth dense progress metric along S3 (for early generations before launching)
    const prog = (s.nextCheckpointIndex >= 3 ? 500 + (p.z + 82) : (p.x + 250) + (p.z + 150) * 0.7);
    if (prog > maxProg) maxProg = prog;

    if (cp2F < 0 && s.nextCheckpointIndex >= 3) {
      cp2F = f + 1;
      cp2V = s.speedKmh;
    }

    if (cp2F > 0 && launchF < 0 && p.z >= -25.0 && p.y >= 15.0) {
      launchF = f + 1;
      launchV = s.speedKmh;
      launchX = p.x;
      launchVx = (p.x - prevX) * 1000;
      break;
    }

    prevX = p.x; prevZ = p.z;
    if (p.y < 0.1 || (i > 400 && s.speedKmh < 40)) break;
  }

  let fitness = 1e6 - maxProg * 100;
  let effCP2 = 99999;
  let projX = 0;

  if (launchF > 0 && minY >= 0.22 && launchV >= 240.0) {
    projX = launchX + 3.5 * launchVx;
    // Calibrated 7.5ms/m projX law (matches 21.908s & 21.904s S4 landing geometry!)
    // Baseline 21.904s: launchF=15565, launchV=266.5, projX=-155.5 -> effCP2 = 14744.0
    const aimPen = Math.max(0, projX - (-155.5)) * 7.5 + Math.max(0, (-160.5) - projX) * 6.0;
    effCP2 = (launchF - 821) + (266.5 - launchV) * 5.0 + aimPen;
    fitness = effCP2;
  } else if (cp2F > 0 && minY >= 0.22) {
    fitness = 30000 + (cp2F - 14000) - cp2V * 2.0 - maxProg;
  }

  return { fitness, effCP2, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY };
}

function extractSeedVec(toggles) {
  const vec = new Float64Array(N_DIM);
  for (let k = 0; k < N_STEER; k++) {
    const f0 = START_FRAME + k * KNOT_STEP;
    const f1 = Math.min(END_FRAME, f0 + KNOT_STEP);
    let sum = 0, cnt = 0;
    for (let f = f0; f < f1; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      cnt++;
    }
    vec[k] = cnt > 0 ? sum / cnt : 0;
  }
  if (!NO_BRAKE) {
    for (let b = 0; b < N_BRK; b++) {
      const f0 = START_FRAME + b * 100;
      let sum = 0;
      for (let f = f0; f < f0 + 100; f++) {
        const c = ReplayRecorder.getControlsAtFrame(toggles, f);
        if (c.down) sum += 1;
      }
      vec[N_STEER + b] = sum / 100;
    }
  }
  return vec;
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) {
    sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  }
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(({ idx, vec }) => ({
        idx,
        res: evalCandidate(sim, carId, baseSnap, vec),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "stop") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const car0 = sim0.createCar(sim0.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    sim0.step(car0, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  }
  const baseSnap = sim0.snapshot();
  const mean = extractSeedVec(toggles);
  const baseRes = evalCandidate(sim0, car0, baseSnap, mean);

  const LAMBDA = 48;
  const MU = 24;
  console.log(`=== S3 1000Hz Sigma-Delta PWM CMA-ES (${N_PROCS} procs) | startF=${START_FRAME} | N=${N_DIM} | NO_BRAKE=${NO_BRAKE?1:0} | sigma0=${SIGMA0} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base: CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | Lip=${(baseRes.launchF/1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)} projX=${baseRes.projX.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)} | effCP2=${baseRes.effCP2.toFixed(1)}`);

  // Diagonal CMA-ES (sep-CMA-ES) for fast, stable 38-D convergence
  const weights = new Float64Array(MU);
  let sumW = 0;
  for (let i = 0; i < MU; i++) { weights[i] = Math.log(MU + 0.5) - Math.log(i + 1); sumW += weights[i]; }
  for (let i = 0; i < MU; i++) weights[i] /= sumW;
  let sumW2 = 0;
  for (let i = 0; i < MU; i++) sumW2 += weights[i] * weights[i];
  const muEff = 1 / sumW2;

  const cc = (4 + muEff / N_DIM) / (N_DIM + 4 + 2 * muEff / N_DIM);
  const cs = (muEff + 2) / (N_DIM + muEff + 5);
  const c1 = 2 / ((N_DIM + 1.3) ** 2 + muEff);
  const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N_DIM + 2) ** 2 + muEff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N_DIM + 1)) - 1) + cs;
  const chiN = Math.sqrt(N_DIM) * (1 - 1 / (4 * N_DIM) + 1 / (21 * N_DIM * N_DIM));

  let sigma = SIGMA0;
  const pc = new Float64Array(N_DIM);
  const ps = new Float64Array(N_DIM);
  const C = new Float64Array(N_DIM).fill(1.0);
  const D = new Float64Array(N_DIM).fill(1.0);

  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function saveReplay(vec, fname, latestName) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalCandidate(sim0, car0, baseSnap, vec, rec);
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, latestName), str);
  }

  const workers = [];
  await Promise.all(Array.from({ length: N_PROCS }, () => new Promise((resolve) => {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, MP_WORKER: "1" } });
    w.once("message", (m) => { if (m.type === "ready") resolve(); });
    workers.push(w);
  })));

  let bestEff = baseRes.effCP2 < 90000 ? baseRes.effCP2 : 99999;
  let bestCP2F = baseRes.cp2F > 0 ? baseRes.cp2F : 99999;
  const t0 = Date.now();

  for (let gen = 1; gen <= MAX_GENS; gen++) {
    const pop = [];
    for (let i = 0; i < LAMBDA; i++) {
      const z = new Float64Array(N_DIM);
      const x = new Float64Array(N_DIM);
      for (let d = 0; d < N_DIM; d++) {
        z[d] = randn();
        const lo = d < N_STEER ? -1 : 0;
        x[d] = Math.max(lo, Math.min(1, mean[d] + sigma * D[d] * z[d]));
      }
      pop.push({ idx: i, z, vec: Array.from(x) });
    }

    const batches = Array.from({ length: N_PROCS }, () => []);
    pop.forEach((p, i) => batches[i % N_PROCS].push({ idx: p.idx, vec: p.vec }));

    const allRes = new Array(LAMBDA);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      if (batches[wi].length === 0) return resolve();
      w.once("message", (msg) => {
        for (const r of msg.results) allRes[r.idx] = r.res;
        resolve();
      });
      w.send({ type: "eval", batch: batches[wi] });
    })));

    const order = pop.map((p, i) => ({ ...p, res: allRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let launches = 0;
    for (const o of order) {
      if (o.res.launchF > 0) launches++;
      if (o.res.effCP2 < bestEff - 0.3) {
        bestEff = o.res.effCP2;
        const r = o.res;
        console.log(`🔥🏆 [gen ${gen}] NEW S3-PWM effCP2=${bestEff.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
        saveReplay(o.vec, `s3pwm_${Math.round(bestEff)}_cp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_s3pwm.replay");
      }
      if (o.res.cp2F > 0 && o.res.cp2F < bestCP2F - 3 && o.res.launchV >= 245.0) {
        bestCP2F = o.res.cp2F;
        const r = o.res;
        console.log(`⚡ [gen ${gen}] NEW S3-PWM minCP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)} eff=${r.effCP2.toFixed(1)}`);
        saveReplay(o.vec, `s3pwm_mincp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_mincp2.replay");
      }
    }

    // CMA-ES update
    const oldMean = Float64Array.from(mean);
    mean.fill(0);
    for (let i = 0; i < MU; i++) {
      const v = order[i].vec;
      for (let d = 0; d < N_DIM; d++) mean[d] += weights[i] * v[d];
    }

    let psNorm2 = 0;
    for (let d = 0; d < N_DIM; d++) {
      const step = (mean[d] - oldMean[d]) / (sigma * D[d]);
      ps[d] = (1 - cs) * ps[d] + Math.sqrt(cs * (2 - cs) * muEff) * step;
      psNorm2 += ps[d] * ps[d];
    }
    const hsig = Math.sqrt(psNorm2) / Math.sqrt(1 - (1 - cs) ** (2 * gen)) < (1.4 + 2 / (N_DIM + 1)) * chiN ? 1 : 0;

    for (let d = 0; d < N_DIM; d++) {
      const step = (mean[d] - oldMean[d]) / sigma;
      pc[d] = (1 - cc) * pc[d] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * step;
      let rankMu = 0;
      for (let i = 0; i < MU; i++) {
        const diff = (order[i].vec[d] - oldMean[d]) / sigma;
        rankMu += weights[i] * diff * diff;
      }
      C[d] = (1 - c1 - cmu) * C[d] + c1 * (pc[d] * pc[d] + (1 - hsig) * cc * (2 - cc) * C[d]) + cmu * rankMu;
      D[d] = Math.sqrt(Math.max(1e-6, Math.min(4.0, C[d])));
    }
    sigma = Math.max(0.004, Math.min(0.45, sigma * Math.exp((cs / damps) * (Math.sqrt(psNorm2) / chiN - 1))));

    if (gen % 25 === 0 || gen === MAX_GENS) {
      const dt = (Date.now() - t0) / 1000;
      const rate = ((gen * LAMBDA) / dt).toFixed(0);
      console.log(`[gen ${gen}/${MAX_GENS} | ${dt.toFixed(1)}s | ${rate}/s] launches=${launches}/${LAMBDA} | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2F/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
  console.log(`S3-PWM DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2F/1000).toFixed(3)}s`);
}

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

// CLI: node scripts/tas/mp_cmaes_s3_nomid.mjs <seedReplay> <nProcs> <maxGens> <initSteer> <tag>
// PURE ZERO-MID-BRAKE U-TURN DISCOVERY (f=9150 -> Jump-2 Lip):
//   - Starts BEFORE CP1 (f=9150) so entry brake can start early (like TAS WR's 308 km/h @ CP1)
//   - ONLY ONE entry brake block [brkS, brkE] allowed; ZERO brakes after brkE (100% full W throttle!)
//   - 35 continuous 1000Hz Sigma-Delta steering knots (9150..12650) to find grip-preserving non-drift bank line
//   - Closed-loop Pure-Pursuit + ramp WD-aim switch (zSw) from f=12650 -> Jump-2 Lip
//   - Exact 1ms-calibrated 11.5 ms/(km/h) + 11.5 ms/m effCP2 objective!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const MAX_GENS = Number(process.argv[4] || 600);
const INIT_STEER = Number(process.argv[5] || 0.78);
const TAG = process.argv[6] || "nomid_r1";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3_nomid", TAG);

const START_FRAME = 9150;
const PP_START = 12650;
const MAX_FRAME = 15850;
const KNOT_STEP = 100;
const N_STEER = Math.ceil((PP_START - START_FRAME) / KNOT_STEP) + 1; // 36 knots (9150..12650)
// Extra params: [brkS, brkE, Kp1, Kp2, bxOff, bzOff, zSwOff, aimSteer]
const N_EXTRA = 8;
const N_DIM = N_STEER + N_EXTRA;

function evalCandidate(sim, carId, baseSnap, vec, rec = null) {
  sim.restore(baseSnap);
  let accS = 0;
  const brkS = Math.max(9150, Math.min(9550, 9320 + vec[N_STEER + 0] * 180));
  const brkE = Math.max(brkS + 100, Math.min(10450, 9950 + vec[N_STEER + 1] * 250));
  const Kp1 = Math.max(0.5, 2.6 + vec[N_STEER + 2] * 1.4);
  const Kp2 = Math.max(0.5, 2.6 + vec[N_STEER + 3] * 1.4);
  const bx = -109.0 + vec[N_STEER + 4] * 6.0;
  const bz = -97.5 + vec[N_STEER + 5] * 6.0;
  const zSw = Math.max(-85, Math.min(-35, -62 + vec[N_STEER + 6] * 20.0));
  const aimSteer = Math.max(0.3, Math.min(1.0, 0.92 + vec[N_STEER + 7] * 0.3));

  let cp1F = -1, cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minY = 999, minZLeft = 999, maxProg = -9999;
  let prevX = -152.0, prevZ = -2.6;
  let curPPSteer = 0.5;
  let reachedBank = false;

  for (let f = START_FRAME; f < MAX_FRAME; f++) {
    let steer = 0;
    let down = false;

    if (f < PP_START) {
      const i = f - START_FRAME;
      const kf = Math.min(N_STEER - 1.0001, i / KNOT_STEP);
      const k0 = Math.floor(kf);
      const frac = kf - k0;
      steer = Math.max(-1, Math.min(1, vec[k0] * (1 - frac) + vec[k0 + 1] * frac));
      if (f >= brkS && f < brkE) down = true;
    } else {
      steer = curPPSteer;
    }

    accS += steer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }

    const c = { up: !down, down, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    const vx = (p.x - prevX) * 1000;
    const vz = (p.z - prevZ) * 1000;
    prevX = p.x; prevZ = p.z;

    if (p.y < minY) minY = p.y;
    if (p.z < -70) reachedBank = true;
    if (p.x < -150 && p.z < minZLeft) minZLeft = p.z;

    if (cp1F < 0 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp2F < 0 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    // Pure-Pursuit steer for next frame
    if (s.nextCheckpointIndex >= 3 && p.z > zSw) {
      curPPSteer = aimSteer;
    } else {
      let tx = bx, tz = bz, kp = Kp1;
      if (s.nextCheckpointIndex >= 3) { tx = -101.0; tz = -15.0; kp = Kp2; }
      else if (p.x > bx - 10 && p.z > bz - 16) { tx = -101.0; tz = -76.0; kp = Kp2; }
      const dx = tx - p.x, dz = tz - p.z;
      const err = Math.atan2(vx * dz - vz * dx, vx * dx + vz * dz);
      curPPSteer = Math.max(-1, Math.min(1, kp * err));
    }

    // Monotonic progress along S3 (prevents wall-cheating!)
    let prog = -p.z;
    if (s.nextCheckpointIndex >= 3) {
      prog = 900 + (p.z + 82) * 5.0;
    } else if (reachedBank && p.z < -105) {
      const distB = Math.hypot(p.x - bx, p.z - bz);
      prog = 600 - distB * 3.0;
    }
    if (prog > maxProg) maxProg = prog;

    if (cp2F > 0 && launchF < 0 && p.z >= -25.0 && p.y >= 15.0) {
      launchF = f + 1;
      launchV = s.speedKmh;
      launchX = p.x;
      launchVx = vx;
      break;
    }
    if (p.y < 0.1 || (f > START_FRAME + 700 && s.speedKmh < 40)) break;
  }

  let fitness = 1e6 - maxProg * 100;
  let effCP2 = 99999, projX = 0;
  if (launchF > 0 && minY >= 0.22 && launchV >= 245.0) {
    projX = launchX + 3.5 * launchVx;
    const aimPen = Math.max(0, projX - (-155.5)) * 11.5 + Math.max(0, (-161.5) - projX) * 6.0;
    effCP2 = (launchF - 821) + (266.5 - launchV) * 11.5 + aimPen;
    fitness = effCP2;
  } else if (cp2F > 0 && minY >= 0.22) {
    fitness = 30000 + (cp2F - 14000) - cp2V * 2.0 - maxProg;
  }
  return { fitness, effCP2, cp1F, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY };
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(({ idx, vec }) => ({ idx, res: evalCandidate(sim, carId, baseSnap, vec) }));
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
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim0.snapshot();

  const mean = new Float64Array(N_DIM);
  for (let k = 0; k < N_STEER; k++) mean[k] = k < 3 ? 0.3 : INIT_STEER; // smooth right turn around bank!

  const baseRes = evalCandidate(sim0, car0, baseSnap, mean);
  console.log(`=== S3 ZERO-MID-BRAKE U-TURN DISCOVERY (${N_PROCS} procs) | N=${N_DIM} | initSteer=${INIT_STEER} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base: CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} Lip=${(baseRes.launchF/1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)} effCP2=${baseRes.effCP2.toFixed(1)}`);

  const LAMBDA = 48, MU = 24;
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
  let sigma = 0.25;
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
  let bestCP2 = baseRes.cp2F > 0 ? baseRes.cp2F : 99999;
  const t0 = Date.now();

  for (let gen = 1; gen <= MAX_GENS; gen++) {
    const pop = [];
    for (let i = 0; i < LAMBDA; i++) {
      const x = new Float64Array(N_DIM);
      for (let d = 0; d < N_DIM; d++) {
        const lo = d < N_STEER ? -1 : -2;
        const hi = d < N_STEER ? 1 : 2;
        x[d] = Math.max(lo, Math.min(hi, mean[d] + sigma * D[d] * randn()));
      }
      pop.push({ idx: i, vec: Array.from(x) });
    }
    const batches = Array.from({ length: N_PROCS }, () => []);
    pop.forEach((p, i) => batches[i % N_PROCS].push({ idx: p.idx, vec: p.vec }));

    const allRes = new Array(LAMBDA);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      if (batches[wi].length === 0) return resolve();
      w.once("message", (msg) => { for (const r of msg.results) allRes[r.idx] = r.res; resolve(); });
      w.send({ type: "eval", batch: batches[wi] });
    })));

    const order = pop.map((p, i) => ({ ...p, res: allRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let launches = 0;
    for (const o of order) {
      if (o.res.launchF > 0) launches++;
      if (o.res.effCP2 < bestEff - 0.5) {
        bestEff = o.res.effCP2;
        const r = o.res;
        console.log(`🔥🏆 [gen ${gen}] NO-MID-BRK effCP2=${bestEff.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | sig=${sigma.toFixed(4)}`);
        saveReplay(o.vec, `nomid_${Math.round(bestEff)}_cp2_${(r.cp2F/1000).toFixed(3)}s.replay`, "best_nomid.replay");
      }
      if (o.res.cp2F > 0 && o.res.cp2F < bestCP2 - 3 && o.res.launchV >= 245) {
        bestCP2 = o.res.cp2F;
        const r = o.res;
        console.log(`⚡ [gen ${gen}] NO-MID-BRK minCP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)}`);
        saveReplay(o.vec, `nomid_mincp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_mincp2.replay");
      }
    }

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
      for (let i = 0; i < MU; i++) { const diff = (order[i].vec[d] - oldMean[d]) / sigma; rankMu += weights[i] * diff * diff; }
      C[d] = (1 - c1 - cmu) * C[d] + c1 * (pc[d] * pc[d] + (1 - hsig) * cc * (2 - cc) * C[d]) + cmu * rankMu;
      D[d] = Math.sqrt(Math.max(1e-6, Math.min(4.0, C[d])));
    }
    sigma = Math.max(0.005, Math.min(0.40, sigma * Math.exp((cs / damps) * (Math.sqrt(psNorm2) / chiN - 1))));

    if (gen % 25 === 0 || gen === MAX_GENS) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${MAX_GENS} | ${dt.toFixed(1)}s | ${((gen*LAMBDA)/dt).toFixed(0)}/s] launches=${launches}/${LAMBDA} | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
  console.log(`NO-MID-BRK DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2/1000).toFixed(3)}s`);
}

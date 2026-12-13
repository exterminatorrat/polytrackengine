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

// CLI: node scripts/tas/mp_cmaes_s3_res.mjs <seedReplay> <nProcs> <maxGens> <sigma0> <tag>
// Residual 1000Hz Sigma-Delta PWM + Smooth Brake-Block Timing Shifts for Sector 3 (9350 -> 15650).
// Gen 0 is 100% bit-for-bit feasible (21.904s: CP2=14.744s@248.2, Lip=15.565s@266.5, effCP2=14744.0)!
// Smoothly shrinks/eliminates both mid-turn SD brakes (12333..12396, 12581..12631), shifts entry brake
// (9382..9969), and dials down the 2.56s full-lock WD stretch into smooth 1000Hz micro-PWM!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const MAX_GENS = Number(process.argv[4] || 500);
const SIGMA0 = Number(process.argv[5] || 0.045);
const TAG = process.argv[6] || "s3res_r1";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3_res", TAG);

const START_FRAME = 9350;
const END_FRAME = 15650;
const SPAN = END_FRAME - START_FRAME;
const KNOT_STEP = 100;
const N_STEER = Math.ceil(SPAN / KNOT_STEP) + 1; // 64 knots

function extractBase(toggles) {
  const steer = new Int8Array(SPAN + 200);
  const up = new Uint8Array(SPAN + 200);
  const down = new Uint8Array(SPAN + 200);
  const blocks = [];
  let inBrk = false, bStart = 0, bUp = 0;
  for (let i = 0; i < SPAN + 200; i++) {
    const f = START_FRAME + i;
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    steer[i] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
    up[i] = c.up ? 1 : 0;
    down[i] = c.down ? 1 : 0;
    if (c.down && !inBrk) { inBrk = true; bStart = f; bUp = up[i]; }
    else if (!c.down && inBrk) { inBrk = false; if (f - bStart >= 15) blocks.push({ s: bStart, e: f, up: bUp }); }
  }
  if (inBrk) blocks.push({ s: bStart, e: START_FRAME + SPAN + 200, up: bUp });
  const activeBlocks = blocks.filter(b => b.s < 15000).slice(0, 4);
  return { steer, up, down, blocks: activeBlocks };
}

function evalCandidate(sim, carId, baseSnap, base, vec, rec = null) {
  sim.restore(baseSnap);
  let accS = 0;
  let cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minY = 999, minZLeft = 999, maxProg = -9999;
  let prevX = 0;

  const nBlk = base.blocks.length;
  const bs = new Float64Array(nBlk);
  const be = new Float64Array(nBlk);
  for (let b = 0; b < nBlk; b++) {
    bs[b] = base.blocks[b].s + vec[N_STEER + b * 2] * 150;
    be[b] = base.blocks[b].e + vec[N_STEER + b * 2 + 1] * 150;
  }

  for (let i = 0; i <= SPAN + 120; i++) {
    const f = START_FRAME + i;
    const kf = Math.min(N_STEER - 1.0001, i / KNOT_STEP);
    const k0 = Math.floor(kf);
    const frac = kf - k0;
    const dSteer = vec[k0] * (1 - frac) + vec[k0 + 1] * frac;
    const steer = Math.max(-1, Math.min(1, base.steer[i] + dSteer));

    accS += steer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }

    let up = !!base.up[i], down = !!base.down[i];
    if (f < 15100 && nBlk > 0) {
      let inOrig = false, inShift = false, shiftUp = false;
      for (let b = 0; b < nBlk; b++) {
        if (f >= base.blocks[b].s && f < base.blocks[b].e) inOrig = true;
        if (f >= bs[b] && f < be[b]) { inShift = true; shiftUp = !!base.blocks[b].up; }
      }
      if (inShift) { down = true; up = shiftUp; }
      else if (inOrig) { down = false; up = true; }
    }
    const c = { up, down, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.x < -150 && p.z < minZLeft) minZLeft = p.z;

    const prog = s.nextCheckpointIndex >= 3 ? (600 + (p.z + 82) * 3) : (p.x + 250 + (p.z + 150) * 0.5);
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
    prevX = p.x;
    if (p.y < 0.1 || (i > 500 && s.speedKmh < 40)) break;
  }

  let fitness = 1e6 - maxProg * 100;
  let effCP2 = 99999, projX = 0;
  if (launchF > 0 && minY >= 0.22 && launchV >= 245.0) {
    projX = launchX + 3.5 * launchVx;
    // Empirically verified to within 1ms across 5 distinct closed S3->S4 runs (49ms span):
    //   1 km/h at Jump-2 lip = 11.5 ms at Finish
    //   1 m of projX right of -155.5 = 11.5 ms at Finish
    const aimPen = Math.max(0, projX - (-155.5)) * 11.5 + Math.max(0, (-161.5) - projX) * 6.0;
    effCP2 = (launchF - 821) + (266.5 - launchV) * 11.5 + aimPen;
    fitness = effCP2;
  } else if (cp2F > 0 && minY >= 0.22) {
    fitness = 30000 + (cp2F - 14000) - cp2V * 2.0 - maxProg;
  }
  return { fitness, effCP2, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY };
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const base = extractBase(toggles);
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(({ idx, vec }) => ({ idx, res: evalCandidate(sim, carId, baseSnap, base, vec) }));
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
  const base = extractBase(toggles);
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim0.snapshot();

  const N_DIM = N_STEER + base.blocks.length * 2;
  const mean = new Float64Array(N_DIM); // vec=0 => exact bit-for-bit seed on Gen 0!
  const baseRes = evalCandidate(sim0, car0, baseSnap, base, mean);

  console.log(`=== S3 RESIDUAL 1000Hz PWM + BRAKE-SHIFT CMA-ES (${N_PROCS} procs) | N=${N_DIM} (${base.blocks.length} brk blocks) | sigma0=${SIGMA0} ===`);
  console.log(`  Blocks=${JSON.stringify(base.blocks)} | Base: CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} Lip=${(baseRes.launchF/1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)} projX=${baseRes.projX.toFixed(1)} leftZ=${baseRes.minZLeft.toFixed(1)} | effCP2=${baseRes.effCP2.toFixed(1)}`);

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
    evalCandidate(sim0, car0, baseSnap, base, vec, rec);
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
      for (let d = 0; d < N_DIM; d++) x[d] = Math.max(-2, Math.min(2, mean[d] + sigma * D[d] * randn()));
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
        console.log(`🔥🏆 [gen ${gen}] NEW S3-RES effCP2=${bestEff.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
        saveReplay(o.vec, `s3res_${Math.round(bestEff)}_cp2_${(r.cp2F/1000).toFixed(3)}s.replay`, "best_s3res.replay");
      }
      if (o.res.cp2F > 0 && o.res.cp2F < bestCP2 - 3 && o.res.launchV >= 245) {
        bestCP2 = o.res.cp2F;
        const r = o.res;
        console.log(`⚡ [gen ${gen}] NEW S3-RES minCP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)}`);
        saveReplay(o.vec, `s3res_mincp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_mincp2.replay");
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
    sigma = Math.max(0.004, Math.min(0.35, sigma * Math.exp((cs / damps) * (Math.sqrt(psNorm2) / chiN - 1))));

    if (gen % 25 === 0 || gen === MAX_GENS) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${MAX_GENS} | ${dt.toFixed(1)}s | ${((gen*LAMBDA)/dt).toFixed(0)}/s] launches=${launches}/${LAMBDA} | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
  console.log(`S3-RES DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCP2/1000).toFixed(3)}s`);
}

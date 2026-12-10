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

// CLI: node scripts/tas/mp_cmaes_s1_pwm.mjs <seedReplay> <nProcs> <maxGens> <sigma0> <tag>
// Continuous 1000Hz Sigma-Delta PWM CMA-ES for S1 + S2 (f=0 -> CP1 ~9.448s).
// Optimizes smooth left-curb entry (f=0..4400 @ 100ms knots) + S2 jump/ramp (4400..9400 @ 250ms knots)
// directly minimizing effCP1 = cp1F - (cp1V - 320.2) * 5.0 + |z_cp1 - (-2.6)| * 2.0!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const MAX_GENS = Number(process.argv[4] || 400);
const SIGMA0 = Number(process.argv[5] || 0.12);
const TAG = process.argv[6] || "s1pwm_default";
const OUT_DIR = path.join(REPO, "runs/cmaes_s1_pwm", TAG);

// Knot frame schedule: 0..4400 every 100ms (45 knots), then 4650..9650 every 250ms (20 knots) => 65 steer knots
// Plus 8 smooth start/end timing shift parameters (scaled by 150ms) for the 4 legacy coast/brake blocks in 21.904s:
//   0: [3760..3998] NO_W, 1: [4201..4349] W+S, 2: [5110..5384] W+S, 3: [9104..9382] NO_W
const KNOT_FRAMES = [];
for (let f = 0; f <= 4400; f += 100) KNOT_FRAMES.push(f);
for (let f = 4650; f <= 9650; f += 250) KNOT_FRAMES.push(f);
const N_STEER = KNOT_FRAMES.length;
const BLOCKS = [
  { s: 3760, e: 3998, up: false, down: false },
  { s: 4201, e: 4349, up: true,  down: true  },
  { s: 5110, e: 5384, up: true,  down: true  },
  { s: 9104, e: 9382, up: false, down: false },
];
const N_DIM = N_STEER + BLOCKS.length * 2;
const MAX_F = 9650;

function sampleSteer(vec, f) {
  let lo = 0, hi = N_STEER - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (KNOT_FRAMES[mid] <= f) lo = mid; else hi = mid;
  }
  const f0 = KNOT_FRAMES[lo], f1 = KNOT_FRAMES[hi];
  const frac = f1 > f0 ? (f - f0) / (f1 - f0) : 0;
  return vec[lo] * (1 - frac) + vec[hi] * frac;
}

function extractSeedArrays(toggles) {
  const steer = new Int8Array(MAX_F);
  for (let f = 0; f < MAX_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    steer[f] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
  }
  return { steer };
}

function evalCandidate(sim, carId, base, vec, rec = null) {
  sim.resetCar(carId);
  let accS = 0;
  let cp0F = -1, cp1F = -1, cp1V = 0, cp1Z = 0, minY = 999, z2405 = 0, v2405 = 0;
  let minX = 999;

  // Compute shifted block intervals (vec=0 => exact 21.904s!)
  const b0s = BLOCKS[0].s + vec[N_STEER + 0] * 150, b0e = BLOCKS[0].e + vec[N_STEER + 1] * 150;
  const b1s = BLOCKS[1].s + vec[N_STEER + 2] * 150, b1e = BLOCKS[1].e + vec[N_STEER + 3] * 150;
  const b2s = BLOCKS[2].s + vec[N_STEER + 4] * 150, b2e = BLOCKS[2].e + vec[N_STEER + 5] * 150;
  const b3s = BLOCKS[3].s + vec[N_STEER + 6] * 150, b3e = BLOCKS[3].e + vec[N_STEER + 7] * 150;

  for (let f = 0; f < MAX_F; f++) {
    const steer = Math.max(-1, Math.min(1, base.steer[f] + sampleSteer(vec, f)));
    accS += steer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }

    let up = true, down = false;
    if (f >= 9382) { up = false; down = true; }
    else if (f >= b0s && f < b0e) { up = false; down = false; }
    else if (f >= b1s && f < b1e) { up = true;  down = true;  }
    else if (f >= b2s && f < b2e) { up = true;  down = true;  }
    else if (f >= b3s && f < b3e) { up = false; down = false; }

    const c = { up, down, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (p.x < minX) minX = p.x;
    if (f === 2404) { z2405 = p.z; v2405 = s.speedKmh; }
    if (cp0F < 0 && s.nextCheckpointIndex >= 1) cp0F = f + 1;
    if (cp1F < 0 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1;
      cp1V = s.speedKmh;
      cp1Z = p.z;
      break;
    }
    if (p.y < 0.1 || (f > 500 && s.speedKmh < 30)) break;
  }

  let fitness = 1e6 + minX * 100;
  let effCP1 = 99999;
  if (cp1F > 0 && minY >= 0.22 && cp1V >= 280) {
    // Reward faster CP1, higher arrival speed, and staying near target lane z in [-6, +2]
    const zPen = Math.max(0, Math.abs(cp1Z - (-2.6)) - 2.5) * 4.0;
    effCP1 = cp1F - (cp1V - 320.2) * 5.0 + zPen;
    fitness = effCP1;
  } else if (cp0F > 0 && minY >= 0.22) {
    fitness = 50000 + cp0F + minX * 50;
  }

  return { fitness, effCP1, cp0F, cp1F, cp1V, cp1Z, z2405, v2405, minY };
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const base = extractSeedArrays(toggles);
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(({ idx, vec }) => ({
        idx,
        res: evalCandidate(sim, carId, base, vec),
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
  const base = extractSeedArrays(toggles);
  const mean = new Float64Array(N_DIM); // residual = 0 => exact bit-for-bit seed on Gen 0!
  const baseRes = evalCandidate(sim0, car0, base, mean);

  const LAMBDA = 48, MU = 24;
  console.log(`=== S1+S2 1000Hz Sigma-Delta PWM CMA-ES (${N_PROCS} procs) | N=${N_DIM} | sigma0=${SIGMA0} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base: CP0=${(baseRes.cp0F/1000).toFixed(3)}s CP1=${(baseRes.cp1F/1000).toFixed(3)}s@${baseRes.cp1V.toFixed(1)} z2405=${baseRes.z2405.toFixed(2)} | effCP1=${baseRes.effCP1.toFixed(1)}`);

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

  function saveReplay(vec, fname) {
    const rec = new ReplayRecorder();
    evalCandidate(sim0, car0, base, vec, rec);
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, "best_s1pwm.replay"), str);
  }

  const workers = [];
  await Promise.all(Array.from({ length: N_PROCS }, () => new Promise((resolve) => {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, MP_WORKER: "1" } });
    w.once("message", (m) => { if (m.type === "ready") resolve(); });
    workers.push(w);
  })));

  let bestEff = baseRes.effCP1 < 90000 ? baseRes.effCP1 : 99999;
  let bestCP1 = baseRes.cp1F > 0 ? baseRes.cp1F : 99999;
  const t0 = Date.now();

  for (let gen = 1; gen <= MAX_GENS; gen++) {
    const pop = [];
    for (let i = 0; i < LAMBDA; i++) {
      const x = new Float64Array(N_DIM);
      for (let d = 0; d < N_DIM; d++) {
        x[d] = Math.max(-2, Math.min(2, mean[d] + sigma * D[d] * randn()));
      }
      pop.push({ idx: i, vec: Array.from(x) });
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
    let hits = 0;
    for (const o of order) {
      if (o.res.cp1F > 0) hits++;
      if (o.res.effCP1 < bestEff - 0.5) {
        bestEff = o.res.effCP1;
        if (o.res.cp1F < bestCP1) bestCP1 = o.res.cp1F;
        const r = o.res;
        console.log(`🔥🏆 [gen ${gen}] NEW S1-PWM effCP1=${bestEff.toFixed(1)} | CP0=${(r.cp0F/1000).toFixed(3)}s CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} z2405=${r.z2405.toFixed(2)}@${r.v2405.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
        saveReplay(o.vec, `s1pwm_cp1_${(r.cp1F/1000).toFixed(3)}s_v${r.cp1V.toFixed(1)}.replay`);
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
      console.log(`[gen ${gen}/${MAX_GENS} | ${dt.toFixed(1)}s | ${rate}/s] hits=${hits}/${LAMBDA} | bestEff=${bestEff.toFixed(1)} bestCP1=${(bestCP1/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
  console.log(`S1-PWM DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestEff=${bestEff.toFixed(1)} bestCP1=${(bestCP1/1000).toFixed(3)}s`);
}

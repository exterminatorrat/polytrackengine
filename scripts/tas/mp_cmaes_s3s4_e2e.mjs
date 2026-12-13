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

// CLI: node scripts/tas/mp_cmaes_s3s4_e2e.mjs <seedReplay> <nProcs> <maxGens> <sigma0> <tag>
// DIRECT END-TO-END S3 + JUMP-2 + FINAL DECK (f=9350 -> FINISH) 1000Hz RESIDUAL PWM CMA-ES!
// Zero proxy heuristics! Zero splicing mismatch! 100% bit-for-bit exact seed on Gen 0!
// Co-optimizes:
//   - 32 S3 residual 1000Hz steering knots (9350..15550 @ 200ms)
//   - 6 S3 brake-block boundary shifts (entry brake + mid-turn SD brakes)
//   - 6 Jump-2 transition/air timing shifts (ramp-to-WS, WS/WSD/WSA air brakes)
//   - 36 Final Deck residual 1000Hz steering knots (18350..21950 @ 100ms)
//   Total: ~80D continuous optimization directly minimizing TRUE FINISH TIME!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const MAX_GENS = Number(process.argv[4] || 1200);
const SIGMA0 = Number(process.argv[5] || 0.015);
const TAG = process.argv[6] || "e2e_r1";
const OUT_DIR = path.join(REPO, "runs/cmaes_s3s4_e2e", TAG);

const START_FRAME = 9350;
const MAX_FRAME = 22300;
const SPAN = MAX_FRAME - START_FRAME;

// Steering knot schedules
const S3_KNOTS = [];
for (let f = 9350; f <= 15550; f += 200) S3_KNOTS.push(f); // 32 knots
const S4_KNOTS = [];
for (let f = 18350; f <= 21950; f += 100) S4_KNOTS.push(f); // 37 knots
const N_S3 = S3_KNOTS.length;
const N_S4 = S4_KNOTS.length;

function extractBase(toggles) {
  const steer = new Int8Array(SPAN);
  const up = new Uint8Array(SPAN);
  const down = new Uint8Array(SPAN);
  for (let i = 0; i < SPAN; i++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, START_FRAME + i);
    steer[i] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
    up[i] = c.up ? 1 : 0;
    down[i] = c.down ? 1 : 0;
  }
  // Detect all down=true blocks in S3 (9350..15000) and Jump-2 air (15400..18350)
  const s3Blocks = [];
  const j2Blocks = [];
  let inD = false, ds = 0, upVal = 0;
  for (let i = 0; i < SPAN; i++) {
    const f = START_FRAME + i;
    if (down[i] && !inD) { inD = true; ds = f; upVal = up[i]; }
    else if (!down[i] && inD) {
      inD = false;
      if (f - ds >= 15) {
        if (ds < 15000 && s3Blocks.length < 4) s3Blocks.push({ s: ds, e: f, up: upVal });
        else if (ds >= 15300 && ds < 18350 && j2Blocks.length < 4) j2Blocks.push({ s: ds, e: f, up: upVal });
      }
    }
  }
  return { steer, up, down, s3Blocks, j2Blocks };
}

function sampleLinear(vec, offset, knots, f) {
  if (f < knots[0] || f > knots[knots.length - 1]) return 0;
  let lo = 0, hi = knots.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (knots[mid] <= f) lo = mid; else hi = mid;
  }
  const f0 = knots[lo], f1 = knots[hi];
  const frac = f1 > f0 ? (f - f0) / (f1 - f0) : 0;
  return vec[offset + lo] * (1 - frac) + vec[offset + hi] * frac;
}

function evalCandidate(sim, carId, baseSnap, base, vec, rec = null) {
  sim.restore(baseSnap);
  let accS = 0;
  const nS3B = base.s3Blocks.length;
  const nJ2B = base.j2Blocks.length;
  const offS4 = N_S3;
  const offS3B = N_S3 + N_S4;
  const offJ2B = offS3B + nS3B * 2;

  const s3s = new Float64Array(nS3B), s3e = new Float64Array(nS3B);
  for (let b = 0; b < nS3B; b++) {
    s3s[b] = base.s3Blocks[b].s + vec[offS3B + b * 2] * 150;
    s3e[b] = base.s3Blocks[b].e + vec[offS3B + b * 2 + 1] * 150;
  }
  const j2s = new Float64Array(nJ2B), j2e = new Float64Array(nJ2B);
  for (let b = 0; b < nJ2B; b++) {
    j2s[b] = base.j2Blocks[b].s + vec[offJ2B + b * 2] * 120;
    j2e[b] = base.j2Blocks[b].e + vec[offJ2B + b * 2 + 1] * 120;
  }

  let cp2F = -1, cp2V = 0, finF = -1, finV = 0, minY = 999;
  let maxZAfterCP2 = -999, minDistFin = 9999;

  for (let i = 0; i < SPAN; i++) {
    const f = START_FRAME + i;
    let dSteer = 0;
    if (f <= 15550) dSteer = sampleLinear(vec, 0, S3_KNOTS, f);
    else if (f >= 18350) dSteer = sampleLinear(vec, offS4, S4_KNOTS, f);

    const steer = Math.max(-1, Math.min(1, base.steer[i] + dSteer));
    accS += steer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }

    let up = !!base.up[i], down = !!base.down[i];
    if (f < 15100 && nS3B > 0) {
      // Check if f is inside any original or shifted S3 brake block
      let inOrig = false, inShift = false, shiftUp = false;
      for (let b = 0; b < nS3B; b++) {
        if (f >= base.s3Blocks[b].s && f < base.s3Blocks[b].e) inOrig = true;
        if (f >= s3s[b] && f < s3e[b]) { inShift = true; shiftUp = !!base.s3Blocks[b].up; }
      }
      if (inShift) { down = true; up = shiftUp; }
      else if (inOrig) { down = false; up = true; }
    } else if (f >= 15250 && f < 18400 && nJ2B > 0) {
      let inOrig = false, inShift = false, shiftUp = true;
      for (let b = 0; b < nJ2B; b++) {
        if (f >= base.j2Blocks[b].s && f < base.j2Blocks[b].e) inOrig = true;
        if (f >= j2s[b] && f < j2e[b]) { inShift = true; shiftUp = !!base.j2Blocks[b].up; }
      }
      if (inShift) { down = true; up = shiftUp; }
      else if (inOrig) { down = false; up = true; }
    }

    const c = { up, down, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    if (p.y < minY) minY = p.y;
    if (cp2F < 0 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
    if (s.nextCheckpointIndex >= 3) {
      if (p.z > maxZAfterCP2) maxZAfterCP2 = p.z;
      const dFin = Math.hypot(p.x - (-298), p.z - 281);
      if (dFin < minDistFin) minDistFin = dFin;
    }
    if (s.hasFinished) {
      finF = f + 1;
      finV = s.speedKmh;
      break;
    }
    if (p.y < 0.1 || (i > 500 && s.speedKmh < 35)) break;
  }

  let fitness = 1e6;
  if (finF > 0 && minY >= 0.22) {
    fitness = finF - finV * 0.001;
  } else if (cp2F > 0 && minY >= 0.22) {
    fitness = 24000 + minDistFin * 25.0 - maxZAfterCP2 * 2.0;
  } else {
    fitness = 100000 - maxZAfterCP2 * 50.0;
  }
  return { fitness, finF, finV, cp2F, cp2V, minY };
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

  const N_DIM = N_S3 + N_S4 + base.s3Blocks.length * 2 + base.j2Blocks.length * 2;
  const mean = new Float64Array(N_DIM); // vec=0 => 100% BIT-FOR-BIT EXACT SEED ON GEN 0!
  const baseRes = evalCandidate(sim0, car0, baseSnap, base, mean);

  console.log(`=== DIRECT END-TO-END S3+S4 1000Hz CMA-ES (${N_PROCS} procs) | N=${N_DIM} (S3=${N_S3}, S4=${N_S4}, S3blk=${base.s3Blocks.length}, J2blk=${base.j2Blocks.length}) | sigma0=${SIGMA0} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Base: fin=${(baseRes.finF/1000).toFixed(3)}s@${baseRes.finV.toFixed(1)} CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} minY=${baseRes.minY.toFixed(3)}`);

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

  function saveWR(vec, finF) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalCandidate(sim0, car0, baseSnap, base, vec, rec);
    const str = rec.serialize() + "\n";
    const tStr = (finF / 1000).toFixed(3);
    fs.writeFileSync(path.join(OUT_DIR, `e2e_${tStr}s.replay`), str);
    fs.writeFileSync(path.join(OUT_DIR, "best_e2e.replay"), str);
    // Also save directly to replays/ if beating current verified WR!
    const wrPath = path.join(REPO, `replays/summer1_wr_${tStr}s.replay`);
    fs.writeFileSync(wrPath, str);
    fs.writeFileSync(path.join(REPO, "replays/summer1_wr_latest.replay"), str);
  }

  const workers = [];
  await Promise.all(Array.from({ length: N_PROCS }, () => new Promise((resolve) => {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, MP_WORKER: "1" } });
    w.once("message", (m) => { if (m.type === "ready") resolve(); });
    workers.push(w);
  })));

  let bestFin = baseRes.finF > 0 ? baseRes.finF : 99999;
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
    let fins = 0;
    for (const o of order) {
      if (o.res.finF > 0 && o.res.minY >= 0.22) {
        fins++;
        if (o.res.finF < bestFin) {
          bestFin = o.res.finF;
          const r = o.res;
          console.log(`🏆🔥 [gen ${gen}] NEW E2E WR: ${(bestFin/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | S4=${((bestFin-r.cp2F)/1000).toFixed(3)}s | minY=${r.minY.toFixed(3)} | sigma=${sigma.toFixed(4)}`);
          saveWR(o.vec, bestFin);
          if (bestFin <= 21823) {
            console.log(`🎉🎉🎉 SUB-21.824s TAS WORLD RECORD BROKEN: ${(bestFin/1000).toFixed(3)}s!! 🎉🎉🎉`);
            for (const w of workers) w.send({ type: "stop" });
            process.exit(0);
          }
        }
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
    sigma = Math.max(0.002, Math.min(0.25, sigma * Math.exp((cs / damps) * (Math.sqrt(psNorm2) / chiN - 1))));

    if (gen % 25 === 0 || gen === MAX_GENS) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${MAX_GENS} | ${dt.toFixed(1)}s | ${((gen*LAMBDA)/dt).toFixed(0)}/s] fins=${fins}/${LAMBDA} | bestWR=${(bestFin/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
  console.log(`E2E S3+S4 DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestWR=${(bestFin/1000).toFixed(3)}s`);
}

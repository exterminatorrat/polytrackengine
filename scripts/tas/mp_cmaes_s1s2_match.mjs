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

// CLI: node scripts/tas/mp_cmaes_s1s2_match.mjs <seedReplay> <mode:res|smooth> <nProcs> <gens> <sigma0> [outTag]
// Optimizes S1+S2 (f = 0 .. x <= -100) to arrive MUCH EARLIER than 21.909s (f*=8619) while matching
// 21.909s's exact state S* at x=-100 (z*, vz*, v*), then splices 21.909s's 8619->Finish tail!
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const MODE = process.argv[3] || "res"; // "res" (bit-exact residual on seed) or "smooth" (pure 500Hz spline)
const N_PROCS = Number(process.argv[4] || 16);
const GENS = Number(process.argv[5] || 800);
const SIGMA0 = Number(process.argv[6] || 0.04);
const OUT_TAG = process.argv[7] || `s1s2_${MODE}`;
const OUT_DIR = path.join(REPO, "runs/cmaes_s1s2", OUT_TAG);

const TARGET_X = -100.0;
const K_STEER = 36;
const N = K_STEER + 2; // 36 steering knots (0..8650) + [tCoastShift, dCoastShift] around 3760-3997 bevel!
const SPAN_F = 8650;

function extractSeedData(seedT) {
  const baseSteer = new Int8Array(9200);
  const baseUp = new Uint8Array(9200);
  const baseDown = new Uint8Array(9200);
  for (let f = 0; f < 9200; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    baseSteer[f] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
    baseUp[f] = c.up ? 1 : 0;
    baseDown[f] = c.down ? 1 : 0;
  }
  const smoothKnots = new Array(K_STEER).fill(0);
  const seg = SPAN_F / K_STEER;
  for (let k = 0; k < K_STEER; k++) {
    const a = Math.floor(k * seg), b = Math.floor((k + 1) * seg);
    let sum = 0;
    for (let f = a; f < b; f++) sum += baseSteer[f];
    smoothKnots[k] = sum / Math.max(1, b - a);
  }
  return { baseSteer, baseUp, baseDown, smoothKnots };
}

function measureTargetState(sim, carId, seedT) {
  sim.resetCar(carId);
  let prevZ = 0;
  for (let f = 0; f < 9200; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    const { x, y, z } = s.position;
    if (x <= TARGET_X && y < 5) {
      return { f: f + 1, x, y, z, vz: (z - prevZ) * 1000, v: s.speedKmh };
    }
    prevZ = z;
  }
  throw new Error("Seed never reached TARGET_X");
}

function evalS1S2(sim, carId, seedData, target, xVec, recordRec = null) {
  sim.resetCar(carId);
  const { baseSteer, baseUp, baseDown } = seedData;
  let errS = 0, dir = 0;
  let minY = 999, prevZ = 0, bestX = 999;
  let cp0F = -1;
  let hitF = -1, hitZ = 0, hitVz = 0, hitV = 0;

  // Optional bevel coast window shift around 3760..3997
  const coastStart = 3760 + xVec[K_STEER] * 250;
  const coastEnd = 3997 + xVec[K_STEER + 1] * 250;
  const useCustomCoast = Math.abs(xVec[K_STEER]) > 1e-9 || Math.abs(xVec[K_STEER + 1]) > 1e-9;

  const maxF = target.f + 250;
  for (let f = 0; f < maxF; f++) {
    const pos = Math.min(K_STEER - 1, Math.max(0, (f / SPAN_F) * (K_STEER - 1)));
    const i0 = Math.floor(pos), i1 = Math.min(K_STEER - 1, i0 + 1), frac = pos - i0;
    const uVal = xVec[i0] * (1 - frac) + xVec[i1] * frac;

    if (MODE === "res") {
      const targetS = Math.max(-1, Math.min(1, baseSteer[f] + uVal));
      errS += targetS;
      if (errS >= 0.5) { dir = 1; errS -= 1.0; }
      else if (errS <= -0.5) { dir = -1; errS += 1.0; }
      else { dir = 0; }
    } else {
      if (f % 2 === 0) {
        errS += Math.max(-1, Math.min(1, uVal));
        if (errS >= 0.5) { dir = 1; errS -= 1.0; }
        else if (errS <= -0.5) { dir = -1; errS += 1.0; }
        else { dir = 0; }
      }
    }

    let up = true, down = false;
    if (MODE === "res" && !useCustomCoast) {
      up = baseUp[f] === 1;
      down = baseDown[f] === 1;
    } else if (f >= coastStart && f < coastEnd) {
      up = false; down = false;
    }

    const c = { up, down, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, maxF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (cp0F < 0 && x > 180 && z < 0) cp0F = f + 1;
    if (y < 10 && x < bestX) bestX = x;

    if (x <= TARGET_X && y < 5) {
      hitF = f + 1;
      hitZ = z;
      hitVz = (z - prevZ) * 1000;
      hitV = s.speedKmh;
      break;
    }
    prevZ = z;
  }

  let fitness;
  if (hitF > 0 && minY >= 0.22) {
    // Reward arriving EARLIER (hitF) & FASTER (hitV) while tightly matching (z*, vz*) for clean splice!
    const zErr = Math.abs(hitZ - target.z);
    const vzErr = Math.abs(hitVz - target.vz);
    const vBonus = (hitV - target.v) * 6.0;
    fitness = hitF - vBonus + zErr * 18.0 + vzErr * 4.0;
  } else {
    fitness = 25000 + (bestX < 999 ? bestX * 20.0 : 5000) + (cp0F < 0 ? 5000 : 0);
  }
  return { fitness, hitF, hitZ, hitVz, hitV, cp0F, minY };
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

if (process.env.CMA_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const seedData = extractSeedData(seedT);
  const target = measureTargetState(sim, carId, seedT);

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalS1S2(sim, carId, seedData, target, item.x),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const seedData = extractSeedData(seedT);
  const target = measureTargetState(sim0, car0, seedT);

  const mean = MODE === "res"
    ? new Array(N).fill(0)
    : [...seedData.smoothKnots, 0, 0];
  const baseRes = evalS1S2(sim0, car0, seedData, target, mean);

  const lambda = Math.max(N_PROCS * 3, 48);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const muEff = 1 / weights.reduce((a, w) => a + w * w, 0);

  const cc = (4 + muEff / N) / (N + 4 + 2 * muEff / N);
  const cs = (muEff + 2) / (N + muEff + 5);
  const c1 = 2 / ((N + 1.3) * (N + 1.3) + muEff);
  const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N + 2) * (N + 2) + muEff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  let sigma = SIGMA0;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== S1+S2 State-Matching CMA-ES (${MODE}, ${N_PROCS} procs) | N=${N} | Target x=-100 @ f*=${target.f} z*=${target.z.toFixed(2)} vz*=${target.vz.toFixed(1)} v*=${target.v.toFixed(1)} ===`);
  console.log(`  Baseline: hitF=${baseRes.hitF} z=${baseRes.hitZ.toFixed(2)} vz=${baseRes.hitVz.toFixed(1)} v=${baseRes.hitV.toFixed(1)} fit=${baseRes.fitness.toFixed(1)}`);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CMA_WORKER: "1", MP_WID: String(i + 1) },
    }));
  }

  function evalBatchParallel(pop) {
    return new Promise((resolve) => {
      const out = new Array(pop.length);
      let done = 0;
      const chunks = Array.from({ length: N_PROCS }, () => []);
      pop.forEach((x, idx) => chunks[idx % N_PROCS].push({ idx, x }));
      workers.forEach((w, wi) => {
        const onMsg = (m) => {
          w.off("message", onMsg);
          for (const item of m.results) out[item.idx] = item.res;
          if (++done === workers.length) resolve(out);
        };
        w.on("message", onMsg);
        w.send({ type: "eval", batch: chunks[wi] });
      });
    });
  }

  let bestFullWR = 21909;
  function saveAndTestSplice(xVec) {
    const rec = new ReplayRecorder();
    const v = evalS1S2(sim0, car0, seedData, target, xVec, rec);
    if (v.hitF <= 0 || v.minY < 0.22) return;
    // Save opener
    fs.writeFileSync(path.join(OUT_DIR, "best_s1s2.replay"), rec.serialize() + "\n");
    // Immediately test splicing seedT's suffix (target.f .. Finish) right onto hitF!
    const prefixT = ReplayRecorder.deserialize(rec.serialize());
    for (let dShift = -8; dShift <= 8; dShift += 2) {
      sim0.resetCar(car0);
      const fullRec = new ReplayRecorder();
      let minY = 999, fin = -1, finV = 0;
      for (let f = 0; f < bestFullWR + 40; f++) {
        const c = f < v.hitF
          ? ReplayRecorder.getControlsAtFrame(prefixT, f)
          : ReplayRecorder.getControlsAtFrame(seedT, target.f + (f - v.hitF) + dShift);
        const s = sim0.step(car0, c, 1);
        fullRec.recordFrame(c);
        if (s.position.y < minY) minY = s.position.y;
        if (s.position.y < 0.22) break;
        if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
      }
      if (fin > 0 && minY >= 0.22 && fin < bestFullWR) {
        bestFullWR = fin;
        const str = fullRec.serialize() + "\n";
        fs.writeFileSync(path.join(OUT_DIR, `spliced_wr_${(fin/1000).toFixed(3)}s.replay`), str);
        fs.writeFileSync(path.join(OUT_DIR, "best_full_wr.replay"), str);
        console.log(`🏆🏆🏆 INSTANT SPLICED FULL-LAP WR: ${(fin/1000).toFixed(3)}s @ ${finV.toFixed(1)} km/h (hitF=${v.hitF}, dShift=${dShift}, minY=${minY.toFixed(3)})!!`);
      }
    }
  }

  let bestFit = baseRes.fitness;
  let bestHit = baseRes.hitF > 0 ? baseRes.hitF : 99999;
  let bestX = mean.slice();
  const t0 = Date.now();

  for (let gen = 1; gen <= GENS; gen++) {
    const zs = [], ys = [], pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += B[i][j] * D[j] * z[j];
        y[i] = s;
      }
      const x = y.map((yi, i) => Math.max(-1.2, Math.min(1.2, mean[i] + sigma * yi)));
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);

    let hits = 0;
    for (const o of order) if (o.r.hitF > 0) hits++;

    const top = order[0];
    if (top.r.hitF > 0 && top.r.fitness < bestFit) {
      bestFit = top.r.fitness;
      bestX = pop[top.i].slice();
      if (top.r.hitF < bestHit) bestHit = top.r.hitF;
      console.log(`⚡ [gen ${gen}] NEW S1+S2: x=-100 @ ${(top.r.hitF/1000).toFixed(3)}s (${top.r.hitF - target.f}ms) | v=${top.r.hitV.toFixed(1)} | z=${top.r.hitZ.toFixed(2)} (err=${Math.abs(top.r.hitZ-target.z).toFixed(2)}) | vz=${top.r.hitVz.toFixed(1)} | fit=${bestFit.toFixed(1)}`);
      saveAndTestSplice(bestX);
    }

    if (hits === 0 && bestHit < 99999) {
      for (let i = 0; i < N; i++) mean[i] = 0.5 * mean[i] + 0.5 * bestX[i];
      sigma = Math.max(0.002, sigma * 0.78);
      if (gen % 20 === 0) {
        const dt = (Date.now() - t0) / 1000;
        console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] hits=0/${lambda} | bestHit=${bestHit} | bestWR=${(bestFullWR/1000).toFixed(3)}s | sigma=${sigma.toFixed(4)}`);
      }
      continue;
    }

    const kMu = hits >= 4 ? Math.min(mu, hits) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0);
    const zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1.2, Math.min(1.2, mean[i] + sigma * yMean[i]));

    const Bz = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let s = 0;
      for (let j = 0; j < N; j++) s += B[i][j] * zMean[j];
      Bz[i] = s;
    }
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) {
      ps[i] = (1 - cs) * ps[i] + Math.sqrt(cs * (2 - cs) * muEff) * Bz[i];
      psNorm2 += ps[i] * ps[i];
    }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let rankMu = 0;
        for (let m = 0; m < kMu; m++) {
          const idx = order[m].i;
          rankMu += (weights[m] / kwSum) * ys[idx][i] * ys[idx][j];
        }
        const val = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
        C[i][j] = C[j][i] = val;
      }
    }

    if (bestHit < 99999 && hits < lambda * 0.25) sigma *= 0.88;
    else sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.002, Math.min(0.22, sigma));

    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 20 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] hits=${hits}/${lambda} | bestHit=${bestHit} (${bestHit-target.f}ms) | bestWR=${(bestFullWR/1000).toFixed(3)}s | fit=${bestFit.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  const dt = (Date.now() - t0) / 1000;
  console.log(`S1+S2 STATE-MATCH DONE in ${dt.toFixed(1)}s | bestHit=${bestHit} | bestWR=${(bestFullWR/1000).toFixed(3)}s`);
  process.exit(0);
}

// Track-agnostic sigma-delta PWM optimiser (fixed-lap CMA-ES).
//
// Generalises scripts/tas/mp_cmaes_pwm.mjs: no hardcoded track, sector frames or
// Summer-1 coordinates. A window is parameterised as `knots` continuous control knots that
// are modulated into PolyTrack's binary key presses by a first-order sigma-delta modulator,
// so the search operates in analogue steering/throttle space at 1000 Hz.
//
//   node scripts/wr/optimize.mjs --track summer2 --seed replays/summer2_wr_17.786s.replay \
//        --knots 48 --quantum 8 --gens 400 --procs 8 --mode steer --out runs/summer2/opt/a
//
// Fitness is the global finish frame (with finish-speed and progress tie-breaks), and a
// candidate is only saved after it re-simulates from frame 0 as a complete, on-track lap
// that beats the seed.
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { verifyReplay } from "./gen_lap.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

const TRACK = argOf("track", "summer2");
const TRACK_PATH = path.join(ASSET_DIR, `tracks/official/${TRACK}.track`);
const SEED_PATH = argOf("seed", path.join(REPO, `replays/${TRACK}_wr_latest.replay`));
const START_FRAME = Number(argOf("from", 0));
const END_FRAME = Number(argOf("to", 0));
const N_PROCS = Number(argOf("procs", 8));
const GENS = Number(argOf("gens", 400));
const KNOTS = Number(argOf("knots", 48));
const PWM_Q = Number(argOf("quantum", 8));
const SIGMA0 = Number(argOf("sigma", 0.12));
const MODE = argOf("mode", "steer");
// steer | throttle | both; throttle-only keeps the seed's line exactly and searches pedals,
// which is the cheapest way to find braking that was left on the table.
const DIMS = MODE === "both" ? KNOTS * 2 : KNOTS;
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/opt/${Date.now()}`));

const floorYFor = (track) => track.bounds.min.y * 5 + 0.22;
let floorY = 0.22;

/** Seed's lane: how a knot vector is applied to the binary keys. */
function controlsFor(f, dt, endSpan, u, throttle, quantum, state, seedT = null) {
  // Past the optimised window the seed drives the rest of the lap, so a section search is
  // scored on the whole lap instead of on a truncated rollout.
  if (seedT && dt >= endSpan) return ReplayRecorder.getControlsAtFrame(seedT, f);
  if (u && f % quantum === 0) {
    const pos = Math.min(1, dt / Math.max(1, endSpan));
    const n = KNOTS;
    const at = pos * (n - 1);
    const i0 = Math.floor(at), i1 = Math.min(n - 1, i0 + 1), frac = at - i0;
    const steerVal = Math.max(-1, Math.min(1, u[i0] * (1 - frac) + u[i1] * frac));
    state.steerErr += steerVal;
    if (state.steerErr >= 0.5) { state.dir = 1; state.steerErr -= 1; }
    else if (state.steerErr <= -0.5) { state.dir = -1; state.steerErr += 1; }
    else state.dir = 0;
    if (throttle) {
      const thrVal = Math.max(-1, Math.min(1, throttle[i0] * (1 - frac) + throttle[i1] * frac));
      state.thrErr += thrVal;
      if (state.thrErr >= 0.5) { state.thr = 1; state.thrErr -= 1; }
      else if (state.thrErr <= -0.5) { state.thr = -1; state.thrErr += 1; }
      else state.thr = 0;
    }
  }
  // Without throttle knots the seed keeps its own pedal work, so steering-only searches do
  // not have to relearn every braking point.
  const seedCtrl = (!throttle || !u) && seedT ? ReplayRecorder.getControlsAtFrame(seedT, f) : null;
  const gas = throttle ? state.thr > 0 : seedCtrl ? seedCtrl.up : true;
  const brake = throttle ? state.thr < 0 : seedCtrl ? seedCtrl.down : false;
  // knot value > 0 means "steer right", matching the (right - left) extraction
  return { up: gas, down: brake, left: state.dir < 0, right: state.dir > 0, reset: false };
}

function evalCandidate(sim, carId, baseSnap, startF, endSpan, u, throttle, cutoffF, finishPos, recordRec = null, seedT = null) {
  sim.restore(baseSnap);
  const state = { steerErr: 0, dir: 0, thrErr: 0, thr: 0 };
  let finishF = -1, finV = 0, minY = Infinity, bestDist = Infinity;
  for (let f = startF; f < cutoffF; f++) {
    const c = controlsFor(f, f - startF, endSpan, u, throttle, PWM_Q, state, seedT);
    const s = sim.step(carId, c, 1);
    if (recordRec) recordRec.recordFrame(c);
    if (s.position.y < minY) minY = s.position.y;
    if (minY < floorY - 4) break;
    const d = Math.hypot(s.position.x - finishPos.x, s.position.y - finishPos.y, s.position.z - finishPos.z);
    if (d < bestDist) bestDist = d;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; break; }
  }
  const fitness = finishF > 0
    ? finishF - (finV - 300) * 0.02
    : 60000 + bestDist * 10;
  return { fitness, finishF, finV, minY, bestDist };
}

function extractKnots(toggles, aF, bF, n) {
  const u = new Array(n).fill(0);
  const thr = new Array(n).fill(0);
  const span = (bF - aF) / n;
  for (let k = 0; k < n; k++) {
    const a = Math.floor(aF + k * span), b = Math.floor(aF + (k + 1) * span);
    let sum = 0, tsum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      tsum += (c.up ? 1 : 0) - (c.down ? 1 : 0);
      cnt++;
    }
    u[k] = cnt ? sum / cnt : 0;
    thr[k] = cnt ? tsum / cnt : 0;
  }
  return { u, thr };
}

function jacobiEigen(A) {
  const n = A.length;
  const M = A.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => { const r = new Array(n).fill(0); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 40; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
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
    if (maxOff < 1e-10) break;
  }
  return { B: V, D: new Array(n).fill(0).map((_, i) => Math.sqrt(Math.max(1e-12, M[i][i]))) };
}

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------- worker mode
if (process.env.WR_OPT_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  floorY = floorYFor(track);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const finishPos = track.finishes[0];
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((item) => ({
        idx: item.idx,
        res: evalCandidate(sim, carId, baseSnap, START_FRAME, msg.endSpan, item.u, item.thr, msg.cutoffF, finishPos, null, seedT),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  floorY = floorYFor(track0);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  // ground truth for the seed: verified finish frame
  const seedCheck = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedCheck.finished) {
    console.error(`seed does not finish on ${TRACK}; nothing to optimise`);
    process.exit(1);
  }
  const seedFin = seedCheck.fin;
  const cutoff = END_FRAME || seedFin + 400;
  const endSpan = (END_FRAME || seedFin) - START_FRAME;
  const finishPos = track0.finishes[0];

  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const seedKnots = extractKnots(seedT, START_FRAME, START_FRAME + endSpan, KNOTS);
  const mean = MODE === "both" ? [...seedKnots.u, ...seedKnots.thr]
    : MODE === "throttle" ? [...seedKnots.thr]
    : [...seedKnots.u];
  const splitVec = (v) => MODE === "both" ? [v.slice(0, KNOTS), v.slice(KNOTS)]
    : MODE === "throttle" ? [null, v]
    : [v, null];

  const [u0, t0] = splitVec(mean);
  const baseRes = evalCandidate(sim0, car0, baseSnap, START_FRAME, endSpan, u0, t0, cutoff, finishPos, null, seedT);

  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log(JSON.stringify({
    event: "start", track: TRACK, seed: path.basename(SEED_PATH), seedFin, startFrame: START_FRAME,
    endFrame: END_FRAME || seedFin, knots: KNOTS, dims: DIMS, mode: MODE, quantum: PWM_Q,
    procs: N_PROCS, gens: GENS, baselineFinish: baseRes.finishF, out: path.relative(REPO, OUT_DIR),
  }));

  // ---------------------------------------------------------------- CMA-ES
  const N = DIMS;
  const lambda = Math.max(N_PROCS * 3, 32);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const muEff = 1 / weights.reduce((a, w) => a + w * w, 0);
  const cc = (4 + muEff / N) / (N + 4 + 2 * muEff / N);
  const cs = (muEff + 2) / (N + muEff + 5);
  const c1 = 2 / ((N + 1.3) ** 2 + muEff);
  const cmu = Math.min(1 - c1, 2 * (muEff - 2 + 1 / muEff) / ((N + 2) ** 2 + muEff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  let sigma = SIGMA0;
  const pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  const C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_OPT_WORKER: "1" } }));
  }

  const evalBatchParallel = (pop, cutoffF) => new Promise((resolve) => {
    const out = new Array(pop.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    pop.forEach((vec, idx) => {
      const [u, thr] = splitVec(vec);
      chunks[idx % N_PROCS].push({ idx, u, thr });
    });
    workers.forEach((w, wi) => {
      const onMsg = (m) => {
        w.off("message", onMsg);
        for (const item of m.results) out[item.idx] = item.res;
        if (++done === workers.length) resolve(out);
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi], cutoffF, endSpan });
    });
  });

  const saveIfBetter = (vec, res) => {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1);
      rec.recordFrame(c);
    }
    const [u, thr] = splitVec(vec);
    const freshSnap = sim0.snapshot();
    const v = evalCandidate(sim0, car0, freshSnap, START_FRAME, endSpan, u, thr, cutoff + 200, finishPos, rec, seedT);
    if (v.finishF <= 0) return null;
    const ver = verifyReplay(sim0, track0, {
      up: rec.toggles.up, right: rec.toggles.right, down: rec.toggles.down,
      left: rec.toggles.left, reset: rec.toggles.reset,
    }, { maxSec: 120 });
    if (!ver.finished || ver.fin >= seedFin) return null;
    const timeS = ver.fin / 1000;
    const file = path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`);
    fs.writeFileSync(file, rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY, knots: vec }));
    return { timeS, file };
  };

  let bestFin = baseRes.finishF > 0 ? baseRes.finishF : cutoff;
  let bestFit = baseRes.fitness;
  let bestTime = seedFin;

  for (let gen = 1; gen <= GENS; gen++) {
    const zs = [], ys = [], pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let acc = 0;
        for (let j = 0; j < N; j++) acc += B[i][j] * D[j] * z[j];
        y[i] = acc;
      }
      pop.push(y.map((yi, i) => Math.max(-1, Math.min(1, mean[i] + sigma * yi))));
      zs.push(z); ys.push(y);
    }

    const results = await evalBatchParallel(pop, bestFin + 80);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);
    const fins = order.filter((o) => o.r.finishF > 0).length;

    const top = order[0];
    if (top.r.finishF > 0 && top.r.finishF < bestFin) {
      bestFin = top.r.finishF;
      bestFit = top.r.fitness;
      const saved = saveIfBetter(pop[top.i], top.r);
      if (saved) bestTime = saved.timeS;
      console.log(JSON.stringify({
        event: "improve", gen, finishMs: top.r.finishF, speed: +top.r.finV.toFixed(1),
        sigma: +sigma.toFixed(4), verified: saved ? saved.timeS : null,
      }));
    } else if (top.r.fitness < bestFit) bestFit = top.r.fitness;

    const kMu = fins >= 3 ? Math.min(mu, fins) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0), zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1, Math.min(1, mean[i] + sigma * yMean[i]));

    const Bz = new Array(N).fill(0);
    for (let i = 0; i < N; i++) { let acc = 0; for (let j = 0; j < N; j++) acc += B[i][j] * D[j] * zMean[j]; Bz[i] = acc; }
    const csn = Math.sqrt(cs * (2 - cs) * muEff);
    for (let i = 0; i < N; i++) ps[i] = (1 - cs) * ps[i] + csn * Bz[i];
    const psNorm = Math.sqrt(ps.reduce((a, b) => a + b * b, 0));
    const hsig = psNorm / Math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    const ccn = Math.sqrt(cc * (2 - cc) * muEff);
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * ccn * yMean[i];

    const rankMu = new Array(N).fill(0);
    for (let m = 0; m < mu; m++) {
      const y = ys[order[m].i], w = weights[m];
      for (let i = 0; i < N; i++) rankMu[i] += w * y[i] * y[i];
    }
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        C[i][j] = (1 - c1 - cmu) * C[i][j] + c1 * (pc[i] * pc[j] + (1 - hsig) * cc * (2 - cc) * C[i][j]) + cmu * (i === j ? rankMu[i] : 0);
      }
    }
    ({ B, D } = jacobiEigen(C));
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    if (gen % 10 === 0) {
      console.log(JSON.stringify({ event: "gen", gen, bestFinish: bestFin, sigma: +sigma.toFixed(4), fins, verified: bestTime }));
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(JSON.stringify({ event: "done", track: TRACK, seedFin, bestFinish: bestFin, bestTime, out: path.relative(REPO, OUT_DIR) }));
}

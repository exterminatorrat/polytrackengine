// Racing-line optimiser: search the *line* instead of the inputs.
//
// Every input-nudging method plateaus on a human lap because a small edit compounds into a lost
// lap. This instead uses the human lap as a corridor and speed reference, and searches lateral
// offsets across it: wider entries, later apexes and curb use are exactly where lap time hides.
// A closed-loop pure-pursuit driver follows the shifted line at the reference speeds, so a
// candidate is always drivable and CMA-ES gets a smooth time gradient.
//
//   node scripts/wr/racingline.mjs --track summer2 --seed replays/summer2_wr_17.704s.replay \
//        --knots 32 --gens 300 --procs 8 --out runs/summer2/line/a
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { TrackRaycaster, applyInvQuat } from "../../sim/geometry.mjs";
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
const N_PROCS = Number(argOf("procs", 8));
const GENS = Number(argOf("gens", 300));
const KNOTS = Number(argOf("knots", 32));
const SPACING = Number(argOf("spacing", 2));
const MAX_OFFSET = Number(argOf("max-offset", 6));
const SIGMA0 = Number(argOf("sigma", 0.18));
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/line/${Date.now()}`));
const DIMS = KNOTS + 2;
const QUANTUM = Number(argOf("quantum", 4));

/** Reference spine from a human lap: geometry, normal, speed and lateral clearance per point. */
export function buildSpine(sim, track, toggles, raycaster) {
  const carId = sim.createCar(track);
  sim.resetCar(carId);
  const raw = [];
  let px = null, py = null, pz = null, arc = 0, lastArc = -Infinity;
  for (let f = 0; f < 60000; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    const p = s.position;
    if (px !== null) arc += Math.hypot(p.x - px, p.y - py, p.z - pz);
    if (arc - lastArc >= SPACING || raw.length === 0) {
      raw.push({ x: p.x, y: p.y, z: p.z, arc, speed: s.speedKmh / 3.6 });
      lastArc = arc;
    }
    px = p.x; py = p.y; pz = p.z;
    if (s.hasFinished) break;
  }
  const n = raw.length;
  for (let i = 0; i < n; i++) {
    const a = raw[Math.max(0, i - 2)], b = raw[Math.min(n - 1, i + 2)];
    const dx = b.x - a.x, dz = b.z - a.z;
    const len = Math.hypot(dx, dz) || 1;
    raw[i].tx = dx / len;
    raw[i].tz = dz / len;
    // right-hand normal in the XZ plane: forward (tx,tz) -> right (tz,-tx)
    raw[i].rx = dz / len;
    raw[i].rz = -dx / len;
  }
  for (let i = 0; i < n; i++) {
    const p = raw[i];
    const l = raycaster.raycast(p.x, p.y + 0.6, p.z, -p.rx, 0, -p.rz, 30);
    const r = raycaster.raycast(p.x, p.y + 0.6, p.z, p.rx, 0, p.rz, 30);
    p.clearL = l < 0 ? 12 : l;
    p.clearR = r < 0 ? 12 : r;
  }
  return raw;
}

/** Scene a knot vector into a polyline plus per-point speed targets. */
export function lineFor(spine, vec) {
  const n = spine.length;
  const offsets = vec.slice(0, KNOTS);
  const speedScale = Math.max(0.7, Math.min(1.45, 1 + vec[KNOTS] * 0.35));
  const lookScale = Math.max(0.6, Math.min(1.8, 1 + vec[KNOTS + 1] * 0.4));
  const pts = new Array(n);
  for (let i = 0; i < n; i++) {
    const at = (i / Math.max(1, n - 1)) * (KNOTS - 1);
    const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), fr = at - i0;
    const k = offsets[i0] * (1 - fr) + offsets[i1] * fr;
    const p = spine[i];
    const limL = Math.max(0, p.clearL - 1.6);
    const limR = Math.max(0, p.clearR - 1.6);
    const lim = Math.min(MAX_OFFSET, Math.max(0.2, Math.min(limL, limR)));
    const off = Math.max(-lim, Math.min(lim, k * lim));
    pts[i] = { x: p.x + p.rx * off, y: p.y, z: p.z + p.rz * off, v: p.speed * speedScale };
  }
  return { pts, lookScale };
}

/** Closed-loop pure-pursuit driver over a line with the reference speed profile. */
export function driveLine(sim, carId, line, opts = {}) {
  const pts = line.pts;
  const n = pts.length;
  const lookBase = (opts.lookBase ?? 9) * line.lookScale;
  const lookGain = (opts.lookGain ?? 0.30) * line.lookScale;
  const steerGain = opts.steerGain ?? 2.2;
  const brakeMargin = opts.brakeMargin ?? 1.04;
  const maxFrames = opts.maxFrames ?? 60000;
  const floorY = opts.floorY ?? 0.22;

  sim.resetCar(carId);
  let hint = 0, sErr = 0, dir = 0, s = null;
  let fin = -1, finV = 0, minY = Infinity, maxIdx = 0;
  const gates = [];
  const rec = opts.record ? new ReplayRecorder() : null;

  for (let f = 0; f < maxFrames; f++) {
    const x = s ? s.position.x : 0, y = s ? s.position.y : 0, z = s ? s.position.z : 0;
    const quat = s ? s.quaternion : { x: 0, y: 1, z: 0, w: 0 };
    const v = s ? s.speedKmh / 3.6 : 0;

    // local projection window
    const lo = Math.max(0, hint - 4);
    const hi = Math.min(n - 1, hint + Math.max(3, Math.ceil((v * 0.4) / SPACING) + 2));
    let best = hint, bd = Infinity;
    for (let i = lo; i <= hi; i++) {
      const dx = pts[i].x - x, dz = pts[i].z - z, dy = pts[i].y - y;
      const d = dx * dx + dz * dz + 0.25 * dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    hint = best;
    if (hint > maxIdx) maxIdx = hint;

    const look = lookBase + lookGain * v;
    const ti = Math.min(n - 1, hint + Math.max(1, Math.round(look / SPACING)));
    const tgt = pts[ti];
    const loc = applyInvQuat(tgt.x - x, tgt.y - y, tgt.z - z, quat);
    const heading = Math.atan2(loc[0], loc[2]);
    const u = Math.max(-1, Math.min(1, steerGain * heading));
    if (f % QUANTUM === 0) {
      sErr += u;
      if (sErr >= 0.5) { dir = 1; sErr -= 1; } else if (sErr <= -0.5) { dir = -1; sErr += 1; } else dir = 0;
    }

    const wheels = s ? s.wheelContact.filter(Boolean).length : 4;
    // Target the fastest reference speed just ahead: sampling only the current point deadlocks
    // at the start line, where the reference speed is zero and any throttle looks like overspeed.
    let vT = 0;
    for (let i = hint; i < Math.min(n, hint + 16); i++) if (pts[i].v > vT) vT = pts[i].v;
    const brake = wheels > 0 && v > vT * brakeMargin;
    const c = { up: !brake, down: brake, left: dir < 0, right: dir > 0, reset: false };
    if (rec) rec.recordFrame(c);
    s = sim.step(carId, c, 1);
    if (s.position.y < minY) minY = s.position.y;
    if (minY < floorY - 4 && f > 100) break;
    if (gates.length < 8 && s.hasFinished) { gates.push(f + 1); fin = f + 1; finV = s.speedKmh; break; }
    if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
  }
  return { fin, finV, minY, progressMeters: maxIdx * SPACING, totalMeters: (n - 1) * SPACING, recorder: rec };
}

// ---------------------------------------------------------------- worker
if (process.env.WR_LINE_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const raycaster = new TrackRaycaster(track, sim.partMetaById);
  const spine = buildSpine(sim, track, seedT, raycaster);
  const floorY = track.bounds.min.y * 5 + 0.22;

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((b) => {
        const line = lineFor(spine, b.vec);
        const r = driveLine(sim, carId, line, { floorY });
        const fitness = r.fin > 0
          ? r.fin - (r.finV - 300) * 0.02
          : 200000 + (r.totalMeters - r.progressMeters) * 10;
        return { idx: b.idx, res: { fitness, fin: r.fin, finV: r.finV, minY: r.minY, progress: r.progressMeters } };
      });
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else if (import.meta.url === `file://${process.argv[1]}`) {
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const raycaster0 = new TrackRaycaster(track0, sim0.partMetaById);
  const seedVer = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedVer.finished) {
    console.error("seed does not finish");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const spine0 = buildSpine(sim0, track0, seedT, raycaster0);
  const car0 = sim0.createCar(track0);
  const floorY = track0.bounds.min.y * 5 + 0.22;

  console.log(JSON.stringify({
    event: "start", track: TRACK, seed: path.basename(SEED_PATH), seedFin: seedVer.fin,
    spinePoints: spine0.length, spineMeters: Math.round(spine0[spine0.length - 1].arc),
    knots: KNOTS, dims: DIMS, gens: GENS, procs: N_PROCS, out: path.relative(REPO, OUT_DIR),
  }));

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_LINE_WORKER: "1" } }));

  const evalBatch = (vecs) => new Promise((resolve) => {
    const out = new Array(vecs.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    vecs.forEach((vec, idx) => chunks[idx % N_PROCS].push({ idx, vec }));
    workers.forEach((w, wi) => {
      const onMsg = (m) => {
        if (m.type !== "res") return;
        w.off("message", onMsg);
        for (const it of m.results) out[it.idx] = it.res;
        if (++done === workers.length) resolve(out);
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi] });
    });
  });

  const jacobiEigen = (A) => {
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
        const c = 1 / Math.sqrt(1 + t * t), sn = t * c;
        M[p][p] -= t * apq; M[q][q] += t * apq; M[p][q] = M[q][p] = 0;
        for (let k = 0; k < n; k++) {
          if (k !== p && k !== q) {
            const mkp = M[k][p], mkq = M[k][q];
            M[k][p] = M[p][k] = c * mkp - sn * mkq;
            M[k][q] = M[q][k] = sn * mkp + c * mkq;
          }
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - sn * vkq;
          V[k][q] = sn * vkp + c * vkq;
        }
      }
      if (maxOff < 1e-10) break;
    }
    return { B: V, D: new Array(n).fill(0).map((_, i) => Math.sqrt(Math.max(1e-12, M[i][i]))) };
  };
  const randn = () => {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  const N = DIMS;
  const lambda = Math.max(N_PROCS * 4, 32);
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

  const mean = new Array(N).fill(0);
  let sigma = SIGMA0;
  const pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const base = driveLine(sim0, car0, lineFor(spine0, mean), { floorY });
  console.log(JSON.stringify({ event: "baseline", finishMs: base.fin, speed: Math.round(base.finV), minY: +base.minY.toFixed(2), progress: Math.round(base.progressMeters), of: Math.round(base.totalMeters) }));

  let bestFitness = base.fin > 0 ? base.fin : 200000 + (base.totalMeters - base.progressMeters) * 10;
  let bestMs = base.fin;
  let bestVec = mean.slice();

  const save = (vec, res) => {
    const r = driveLine(sim0, car0, lineFor(spine0, vec), { floorY, record: true });
    if (r.fin <= 0 || !r.recorder) return null;
    const toggles = ReplayRecorder.deserialize(r.recorder.serialize());
    const ver = verifyReplay(sim0, track0, toggles, { maxSec: 120 });
    if (!ver.finished || ver.fin >= seedVer.fin) return null;
    const timeS = ver.fin / 1000;
    fs.writeFileSync(path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`), r.recorder.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), r.recorder.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY, vec, knots: KNOTS }));
    return { timeS, ver };
  };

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
      pop.push(y.map((yi, i) => Math.max(-1.5, Math.min(1.5, mean[i] + sigma * yi))));
      zs.push(z); ys.push(y);
    }
    const results = await evalBatch(pop);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);
    const fins = order.filter((o) => o.r.fin > 0).length;
    const top = order[0];

    if (top.r.fin > 0 && (bestMs <= 0 || top.r.fin < bestMs)) {
      bestMs = top.r.fin;
      bestFitness = top.r.fitness;
      bestVec = pop[top.i].slice();
      const saved = save(pop[top.i], top.r);
      console.log(JSON.stringify({ event: "improve", gen, finishMs: top.r.fin, speed: Math.round(top.r.finV), sigma: +sigma.toFixed(3), verified: saved ? saved.timeS : null, fins }));
    } else if (top.r.fitness < bestFitness) bestFitness = top.r.fitness;

    const kMu = fins >= 3 ? Math.min(mu, fins) : mu;
    let kw = 0;
    for (let m = 0; m < kMu; m++) kw += weights[m];
    const yMean = new Array(N).fill(0), zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kw;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1.5, Math.min(1.5, mean[i] + sigma * yMean[i]));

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
    if (gen % 10 === 0) console.log(JSON.stringify({ event: "gen", gen, bestMs, sigma: +sigma.toFixed(3), fins }));
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(JSON.stringify({ event: "done", track: TRACK, seedFin: seedVer.fin, bestMs, out: path.relative(REPO, OUT_DIR) }));
}

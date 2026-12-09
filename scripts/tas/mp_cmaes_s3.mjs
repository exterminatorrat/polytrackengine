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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.911s.replay");
const START_FRAME = Number(process.argv[3] || 10800);
const N_PROCS = Number(process.argv[4] || 10);
const GENS = Number(process.argv[5] || 500);
const KNOTS = Number(process.argv[6] || 24);
const PWM_Q = Number(process.argv[7] || 2);
const OUT_DIR = path.join(REPO, "runs/cmaes_s3");

function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractS4Tail(sim, carId, toggles) {
  sim.resetCar(carId);
  let lipF = -1, px = 0, py = 0, pz = 0;
  for (let f = 0; f < 22200; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (lipF === -1 && s.nextCheckpointIndex >= 3 && s.position.z >= -52.0) {
      lipF = f + 1; px = s.position.x; py = s.position.y; pz = s.position.z; break;
    }
  }
  let arc = 0, curM = -1;
  const tail = [];
  for (let f = lipF; f < 22200; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curM) { if (curM !== -1) tail.push({ dEnd: arc, mask: curM }); curM = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.hasFinished) { tail.push({ dEnd: arc + 250, mask: curM }); break; }
  }
  return tail;
}

// Vector x[0..KNOTS-1] = uS3 in [-1, 1], x[KNOTS] = (bStart-12472)/400, x[KNOTS+1] = (bDur-111)/100
function evalCmaS3(sim, carId, baseSnap, startF, x, s4Tail, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  const n = KNOTS;
  const bStart = Math.round(12472 + x[n] * 400);
  const bDur = Math.max(0, Math.round(111 + x[n + 1] * 100));
  const bEnd = bStart + bDur;
  const span = 15250 - startF;

  let err = 0, dir = 0, inS4 = false, ti = 0, arc = 0, px = 0, py = 0, pz = 0;
  let cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, finishF = -1, finV = 0, finZ = 0, minY = 999, minZLeft = 0;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (!inS4) {
      if (bDur > 0 && f >= bStart && f < bEnd) {
        c = { up: false, down: true, right: true, left: false, reset: false };
      } else {
        const dt = f - startF;
        if (dt % PWM_Q === 0) {
          const pos = Math.min(n - 1, Math.max(0, (dt / span) * (n - 1)));
          const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), frac = pos - i0;
          const val = Math.max(-1, Math.min(1, x[i0] * (1 - frac) + x[i1] * frac));
          err += val;
          if (err >= 0.5) { dir = 1; err -= 1.0; }
          else if (err <= -0.5) { dir = -1; err += 1.0; }
          else { dir = 0; }
        }
        c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
      }
    } else {
      while (ti < s4Tail.length - 1 && arc >= s4Tail[ti].dEnd) ti++;
      c = maskToCtrl(s4Tail[ti].mask);
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x: cx, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52) break;
    if (cx >= -210 && cx <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    if (!inS4 && cp2F > 0 && z >= -52.0) {
      inS4 = true; px = cx; py = y; pz = z; arc = 0;
    } else if (inS4) {
      arc += Math.hypot(cx - px, y - py, z - pz);
      px = cx; py = y; pz = z;
    }
    if (cp2F > 0 && launchF === -1 && z >= -25.0) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
    if (!inS4 && f > 15150 && cp2F === -1) break;
  }

  const effLaunch = launchF > 0 ? launchF - (launchV - 267.1) * 7.5 : 99999;
  const fitness = (finishF > 0 && minY >= 0.22)
    ? finishF - (finV - 305.0) * 0.02
    : (launchF > 0 ? 23000 + (effLaunch - 15500) : 35000);
  return { fitness, cp2F, cp2V, launchF, launchV, effLaunch, finishF, finV, finZ, minY, minZLeft, bStart, bDur };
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

if (process.env.CMAS3_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const s4Tail = extractS4Tail(sim, carId, seedT);
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalCmaS3(sim, carId, baseSnap, START_FRAME, item.x, s4Tail, msg.cutoffF),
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
  const s4Tail = extractS4Tail(sim0, car0, seedT);
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const N = KNOTS + 2;
  const mean = [...new Array(KNOTS).fill(1.0), 0.0, 0.0];
  const baseRes = evalCmaS3(sim0, car0, baseSnap, START_FRAME, mean, s4Tail, 22200);

  const lambda = Math.max(N_PROCS * 3, 40);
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

  let sigma = 0.08;
  let pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== Parallel CMA-ES S3 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | N=${N} | lambda=${lambda} | Q=${PWM_Q}ms ===`);
  console.log(`  Baseline: ${baseRes.finishF > 0 ? (baseRes.finishF/1000).toFixed(3)+"s @ "+baseRes.finV.toFixed(1) : "DNF"} | eff=${baseRes.effLaunch.toFixed(1)}`);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CMAS3_WORKER: "1", MP_WID: String(i + 1) },
    }));
  }

  function evalBatchParallel(pop, cutoffF) {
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
        w.send({ type: "eval", batch: chunks[wi], cutoffF });
      });
    });
  }

  function saveWR(x, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalCmaS3(sim0, car0, baseSnap, START_FRAME, x, s4Tail, 22250, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `cma3_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_cma3_wr.replay"), str);
      console.log(`  💾 SAVED CMA-ES S3 WR -> runs/cmaes_s3/cma3_${tag}.replay!!`);
    }
  }

  let bestFin = baseRes.finishF > 0 ? baseRes.finishF : 22200;
  let bestEff = baseRes.effLaunch;
  const t0 = Date.now();

  for (let gen = 1; gen <= GENS; gen++) {
    const zs = [], ys = [], pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let s = 0; for (let j = 0; j < N; j++) s += B[i][j] * D[j] * z[j]; y[i] = s;
      }
      const x = y.map((yi, i) => Math.max(-1.5, Math.min(1.5, mean[i] + sigma * yi)));
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop, bestFin + 80);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);
    let fins = 0;
    for (const o of order) if (o.r.finishF > 0) fins++;

    const top = order[0];
    if (top.r.finishF > 0 && top.r.finishF < bestFin) {
      bestFin = top.r.finishF;
      console.log(`🏆🏆🏆 [gen ${gen}] NEW CMA-ES S3 WR: ${(top.r.finishF/1000).toFixed(3)}s @ ${top.r.finV.toFixed(1)} | CP2=${(top.r.cp2F/1000).toFixed(3)}s@${top.r.cp2V.toFixed(1)} | launch=${(top.r.launchF/1000).toFixed(3)}s@${top.r.launchV.toFixed(1)} | leftZ=${top.r.minZLeft.toFixed(1)} | b=${top.r.bStart}+${top.r.bDur}ms`);
      saveWR(pop[top.i], `${(top.r.finishF/1000).toFixed(3)}s`);
    }
    if (top.r.effLaunch < bestEff) bestEff = top.r.effLaunch;

    const kMu = fins >= 3 ? Math.min(mu, fins) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0), zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-1.5, Math.min(1.5, mean[i] + sigma * yMean[i]));

    const Bz = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let s = 0; for (let j = 0; j < N; j++) s += B[i][j] * zMean[j]; Bz[i] = s;
    }
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) { ps[i] = (1 - cs) * ps[i] + Math.sqrt(cs * (2 - cs) * muEff) * Bz[i]; psNorm2 += ps[i] * ps[i]; }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (N + 1) ? 1 : 0;
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * Math.sqrt(cc * (2 - cc) * muEff) * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let rankMu = 0;
        for (let m = 0; m < kMu; m++) { const idx = order[m].i; rankMu += (weights[m] / kwSum) * ys[idx][i] * ys[idx][j]; }
        C[i][j] = C[j][i] = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
      }
    }
    if (fins < lambda * 0.25) sigma *= 0.88;
    else sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.002, Math.min(0.20, sigma));
    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${(bestFin/1000).toFixed(3)}s | bestEff=${bestEff.toFixed(1)} | sigma=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`CMA-ES S3 DONE | bestWR=${(bestFin/1000).toFixed(3)}s | bestEff=${bestEff.toFixed(1)}`);
  process.exit(0);
}

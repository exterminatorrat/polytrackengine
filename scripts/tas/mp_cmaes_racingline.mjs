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
const N_PROCS = Number(process.argv[3] || 10);
const GENS = Number(process.argv[4] || 400);
const KNOTS = Number(process.argv[5] || 28);
const OUT_DIR = path.join(REPO, "runs/cmaes_racingline");

// Build a smooth arc-length-sampled 3D reference spine (every 2.0m) from seed replay
// plus exact horizontal right-normal (nx, nz) and brake/air flags!
function buildReferenceSpine(sim, carId, toggles) {
  sim.resetCar(carId);
  const pts = [];
  let accDist = 0, px = 0, py = 0, pz = 0, first = true;
  for (let f = 0; f < 22500; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const s = sim.step(carId, c, 1);
    const { x, y, z } = s.position;
    if (first) {
      px = x; py = y; pz = z; first = false;
      pts.push({ s: 0, x, y, z, up: c.up, down: c.down, left: c.left, right: c.right, f });
    } else {
      const d = Math.hypot(x - px, y - py, z - pz);
      accDist += d;
      if (accDist - pts[pts.length - 1].s >= 2.0 || s.hasFinished) {
        pts.push({ s: accDist, x, y, z, up: c.up, down: c.down, left: c.left, right: c.right, f });
      }
      px = x; py = y; pz = z;
    }
    if (s.hasFinished) break;
  }
  // Compute smooth horizontal unit tangent (tx, tz) and right-normal (nx, nz)
  for (let i = 0; i < pts.length; i++) {
    const a = pts[Math.max(0, i - 2)];
    const b = pts[Math.min(pts.length - 1, i + 2)];
    const dx = b.x - a.x, dz = b.z - a.z;
    const len = Math.hypot(dx, dz) || 1;
    pts[i].tx = dx / len;
    pts[i].tz = dz / len;
    // Right-hand perpendicular in XZ plane (if forward is +Z -> tx=0,tz=1 -> right is -X; verify: cross((tx,0,tz), (0,1,0)) = (-tz, 0, tx))
    pts[i].rx = -dz / len;
    pts[i].rz = dx / len;
  }
  return pts;
}

function sampleOffset(offsets, frac01) {
  const n = offsets.length;
  const pos = Math.min(n - 1, Math.max(0, frac01 * (n - 1)));
  const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), t = pos - i0;
  return offsets[i0] * (1 - t) + offsets[i1] * t;
}

// Closed-Loop Pure-Pursuit Geometric Racing-Line Controller (1000Hz Sigma-Delta PWM!)
// Vector x[0..KNOTS-1]: lateral offset in meters (-6..+6m: negative=left wall, positive=right wall!)
// x[KNOTS]: lookahead gain (default 1.0 -> 14m..22m)
// x[KNOTS+1]: steering gain (default 1.0)
function evalRacingLine(sim, carId, baseSnap, spine, seedT, vec, cutoffF = 22300, recordRec = null) {
  sim.restore(baseSnap);
  const offsets = vec.slice(0, KNOTS);
  const lookScale = Math.max(0.5, Math.min(2.0, 1.0 + vec[KNOTS] * 0.4));
  const steerGain = Math.max(0.4, Math.min(3.5, 1.8 + vec[KNOTS + 1] * 0.8));

  const nPts = spine.length;
  const totalS = spine[nPts - 1].s;
  let hint = 0, err = 0, dir = 0;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, maxProg = 0, cp0F = -1, cp1F = -1, cp2F = -1, minZLeft = 0;

  for (let f = 0; f < cutoffF; f++) {
    // Get current car position from last step (at f=0, start at spine[0])
    const curPt = spine[hint];
    const progressFrac = curPt.s / totalS;

    // For Jump-1 air (CP0 bevel drop: s in [165..270]) and Jump-2 air (s in [890..1080]),
    // blend or use clean pitch control; everywhere on ground use pure-pursuit Sigma-Delta PWM!
    let c;
    if (curPt.s >= 148 && curPt.s <= 265) {
      // CP0 bevel & downward ramp drop: use spine's exact bevel/pitch controls (preserving clean ramp landing)
      c = { up: curPt.up, down: curPt.down, left: curPt.left, right: curPt.right, reset: false };
    } else if (curPt.s >= 895 && curPt.s <= 1075) {
      // Jump-2 mid-air flight: preserve clean pitch attitude
      c = { up: curPt.up, down: curPt.down, left: curPt.left, right: curPt.right, reset: false };
    } else {
      // Closed-Loop Geometric Pure-Pursuit -> 500Hz Sigma-Delta PWM!
      // Look ahead proportional to progress
      const lookSteps = Math.max(4, Math.round(7 * lookScale));
      const tIdx = Math.min(nPts - 1, hint + lookSteps);
      const tp = spine[tIdx];
      const lat = sampleOffset(offsets, tp.s / totalS);
      const tx = tp.x + tp.rx * lat;
      const tz = tp.z + tp.rz * lat;

      // Compute heading error using last known car state
      if (f === 0 || !evalRacingLine._lastS) {
        c = { up: true, down: false, right: false, left: false, reset: false };
      } else {
        const st = evalRacingLine._lastS;
        const q = st.quaternion;
        const fx = 2 * (q.x * q.z + q.w * q.y);
        const fz = 1 - 2 * (q.x * q.x + q.y * q.y);
        const dx = tx - st.position.x;
        const dz = tz - st.position.z;
        const dLen = Math.hypot(dx, dz) || 1;
        // Cross product in XZ plane: sin(angleError) = fx * (dz/dLen) - fz * (dx/dLen)
        // Positive => target is to the RIGHT (or LEFT — let's check sign: fwd=(0,1), target=(-1,0) -> fx*0 - 1*(-1) = +1)
        // Wait: in PolyTrack, car right vector is (-fz, fx) or (fz, -fx)?
        // Cross(fwd, toTarget).y = fz * dx - fx * dz
        const rx = -fz, rz = fx; // left/right check: right turn decreases yaw in right-handed Y-up -> right = (-fz, fx)
        const latSin = (rx * dx + rz * dz) / dLen;
        const steerCmd = Math.max(-1, Math.min(1, latSin * steerGain));

        if (f % 2 === 0) {
          err += steerCmd;
          if (err >= 0.5) { dir = 1; err -= 1.0; }
          else if (err <= -0.5) { dir = -1; err += 1.0; }
          else { dir = 0; }
        }
        // Preserve brief braking only right at pre-CP1 U-turn entry (s in [490..540]) if spine brakes
        const needBrake = (curPt.s >= 490 && curPt.s <= 545 && curPt.down);
        c = { up: !needBrake || curPt.up, down: needBrake, right: dir === 1, left: dir === -1, reset: false };
      }
    }

    const s = sim.step(carId, c, 1, cutoffF);
    evalRacingLine._lastS = s;
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 64.0) break;

    // Advance nearest spine point
    const hi = Math.min(nPts - 1, hint + 25);
    const lo = Math.max(0, hint - 4);
    let bestI = hint, bestD2 = 1e9;
    for (let i = lo; i <= hi; i++) {
      const sp = spine[i];
      const d2 = (sp.x - x) ** 2 + (sp.y - y) ** 2 + (sp.z - z) ** 2;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    hint = bestI;
    if (spine[hint].s > maxProg) maxProg = spine[hint].s;

    if (x >= -210 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) cp0F = f + 1;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) cp2F = f + 1;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  evalRacingLine._lastS = null;

  const fitness = (finishF > 0 && minY >= 0.22)
    ? finishF - (finV - 300.0) * 0.02
    : 35000 - maxProg * 10.0;
  return { fitness, finishF, finV, finZ, minY, maxProg, cp0F, cp1F, cp2F, minZLeft };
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

if (process.env.RL_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const spine = buildReferenceSpine(sim, carId, seedT);

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalRacingLine(sim, carId, baseSnap, spine, seedT, item.x, msg.cutoffF),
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
  const baseSnap = sim0.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const spine = buildReferenceSpine(sim0, car0, seedT);

  const N = KNOTS + 2;
  const mean = new Array(N).fill(0);
  const baseRes = evalRacingLine(sim0, car0, baseSnap, spine, seedT, mean, 22500);

  console.log(`=== Closed-Loop Geometric Racing-Line + Parallel CMA-ES (${N_PROCS} OS procs) | K=${KNOTS} offsets | Spine=${spine.length} pts ===`);
  console.log(`  Zero-Offset Baseline: ${baseRes.finishF > 0 ? (baseRes.finishF/1000).toFixed(3)+"s @ "+baseRes.finV.toFixed(1) : "DNF (prog="+baseRes.maxProg.toFixed(0)+"m / "+spine[spine.length-1].s.toFixed(0)+"m)"} | CP0=${baseRes.cp0F} CP1=${baseRes.cp1F} CP2=${baseRes.cp2F}`);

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

  let sigma = 0.8;
  let pc = new Array(N).fill(0), ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, RL_WORKER: "1", MP_WID: String(i + 1) },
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
    const v = evalRacingLine(sim0, car0, baseSnap, spine, seedT, x, 22500, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `rl_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_rl_wr.replay"), str);
      console.log(`  💾 SAVED CLOSED-LOOP RACING-LINE WR -> runs/cmaes_racingline/rl_${tag}.replay!!`);
    }
  }

  let bestFin = baseRes.finishF > 0 ? baseRes.finishF : 22500;
  let bestProg = baseRes.maxProg;
  const t0 = Date.now();

  for (let gen = 1; gen <= GENS; gen++) {
    const zs = [], ys = [], pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let s = 0; for (let j = 0; j < N; j++) s += B[i][j] * D[j] * z[j]; y[i] = s;
      }
      const x = y.map((yi, i) => Math.max(-7.0, Math.min(7.0, mean[i] + sigma * yi)));
      zs.push(z); ys.push(y); pop.push(x);
    }

    const results = await evalBatchParallel(pop, bestFin + 200);
    const order = results.map((r, i) => ({ i, r })).sort((a, b) => a.r.fitness - b.r.fitness);
    let fins = 0;
    for (const o of order) if (o.r.finishF > 0) fins++;

    const top = order[0];
    if (top.r.maxProg > bestProg) bestProg = top.r.maxProg;
    if (top.r.finishF > 0 && top.r.finishF < bestFin) {
      bestFin = top.r.finishF;
      console.log(`🏆🏆🏆 [gen ${gen}] NEW CLOSED-LOOP WR: ${(top.r.finishF/1000).toFixed(3)}s @ ${top.r.finV.toFixed(1)} | CP0=${(top.r.cp0F/1000).toFixed(3)} CP1=${(top.r.cp1F/1000).toFixed(3)} CP2=${(top.r.cp2F/1000).toFixed(3)} | leftZ=${top.r.minZLeft.toFixed(1)} | finZ=${top.r.finZ.toFixed(1)}`);
      saveWR(pop[top.i], `${(top.r.finishF/1000).toFixed(3)}s`);
    }

    const kMu = fins >= 3 ? Math.min(mu, fins) : mu;
    let kwSum = 0;
    for (let m = 0; m < kMu; m++) kwSum += weights[m];
    const yMean = new Array(N).fill(0), zMean = new Array(N).fill(0);
    for (let m = 0; m < kMu; m++) {
      const idx = order[m].i, w = weights[m] / kwSum;
      for (let i = 0; i < N; i++) { yMean[i] += w * ys[idx][i]; zMean[i] += w * zs[idx][i]; }
    }
    for (let i = 0; i < N; i++) mean[i] = Math.max(-7.0, Math.min(7.0, mean[i] + sigma * yMean[i]));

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
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    sigma = Math.max(0.02, Math.min(2.0, sigma));
    if (gen % 4 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 20 === 0) {
      const dt = (Date.now() - t0) / 1000;
      console.log(`[gen ${gen}/${GENS} | ${dt.toFixed(1)}s | ${(gen*lambda/dt).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${bestFin < 22500 ? (bestFin/1000).toFixed(3)+"s" : "DNF (prog="+bestProg.toFixed(0)+"m)"} | sigma=${sigma.toFixed(3)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`CLOSED-LOOP RACING-LINE CMA-ES DONE | bestWR=${bestFin < 22500 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
  process.exit(0);
}

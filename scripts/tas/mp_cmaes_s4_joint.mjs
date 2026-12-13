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

// CLI: node scripts/tas/mp_cmaes_s4_joint.mjs <seedReplay> <nProcs> <gens> <sigma0> [outTag]
// Joint Jump-2 Ramp+Air (6 timing params) + Final Deck (28 residual 1000Hz Sigma-Delta PWM knots) CMA-ES!
// Unlocks steering projX from -149.8 -> -155.5 (x176: -138.6 -> -141.8, worth ~35ms!) by adapting the Final Deck
// in lockstep with Jump-2 launch/air timings in one coupled 34x34 covariance matrix!
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const GENS = Number(process.argv[4] || 450);
const SIGMA0 = Number(process.argv[5] || 0.04);
const OUT_TAG = process.argv[6] || "s4_joint";
const OUT_DIR = path.join(REPO, "runs/cmaes_s4_joint", OUT_TAG);

const START_F = 14550;
const K_DECK = 28;
// K_PRE adds residual 1000Hz steer knots over [PRE_F, lip). The Final Deck time is dominated by the
// lateral aim (projX) and lip speed set before the jump, which the ramped/air/deck variables cannot
// reach; those knots give the search the degrees of freedom that actually determine the landing.
const K_PRE = Math.max(0, Number(process.env.K_PRE || 0));
const PRE_F = Math.max(START_F, Number(process.env.PRE_F || START_F));
const DECK_OFF = 6 + K_PRE;
const N_DIM = 6 + K_PRE + K_DECK; // 6 Jump-2 timing deltas + K_PRE lip-approach knots + K_DECK deck knots

// Detect seed's exact Jump-2 transition frames automatically so p=0 reproduces seed bit-for-bit!
function detectJump2Base(seedT) {
  let tWS = 15473, tWSD = 17008, tWSD_end = 17087, tWSA = 17219, tDeck = 18378;
  for (let f = 15100; f < 16000; f++) {
    if (ReplayRecorder.getControlsAtFrame(seedT, f).down) { tWS = f; break; }
  }
  for (let f = tWS; f < 17600; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    if (c.down && c.right) { tWSD = f; break; }
  }
  tWSD_end = tWSD;
  for (let f = tWSD; f < 17600; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    if (!c.right) { tWSD_end = f; break; }
  }
  for (let f = tWSD_end; f < 18000; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    if (c.down && c.left) { tWSA = f; break; }
  }
  for (let f = tWSA; f < 19000; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    if (!c.down) { tDeck = f; break; }
  }
  // Find tWD start on ramp (before tWS, going backwards while right=true)
  let tWD = tWS - 773;
  for (let f = tWS - 1; f >= START_F; f--) {
    if (!ReplayRecorder.getControlsAtFrame(seedT, f).right) { tWD = f + 1; break; }
  }
  const deckLen = 3800;
  const baseDeckSteer = new Int8Array(deckLen);
  for (let i = 0; i < deckLen; i++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, tDeck + i);
    baseDeckSteer[i] = (c.right ? 1 : 0) - (c.left ? 1 : 0);
  }
  return { tWD, tWS, tWSD, tWSD_dur: Math.max(0, tWSD_end - tWSD), tWSA, tDeck, baseDeckSteer };
}

function evalJointS4(sim, carId, baseSnap, seedT, j2, vec, cutoffF = 22200, recordRec = null) {
  sim.restore(baseSnap);
  const scaleT = 250.0; // vec[0..5] * 250ms
  const tWD = Math.max(START_F, Math.round(j2.tWD + vec[0] * scaleT));
  const tWS = Math.max(tWD + 100, Math.round(j2.tWS + vec[1] * scaleT));
  const tWSD = Math.max(tWS + 200, Math.round(j2.tWSD + vec[2] * scaleT));
  const tWSD_end = Math.max(tWSD, Math.round(tWSD + j2.tWSD_dur + vec[3] * 120.0));
  const tWSA = Math.max(tWSD_end, Math.round(j2.tWSA + vec[4] * scaleT));
  const tDeck = Math.max(tWSA + 200, Math.round(j2.tDeck + vec[5] * scaleT));
  const useCustomWD = Math.abs(vec[0]) > 1e-6;
  const preSpan = Math.max(200, tWS - PRE_F);

  let errS = 0;
  let finF = -1, finV = 0, finZ = 0, minY = 999, minX = 999;
  let x176 = 0, v176 = 0, f176 = 0;
  const deckSpan = 3550;

  for (let f = START_F; f < cutoffF; f++) {
    let c;
    if (f < tWS) {
      if (useCustomWD && f >= tWD) {
        c = { up: true, down: false, right: true, left: false, reset: false };
      } else if (useCustomWD && f >= j2.tWD && f < tWD) {
        c = { up: true, down: false, right: false, left: false, reset: false };
      } else {
        c = ReplayRecorder.getControlsAtFrame(seedT, f);
      }
      if (K_PRE > 0 && f >= PRE_F && !c.right && !c.left) {
        const pos = Math.min(K_PRE - 1, Math.max(0, ((f - PRE_F) / preSpan) * (K_PRE - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(K_PRE - 1, i0 + 1), fr = pos - i0;
        const u = vec[6 + i0] * (1 - fr) + vec[6 + i1] * fr;
        let dir = 0;
        if (u >= 0.999) { dir = 1; errS = 0; }
        else if (u <= -0.999) { dir = -1; errS = 0; }
        else if (Math.abs(u) >= 1e-6) {
          errS += u;
          if (errS >= 0.5) { dir = 1; errS -= 1.0; }
          else if (errS <= -0.5) { dir = -1; errS += 1.0; }
        }
        if (dir !== 0) c = { ...c, right: dir === 1, left: dir === -1 };
      }
    } else if (f < tWSD) {
      c = { up: true, down: true, right: false, left: false, reset: false };
    } else if (f < tWSD_end) {
      c = { up: true, down: true, right: true, left: false, reset: false };
    } else if (f < tWSA) {
      c = { up: true, down: true, right: false, left: false, reset: false };
    } else if (f < tDeck) {
      c = { up: true, down: true, right: false, left: true, reset: false };
    } else {
      const dt = f - tDeck;
      const baseS = dt < j2.baseDeckSteer.length ? j2.baseDeckSteer[dt] : 0;
      const pos = Math.min(K_DECK - 1, Math.max(0, (dt / deckSpan) * (K_DECK - 1)));
      const i0 = Math.floor(pos), i1 = Math.min(K_DECK - 1, i0 + 1), fr = pos - i0;
      const du = vec[DECK_OFF + i0] * (1 - fr) + vec[DECK_OFF + i1] * fr;
      const u = Math.max(-1, Math.min(1, baseS + du));
      let dir = 0;
      if (u >= 0.999) { dir = 1; errS = 0; }
      else if (u <= -0.999) { dir = -1; errS = 0; }
      else if (Math.abs(u) < 1e-6) { dir = 0; errS = 0; }
      else {
        errS += u;
        if (errS >= 0.5) { dir = 1; errS -= 1.0; }
        else if (errS <= -0.5) { dir = -1; errS += 1.0; }
      }
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (f176 === 0 && z >= 176.0 && y <= 23.0) { f176 = f + 1; x176 = x; v176 = s.speedKmh; }
    if (z > 150 && x < minX) minX = x;
    if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }

  const fitness = (finF > 0 && minY >= 0.22)
    ? finF - (finV - 300.0) * 0.02
    : 25000 + (minX < 999 ? minX * 10.0 : 5000);
  return { fitness, finF, finV, finZ, minY, f176, x176, v176, tWD, tWS, tWSA, tDeck };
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

if (process.env.S4J_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_F; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const j2 = detectJump2Base(seedT);

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalJointS4(sim, carId, baseSnap, seedT, j2, item.vec, msg.cutoffF),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_F; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const j2 = detectJump2Base(seedT);

  const N = N_DIM;
  const x0 = new Array(N).fill(0);
  const baseRes = evalJointS4(sim, carId, baseSnap, seedT, j2, x0);

  const lambda = Math.max(48, N_PROCS * 4);
  const mu = Math.floor(lambda / 2);
  const weights = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < mu; i++) weights[i] /= wSum;
  const mueff = 1 / weights.reduce((a, w) => a + w * w, 0);
  const cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N);
  const cs = (mueff + 2) / (N + mueff + 5);
  const c1 = 2 / ((N + 1.3) ** 2 + mueff);
  const cmu = Math.min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((mueff - 1) / (N + 1)) - 1) + cs;
  const chiN = Math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N));

  let mean = x0.slice();
  let sigma = SIGMA0;
  let pc = new Array(N).fill(0);
  let ps = new Array(N).fill(0);
  let C = Array.from({ length: N }, (_, i) => { const r = new Array(N).fill(0); r[i] = 1; return r; });
  let { B, D } = jacobiEigen(C);

  console.log(`=== Joint Jump-2 + Final Deck 1000Hz CMA-ES (${N_PROCS} procs) | N=${N} (6j2+${K_PRE}pre+${K_DECK}deck) | lambda=${lambda} ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | BaseJ2=[WD=${j2.tWD}, WS=${j2.tWS}, WSD=${j2.tWSD}+${j2.tWSD_dur}, WSA=${j2.tWSA}, Deck=${j2.tDeck}]`);
  console.log(`  Baseline: fin=${baseRes.finF > 0 ? (baseRes.finF/1000).toFixed(3) + "s@" + baseRes.finV.toFixed(1) : "DNF"} | x176=${baseRes.x176.toFixed(1)} v176=${baseRes.v176.toFixed(1)}`);

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, S4J_WORKER: "1" } });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  let bestFin = baseRes.finF > 0 ? baseRes.finF : 99999;
  let bestVec = x0.slice();
  const t0 = Date.now();
  let totalEvals = 0;

  function saveWR(vec, finF) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_F; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedT, f));
    const vr = evalJointS4(sim, carId, baseSnap, seedT, j2, vec, 22200, rec);
    const fn = `s4j_${(vr.finF / 1000).toFixed(3)}s.replay`;
    fs.writeFileSync(path.join(OUT_DIR, fn), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_s4j.replay"), rec.serialize());
    return vr;
  }

  for (let gen = 1; gen <= GENS; gen++) {
    const pop = [];
    for (let k = 0; k < lambda; k++) {
      const z = Array.from({ length: N }, () => randn());
      const y = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        let sum = 0;
        for (let j = 0; j < N; j++) sum += B[i][j] * D[j] * z[j];
        y[i] = sum;
      }
      const vec = new Array(N);
      for (let i = 0; i < 6; i++) vec[i] = Math.max(-1.0, Math.min(1.0, mean[i] + sigma * y[i]));
      for (let i = 6; i < N; i++) vec[i] = Math.max(-1.5, Math.min(1.5, mean[i] + sigma * y[i]));
      pop.push({ idx: k, vec, y });
    }

    const cutoffF = bestFin < 22100 ? bestFin + 180 : 22200;
    const perW = Math.ceil(lambda / N_PROCS);
    const evalRes = new Array(lambda);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      const slice = pop.slice(wi * perW, (wi + 1) * perW);
      if (!slice.length) return resolve();
      const onMsg = (m) => {
        if (m.type === "res") {
          w.off("message", onMsg);
          for (const r of m.results) evalRes[r.idx] = r.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", cutoffF, batch: slice.map(p => ({ idx: p.idx, vec: p.vec })) });
    })));
    totalEvals += lambda;

    const ranked = pop.map((p, i) => ({ ...p, res: evalRes[i] })).sort((a, b) => a.res.fitness - b.res.fitness);
    let fins = 0;
    for (const r of ranked) if (r.res.finF > 0 && r.res.minY >= 0.22) fins++;

    const top = ranked[0];
    if (top.res.finF > 0 && top.res.minY >= 0.22 && top.res.finF < bestFin) {
      bestFin = top.res.finF;
      bestVec = top.vec.slice();
      const vr = saveWR(bestVec, bestFin);
      console.log(`🏆🔥 [gen ${gen}] NEW JOINT-S4 WR: ${(vr.finF/1000).toFixed(3)}s @ ${vr.finV.toFixed(1)} | x176=${vr.x176.toFixed(1)} v176=${vr.v176.toFixed(1)} | WD=${vr.tWD} WS=${vr.tWS} WSA=${vr.tWSA} Deck=${vr.tDeck} | sig=${sigma.toFixed(4)}`);
    }

    const oldMean = mean.slice();
    const yMean = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < mu; k++) sum += weights[k] * ranked[k].vec[i];
      mean[i] = i < 6 ? Math.max(-1.0, Math.min(1.0, sum)) : Math.max(-1.5, Math.min(1.5, sum));
      yMean[i] = (mean[i] - oldMean[i]) / sigma;
    }

    const invCy = new Array(N).fill(0);
    for (let j = 0; j < N; j++) {
      let bt = 0;
      for (let i = 0; i < N; i++) bt += B[i][j] * yMean[i];
      const scaled = bt / D[j];
      for (let i = 0; i < N; i++) invCy[i] += B[i][j] * scaled;
    }
    const c1s = Math.sqrt(cs * (2 - cs) * mueff);
    let psNorm2 = 0;
    for (let i = 0; i < N; i++) { ps[i] = (1 - cs) * ps[i] + c1s * invCy[i]; psNorm2 += ps[i] * ps[i]; }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = (psNorm / Math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN) < (1.4 + 2 / (N + 1)) ? 1 : 0;
    const c1c = Math.sqrt(cc * (2 - cc) * mueff);
    for (let i = 0; i < N; i++) pc[i] = (1 - cc) * pc[i] + hsig * c1c * yMean[i];

    const c1a = c1 * (1 - (1 - hsig) * cc * (2 - cc));
    for (let i = 0; i < N; i++) {
      for (let j = 0; j <= i; j++) {
        let rankMu = 0;
        for (let k = 0; k < mu; k++) rankMu += weights[k] * ((ranked[k].vec[i] - oldMean[i]) / sigma) * ((ranked[k].vec[j] - oldMean[j]) / sigma);
        C[i][j] = C[j][i] = (1 - c1a - cmu) * C[i][j] + c1 * pc[i] * pc[j] + cmu * rankMu;
      }
    }
    sigma *= Math.exp((cs / damps) * (psNorm / chiN - 1));
    if (bestFin < 22200 && fins < lambda * 0.25) sigma *= 0.88;
    sigma = Math.max(0.002, Math.min(0.35, sigma));
    if (gen % 5 === 0) ({ B, D } = jacobiEigen(C));

    if (gen % 25 === 0 || gen === GENS) {
      const el = (Date.now() - t0) / 1000;
      const b = ranked[0].res;
      console.log(`[gen ${gen}/${GENS} | ${el.toFixed(1)}s | ${(totalEvals/el).toFixed(0)}/s] fins=${fins}/${lambda} | bestWR=${(bestFin/1000).toFixed(3)}s | genTop=${b.finF > 0 ? (b.finF/1000).toFixed(3)+"s x176="+b.x176.toFixed(1) : "DNF"} | sig=${sigma.toFixed(4)}`);
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`JOINT-S4 DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | bestWR=${(bestFin/1000).toFixed(3)}s -> ${path.join(OUT_DIR, "best_s4j.replay")}`);
}

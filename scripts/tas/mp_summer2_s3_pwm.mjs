import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const SEED_PATH = process.argv[2];
const START_FRAME = Number(process.argv[3] || 10300);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 120);
const OUT_DIR = process.argv[6] || path.join(REPO, "runs/summer2_s3_pwm");
const N_KNOTS = Number(process.argv[7] || 24);
const QUANTUM_MS = Number(process.argv[8] || 12);
const END_SPAN = 5500;
const MAX_FRAME = START_FRAME + END_SPAN;

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function fitKnotsFromReplay(toggles, startF, span, nKnots) {
  const knots = new Array(nKnots).fill(0);
  const bin = span / (nKnots - 1);
  for (let k = 0; k < nKnots; k++) {
    const fCenter = startF + k * bin;
    const fLo = Math.max(startF, Math.floor(fCenter - bin * 0.5));
    const fHi = Math.min(startF + span, Math.ceil(fCenter + bin * 0.5));
    let sum = 0;
    const cnt = Math.max(1, fHi - fLo);
    for (let f = fLo; f < fHi; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
    }
    knots[k] = Math.max(-1, Math.min(1, sum / cnt));
  }
  return knots;
}

function evalPWM(sim, carId, baseSnap, startF, knots, cutoffF, recordRec = null) {
  sim.restore(baseSnap);
  let acc = 0;
  let curCtrl = { up: true, right: false, down: false, left: false, reset: false };
  let finishF = -1, finV = 0, minY = 999, minDistFin = 1e9;
  const bin = END_SPAN / (knots.length - 1);

  for (let f = startF; f < cutoffF; f++) {
    if ((f - startF) % QUANTUM_MS === 0) {
      const pos = (f - startF) / bin;
      const idx = Math.min(knots.length - 2, Math.max(0, Math.floor(pos)));
      const t = Math.max(0, Math.min(1, pos - idx));
      const u = Math.max(-1, Math.min(1, knots[idx] * (1 - t) + knots[idx + 1] * t));
      acc += u;
      let q = 0;
      if (acc >= 0.5) { q = 1; acc -= 1; }
      else if (acc <= -0.5) { q = -1; acc += 1; }
      curCtrl = { up: true, right: q > 0, down: false, left: q < 0, reset: false };
    }
    const s = sim.step(carId, curCtrl, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(curCtrl);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.25) break;
    const dFin = Math.hypot(x - 120, y - 15, z + 80);
    if (dFin < minDistFin) minDistFin = dFin;
    if (s.hasFinished) {
      finishF = s.finishFrames ?? f + 1;
      finV = s.speedKmh;
      break;
    }
  }
  return { finishF, finV, minY, minDistFin };
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(88881 + wid * 7919);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) {
    sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1, MAX_FRAME);
  }
  const baseSnap = sim.snapshot();

  let bestKnots = fitKnotsFromReplay(seedToggles, START_FRAME, END_SPAN, N_KNOTS);
  let bestRes = evalPWM(sim, carId, baseSnap, START_FRAME, bestKnots, MAX_FRAME);
  let bestScore = bestRes.finishF > 0 ? bestRes.finishF - bestRes.finV * 0.001 : 100000 + bestRes.minDistFin * 100;

  process.on("message", (msg) => {
    if (msg.type === "update" && msg.score < bestScore) {
      bestScore = msg.score;
      bestKnots = msg.knots.slice();
      bestRes = { finishF: msg.finishF, finV: msg.finV };
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 30; b++) {
      const cand = bestKnots.slice();
      const mode = rng();
      if (mode < 0.45) {
        // Local 1-3 knot tweak
        const kCnt = 1 + Math.floor(rng() * 3);
        const sig = rng() < 0.5 ? 0.04 : 0.15;
        for (let i = 0; i < kCnt; i++) {
          const idx = Math.floor(rng() * N_KNOTS);
          cand[idx] = Math.max(-1, Math.min(1, cand[idx] + randn(rng) * sig));
        }
      } else if (mode < 0.85) {
        // Smooth correlated Gaussian bump over 3-5 knots (reshapes wallride height/arc!)
        const c = Math.floor(rng() * N_KNOTS);
        const amp = randn(rng) * (rng() < 0.5 ? 0.08 : 0.25);
        for (let j = -2; j <= 2; j++) {
          const idx = c + j;
          if (idx >= 0 && idx < N_KNOTS) {
            cand[idx] = Math.max(-1, Math.min(1, cand[idx] + amp * Math.exp(-0.5 * j * j)));
          }
        }
      } else {
        // Global gentle polish
        for (let idx = 0; idx < N_KNOTS; idx++) {
          cand[idx] = Math.max(-1, Math.min(1, cand[idx] + randn(rng) * 0.03));
        }
      }
      const cutoff = bestRes.finishF > 0 ? bestRes.finishF + 2 : MAX_FRAME;
      const res = evalPWM(sim, carId, baseSnap, START_FRAME, cand, cutoff);
      evals++;
      const sc = res.finishF > 0 && res.minY >= 0.25 ? res.finishF - res.finV * 0.001 : 100000 + res.minDistFin * 100;
      if (sc < bestScore - 0.0001) {
        bestScore = sc;
        bestKnots = cand;
        bestRes = res;
        process.send({ type: "pb", wid, score: sc, finishF: res.finishF, finV: res.finV, minDistFin: res.minDistFin, knots: bestKnots });
      }
    }
    await new Promise((r) => setImmediate(r));
  }
  process.send({ type: "done", wid, evals });
  process.exit(0);
} else {
  if (!SEED_PATH) {
    console.error("Usage: node scripts/tas/mp_summer2_s3_pwm.mjs <seed.replay> [startF=10300] [procs=10] [dur=120] [outDir] [knots=24] [quantum=12]");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const prefixRec = new ReplayRecorder();
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim.step(carId, c, 1, MAX_FRAME);
    prefixRec.recordFrame(c);
  }
  const baseSnap = sim.snapshot();
  let bestKnots = fitKnotsFromReplay(seedToggles, START_FRAME, END_SPAN, N_KNOTS);
  let bestRes = evalPWM(sim, carId, baseSnap, START_FRAME, bestKnots, MAX_FRAME);
  let bestScore = bestRes.finishF > 0 ? bestRes.finishF - bestRes.finV * 0.001 : 100000 + bestRes.minDistFin * 100;
  console.log(
    `[Master] Summer 2 S3 ΣΔ-PWM | seed=${path.basename(SEED_PATH)} | startF=${START_FRAME} | ` +
    `knots=${N_KNOTS} q=${QUANTUM_MS}ms | init=${bestRes.finishF > 0 ? (bestRes.finishF / 1000).toFixed(3) + "s" : "DNF(d=" + bestRes.minDistFin.toFixed(1) + ")"}`
  );

  const workers = [];
  let doneCount = 0, totalEvals = 0;
  const t0 = Date.now();
  for (let w = 0; w < N_PROCS; w++) {
    const child = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, IS_WORKER: "1", WID: String(w) },
    });
    child.on("error", () => {});
    workers.push(child);
    child.on("message", (msg) => {
      if (msg.type === "pb" && msg.score < bestScore - 0.0001) {
        const fullRec = prefixRec.clone();
        const vRes = evalPWM(sim, carId, baseSnap, START_FRAME, msg.knots, msg.finishF > 0 ? msg.finishF + 5 : MAX_FRAME, fullRec);
        const vSc = vRes.finishF > 0 && vRes.minY >= 0.25 ? vRes.finishF - vRes.finV * 0.001 : 100000 + vRes.minDistFin * 100;
        if (vSc < bestScore - 0.0001) {
          bestScore = vSc;
          bestKnots = msg.knots.slice();
          bestRes = vRes;
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          if (vRes.finishF > 0) {
            const sec = (vRes.finishF / 1000).toFixed(3);
            const ser = fullRec.serialize();
            fs.writeFileSync(path.join(OUT_DIR, `summer2_pwm_${sec}s.replay`), ser);
            fs.writeFileSync(path.join(OUT_DIR, "summer2_pwm_latest.replay"), ser);
            console.log(`[${elapsed}s] ★ S3 ΣΔ-PWM PB: ${sec}s (${vRes.finV.toFixed(1)} km/h) [w${msg.wid}]`);
          } else {
            console.log(`[${elapsed}s] converging: dFin=${vRes.minDistFin.toFixed(1)}m [w${msg.wid}]`);
          }
          for (const ow of workers) {
            if (ow.connected) {
              try { ow.send({ type: "update", score: bestScore, finishF: bestRes.finishF, finV: bestRes.finV, knots: bestKnots }); } catch {}
            }
          }
        }
      } else if (msg.type === "done") {
        totalEvals += msg.evals;
        doneCount++;
        if (doneCount === N_PROCS) {
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[Master] Done in ${elapsed}s | evals=${totalEvals.toLocaleString()} | ` +
            `BEST=${bestRes.finishF > 0 ? (bestRes.finishF / 1000).toFixed(3) + "s (" + bestRes.finV.toFixed(1) + " km/h)" : "DNF"}`
          );
          process.exit(0);
        }
      }
    });
  }
}

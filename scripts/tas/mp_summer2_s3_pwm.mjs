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
const START_FRAME = Number(process.argv[3] || 9700);
const N_PROCS = Number(process.argv[4] || 8);
const DURATION_SEC = Number(process.argv[5] || 150);
const OUT_DIR = process.argv[6] || path.join(REPO, "runs/summer2_s3_pwm");
const N_KNOTS = Number(process.argv[7] || 28);
const QUANTUM_MS = Number(process.argv[8] || 10);
const END_SPAN = 6000;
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

// 3-channel ΣΔ-PWM vector: [steer(0..K-1), brake(0..K-1), gas(0..K-1)]
function fitKnotsFromReplay(toggles, startF, span, nKnots) {
  const steer = new Array(nKnots).fill(0);
  const brake = new Array(nKnots).fill(0);
  const gas = new Array(nKnots).fill(1);
  const bin = span / (nKnots - 1);
  for (let k = 0; k < nKnots; k++) {
    const fCenter = startF + k * bin;
    const fLo = Math.max(startF, Math.floor(fCenter - bin * 0.5));
    const fHi = Math.min(startF + span, Math.ceil(fCenter + bin * 0.5));
    let sSum = 0, bSum = 0, gSum = 0;
    const cnt = Math.max(1, fHi - fLo);
    for (let f = fLo; f < fHi; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sSum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      bSum += c.down ? 1 : 0;
      gSum += c.up ? 1 : 0;
    }
    steer[k] = Math.max(-1, Math.min(1, sSum / cnt));
    brake[k] = Math.max(0, Math.min(1, bSum / cnt));
    gas[k] = Math.max(0, Math.min(1, gSum / cnt));
  }
  return { steer, brake, gas };
}

function cloneKnots(k) {
  return { steer: k.steer.slice(), brake: k.brake.slice(), gas: k.gas.slice() };
}

function evalPWM(sim, carId, baseSnap, startF, knots, cutoffF, recordRec = null) {
  sim.restore(baseSnap);
  let accS = 0, accB = 0, accG = 0;
  let curCtrl = { up: true, right: false, down: false, left: false, reset: false };
  let finishF = -1, finV = 0, minY = 999, minDistFin = 1e9;
  const K = knots.steer.length;
  const bin = END_SPAN / (K - 1);

  for (let f = startF; f < cutoffF; f++) {
    if ((f - startF) % QUANTUM_MS === 0) {
      const pos = (f - startF) / bin;
      const idx = Math.min(K - 2, Math.max(0, Math.floor(pos)));
      const t = Math.max(0, Math.min(1, pos - idx));
      const uS = Math.max(-1, Math.min(1, knots.steer[idx] * (1 - t) + knots.steer[idx + 1] * t));
      const uB = Math.max(0, Math.min(1, knots.brake[idx] * (1 - t) + knots.brake[idx + 1] * t));
      const uG = Math.max(0, Math.min(1, knots.gas[idx] * (1 - t) + knots.gas[idx + 1] * t));

      accS += uS;
      let qS = 0;
      if (accS >= 0.5) { qS = 1; accS -= 1; }
      else if (accS <= -0.5) { qS = -1; accS += 1; }

      accB += uB;
      let qB = false;
      if (accB >= 0.5) { qB = true; accB -= 1; }

      accG += uG;
      let qG = false;
      if (accG >= 0.5) { qG = true; accG -= 1; }

      curCtrl = { up: qG, right: qS > 0, down: qB, left: qS < 0, reset: false };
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

function mutateKnots(knots, rng) {
  const cand = cloneKnots(knots);
  const K = cand.steer.length;
  const mode = rng();
  if (mode < 0.40) {
    // Local 1-3 steer knot tweak
    const cnt = 1 + Math.floor(rng() * 3);
    const sig = rng() < 0.5 ? 0.05 : 0.18;
    for (let i = 0; i < cnt; i++) {
      const idx = Math.floor(rng() * K);
      cand.steer[idx] = Math.max(-1, Math.min(1, cand.steer[idx] + randn(rng) * sig));
    }
  } else if (mode < 0.70) {
    // Correlated Gaussian bump on steer + push gas up / brake down!
    const c = Math.floor(rng() * K);
    const amp = randn(rng) * (rng() < 0.5 ? 0.08 : 0.25);
    const ch = rng();
    for (let j = -2; j <= 2; j++) {
      const idx = c + j;
      if (idx < 0 || idx >= K) continue;
      const w = Math.exp(-0.5 * j * j);
      if (ch < 0.65) {
        cand.steer[idx] = Math.max(-1, Math.min(1, cand.steer[idx] + amp * w));
      } else if (ch < 0.85) {
        cand.brake[idx] = Math.max(0, Math.min(1, cand.brake[idx] + (amp - 0.05) * w));
      } else {
        cand.gas[idx] = Math.max(0, Math.min(1, cand.gas[idx] + (amp + 0.08) * w));
      }
    }
  } else if (mode < 0.88) {
    // Aggressively strip coasting or braking in a random window while slightly adjusting steer
    const c = Math.floor(rng() * K);
    for (let j = -2; j <= 2; j++) {
      const idx = c + j;
      if (idx < 0 || idx >= K) continue;
      const w = Math.exp(-0.5 * j * j);
      cand.gas[idx] = Math.min(1, cand.gas[idx] + 0.35 * w);
      cand.brake[idx] = Math.max(0, cand.brake[idx] - 0.25 * w);
      cand.steer[idx] = Math.max(-1, Math.min(1, cand.steer[idx] + randn(rng) * 0.12 * w));
    }
  } else {
    // Global fine polish
    for (let idx = 0; idx < K; idx++) {
      cand.steer[idx] = Math.max(-1, Math.min(1, cand.steer[idx] + randn(rng) * 0.025));
      if (rng() < 0.3) cand.gas[idx] = Math.max(0, Math.min(1, cand.gas[idx] + randn(rng) * 0.04));
      if (rng() < 0.3) cand.brake[idx] = Math.max(0, Math.min(1, cand.brake[idx] + randn(rng) * 0.04));
    }
  }
  return cand;
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(99123 + wid * 7919);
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
      bestKnots = cloneKnots(msg.knots);
      bestRes = { finishF: msg.finishF, finV: msg.finV };
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 30; b++) {
      const cand = mutateKnots(bestKnots, rng);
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
    console.error("Usage: node scripts/tas/mp_summer2_s3_pwm.mjs <seed.replay> [startF=9700] [procs=8] [dur=150] [outDir] [knots=28] [quantum=10]");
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
    `[Master] Summer 2 S3 3-ch ΣΔ-PWM | seed=${path.basename(SEED_PATH)} | startF=${START_FRAME} | ` +
    `knots=${N_KNOTS} q=${QUANTUM_MS}ms | init=${bestRes.finishF > 0 ? (bestRes.finishF / 1000).toFixed(3) + "s (" + bestRes.finV.toFixed(1) + " km/h)" : "DNF(d=" + bestRes.minDistFin.toFixed(1) + ")"}`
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
          bestKnots = cloneKnots(msg.knots);
          bestRes = vRes;
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          if (vRes.finishF > 0) {
            const sec = (vRes.finishF / 1000).toFixed(3);
            const ser = fullRec.serialize();
            fs.writeFileSync(path.join(OUT_DIR, `summer2_pwm_${sec}s.replay`), ser);
            fs.writeFileSync(path.join(OUT_DIR, "summer2_pwm_latest.replay"), ser);
            console.log(`[${elapsed}s] ★ S3 3-ch ΣΔ-PWM PB: ${sec}s (${vRes.finV.toFixed(1)} km/h) [w${msg.wid}]`);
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

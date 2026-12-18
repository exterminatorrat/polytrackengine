import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const N_PROCS = Number(process.argv[2] || 8);
const DURATION_SEC = Number(process.argv[3] || 90);
const OUT_DIR = process.argv[4] || path.join(REPO, "runs/summer2_s1_pwm");
const QUANTUM_MS = Number(process.argv[5] || 15);
const MAX_FRAME = 11500;

// Smooth ΣΔ-PWM knots for Start -> Loop -> CP0 -> Downhill -> CP1
// Knot frame schedule: dense through loop exit & upper-deck turn, coarser on opening straight
const KNOT_FRAMES = [
  0, 800, 1600, 2400, 3200, 3800, 4400, 4800, // opening straight -> loop entry
  5200, 5600, 5900, 6200, 6500, 6800, 7100,   // vertical loop climb -> top -> center exit
  7400, 7700, 8000, 8300, 8600, 8900, 9200,   // upper deck right turn -> CP0 -> downhill
  9600, 10000, 10500, 11500,                  // downhill -> CP1
];
const N_STEER = KNOT_FRAMES.length;
// Plus 2 brake-tap window params: [brakeStartF_norm, brakeDur_norm] around upper-deck turn (6500..8200)
// and 1 gas-lift window around loop top/exit if helpful
const DIM = N_STEER + 2;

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

function evalKnots(sim, carId, baseSnap, vec, recordRec = null) {
  sim.restore(baseSnap);
  let acc = 0;
  let kIdx = 0;

  // Brake tap window in [6400, 8200], duration [0, 400] ms (only active if dur > 15ms)
  const brakeStart = 6400 + Math.max(0, Math.min(1, vec[N_STEER])) * 1800;
  const brakeDur = Math.max(0, vec[N_STEER + 1]) * 400;
  const brakeEnd = brakeDur > 15 ? brakeStart + brakeDur : -1;

  let cp0F = -1;
  let cp0Z = 0;
  let cp0V = 0;
  let cp1F = -1;
  let cp1Z = 0;
  let cp1V = 0;
  let maxX = 0;
  let maxY = 0;
  let minY = 999;
  let curCtrl = { up: true, right: false, down: false, left: false, reset: false };

  for (let f = 0; f < MAX_FRAME; f++) {
    if (f % QUANTUM_MS === 0) {
      while (kIdx < N_STEER - 2 && f >= KNOT_FRAMES[kIdx + 1]) kIdx++;
      const f0 = KNOT_FRAMES[kIdx];
      const f1 = KNOT_FRAMES[kIdx + 1];
      const t = Math.max(0, Math.min(1, (f - f0) / (f1 - f0)));
      const u = Math.max(-1, Math.min(1, vec[kIdx] * (1 - t) + vec[kIdx + 1] * t));
      acc += u;
      let q = 0;
      if (acc >= 0.5) {
        q = 1;
        acc -= 1;
      } else if (acc <= -0.5) {
        q = -1;
        acc += 1;
      }
      const down = f >= brakeStart && f < brakeEnd;
      curCtrl = { up: true, right: q > 0, down, left: q < 0, reset: false };
    }
    const st = sim.step(carId, curCtrl, 1, MAX_FRAME);
    if (recordRec) recordRec.recordFrame(curCtrl);

    const { x, y, z } = st.position;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (y < minY) minY = y;
    if (y < 0.25) break;

    if (cp0F === -1 && st.nextCheckpointIndex >= 1) {
      cp0F = st.frames;
      cp0Z = z;
      cp0V = st.speedKmh;
    }
    if (cp1F === -1 && st.nextCheckpointIndex >= 2) {
      cp1F = st.frames;
      cp1Z = z;
      cp1V = st.speedKmh;
      break;
    }
  }

  // Objective: LOWER IS BETTER
  // If CP1 reached: cp1F (ms) - speed/alignment bonus for fast wallride entry!
  // Wallride is at x=280, z=-220..-140, so higher z (closer to -251) & higher speed at CP1 is huge!
  let score;
  if (cp1F > 0) {
    // 1 ms = 1.0; +10 km/h at CP1 is worth ~35ms; 10m closer to z=-251 is worth ~40ms
    const zPenalty = Math.max(0, -252 - cp1Z) * 3.5;
    const speedBonus = (cp1V - 250) * 3.0;
    score = cp1F + zPenalty - speedBonus;
  } else if (cp0F > 0) {
    score = 50000 + cp0F - maxX * 40;
  } else {
    // Guide through loop (y <= 76) without launching into space, then onto upper deck (x toward 80)
    const clampedY = Math.min(76, maxY);
    const orbitPen = Math.max(0, maxY - 78) * 500;
    score = 100000 - clampedY * 200 - maxX * 150 + orbitPen;
  }
  return { score, cp0F, cp0Z, cp0V, cp1F, cp1Z, cp1V, maxX, maxY };
}

// Initial guess: fit smooth ΣΔ-PWM knots directly from an existing replay if provided,
// otherwise use a clean loop-entry prior.
const SEED_REPLAY_PATH = process.argv[6] || null;
function makeInitVec() {
  const v = new Array(DIM).fill(0);
  if (SEED_REPLAY_PATH && fs.existsSync(SEED_REPLAY_PATH)) {
    const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_REPLAY_PATH, "utf8").trim());
    for (let k = 0; k < N_STEER; k++) {
      const fCenter = KNOT_FRAMES[k];
      const fLo = k === 0 ? 0 : Math.floor((KNOT_FRAMES[k - 1] + fCenter) / 2);
      const fHi = k === N_STEER - 1 ? MAX_FRAME : Math.floor((fCenter + KNOT_FRAMES[k + 1]) / 2);
      let sum = 0;
      const cnt = Math.max(1, fHi - fLo);
      for (let f = fLo; f < fHi; f++) {
        const c = ReplayRecorder.getControlsAtFrame(toggles, f);
        sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      }
      v[k] = Math.max(-1, Math.min(1, sum / cnt));
    }
    v[N_STEER] = 0.35;
    v[N_STEER + 1] = 0.0;
    return v;
  }
  v[1] = 0.08; v[2] = 0.12; v[3] = 0.05; v[4] = -0.08; v[5] = -0.05;
  v[9] = -0.35; v[10] = -0.65; v[11] = -0.55; v[12] = -0.15;
  v[14] = 0.6; v[15] = 0.95; v[16] = 1.0; v[17] = 0.85; v[18] = 0.5; v[19] = 0.25;
  v[20] = 0.1; v[21] = 0.05;
  v[N_STEER] = 0.35;
  v[N_STEER + 1] = 0.0;
  return v;
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(20261217 + wid * 7919);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();

  let bestVec = makeInitVec();
  let bestRes = evalKnots(sim, carId, baseSnap, bestVec);

  process.on("message", (msg) => {
    if (msg.type === "update" && msg.score < bestRes.score) {
      bestVec = msg.vec.slice();
      bestRes = { score: msg.score, cp0F: msg.cp0F, cp1F: msg.cp1F };
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 20; b++) {
      const cand = bestVec.slice();
      const mode = rng();
      if (mode < 0.45) {
        // Local 1-3 knot tweak
        const kCount = 1 + Math.floor(rng() * 3);
        const sigma = rng() < 0.5 ? 0.08 : 0.22;
        for (let i = 0; i < kCount; i++) {
          const idx = Math.floor(rng() * DIM);
          cand[idx] = Math.max(-1, Math.min(1, cand[idx] + randn(rng) * sigma));
        }
      } else if (mode < 0.80) {
        // Smooth correlated bump over 3-5 adjacent steer knots
        const center = Math.floor(rng() * N_STEER);
        const amp = randn(rng) * (rng() < 0.5 ? 0.12 : 0.30);
        for (let j = -2; j <= 2; j++) {
          const idx = center + j;
          if (idx >= 0 && idx < N_STEER) {
            const w = Math.exp(-0.5 * j * j);
            cand[idx] = Math.max(-1, Math.min(1, cand[idx] + amp * w));
          }
        }
      } else {
        // Global small perturbation
        const sigma = 0.05;
        for (let idx = 0; idx < DIM; idx++) {
          cand[idx] = Math.max(-1, Math.min(1, cand[idx] + randn(rng) * sigma));
        }
      }
      const res = evalKnots(sim, carId, baseSnap, cand);
      evals++;
      if (res.score < bestRes.score - 0.1) {
        bestVec = cand;
        bestRes = res;
        process.send({ type: "pb", wid, vec: bestVec, ...res, evals });
      }
    }
    await new Promise((r) => setImmediate(r));
  }
  process.send({ type: "done", wid, evals });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();

  let bestVec = makeInitVec();
  let bestRes = evalKnots(sim, carId, baseSnap, bestVec);
  console.log(
    `[Master] Summer 2 S1+S2 ΣΔ-PWM | procs=${N_PROCS} | dur=${DURATION_SEC}s | q=${QUANTUM_MS}ms | ` +
    `init score=${bestRes.score.toFixed(1)} cp0=${bestRes.cp0F} cp1=${bestRes.cp1F}`
  );

  const workers = [];
  let doneCount = 0;
  let totalEvals = 0;
  const t0 = Date.now();

  for (let w = 0; w < N_PROCS; w++) {
    const child = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, IS_WORKER: "1", WID: String(w) },
    });
    child.on("error", () => {});
    workers.push(child);
    child.on("message", (msg) => {
      if (msg.type === "pb" && msg.score < bestRes.score - 0.1) {
        const rec = new ReplayRecorder();
        const vRes = evalKnots(sim, carId, baseSnap, msg.vec, rec);
        if (vRes.score < bestRes.score - 0.1) {
          bestRes = vRes;
          bestVec = msg.vec.slice();
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          if (vRes.cp1F > 0) {
            const cp1s = (vRes.cp1F / 1000).toFixed(3);
            const cp0s = (vRes.cp0F / 1000).toFixed(3);
            fs.writeFileSync(path.join(OUT_DIR, `s1s2_cp1_${cp1s}s.replay`), rec.serialize());
            fs.writeFileSync(path.join(OUT_DIR, "s1s2_latest.replay"), rec.serialize());
            fs.writeFileSync(path.join(OUT_DIR, "s1s2_best.json"), JSON.stringify({ vec: bestVec, ...vRes }, null, 2));
            console.log(
              `[${elapsed}s] ★ S1+S2 PB: CP0=${cp0s}s (z=${vRes.cp0Z.toFixed(1)}, ${vRes.cp0V.toFixed(1)}km/h) | ` +
              `CP1=${cp1s}s (z=${vRes.cp1Z.toFixed(1)}, ${vRes.cp1V.toFixed(1)}km/h) | score=${vRes.score.toFixed(1)} [w${msg.wid}]`
            );
          } else {
            console.log(
              `[${elapsed}s] progress: score=${vRes.score.toFixed(1)} cp0=${vRes.cp0F} maxX=${vRes.maxX.toFixed(1)} maxY=${vRes.maxY.toFixed(1)} [w${msg.wid}]`
            );
          }
          for (const ow of workers) {
            if (ow.connected) {
              try {
                ow.send({ type: "update", score: bestRes.score, cp0F: bestRes.cp0F, cp1F: bestRes.cp1F, vec: bestVec });
              } catch {}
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
            `BEST CP0=${(bestRes.cp0F / 1000).toFixed(3)}s | CP1=${(bestRes.cp1F / 1000).toFixed(3)}s ` +
            `(z=${bestRes.cp1Z.toFixed(1)}, ${bestRes.cp1V.toFixed(1)} km/h)`
          );
          process.exit(0);
        }
      }
    });
  }
}

import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const SEED_PATH = process.argv[2] || path.join(REPO, "runs/summer2_bf_sub950/best_seg0_7966ms.replay");
const N_PROCS = Number(process.argv[3] || 8);
const DURATION_SEC = Number(process.argv[4] || 90);
const OUT_DIR = process.argv[5] || path.join(REPO, "runs/summer2_loop_opt");
const RNG_SALT = Number(process.argv[6] || 6801);
const MAX_FRAME = 7100;

// Target loop exit gate matching 15.165s @ f=6801: pos=(2.54, 35.30, -198.87), v=302.4
const TARGET_Z = -198.87;
const STEER_MASKS = [1, 3, 9];
const VALID_MASKS = [1, 3, 9, 5, 7, 13, 6, 12];

function ctrlToMask(c) {
  return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
}
function maskToCtrl(m) {
  return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false };
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function extractFrameSegs(toggles, endF = MAX_FRAME) {
  const segs = [];
  let curM = -1;
  for (let f = 0; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) {
      if (curM !== -1) segs.push({ fEnd: f, mask: curM });
      curM = m;
    }
  }
  segs.push({ fEnd: endF + 200, mask: curM });
  return segs;
}

function normalizeSegs(segs, endF) {
  const cleaned = [];
  let prevEnd = 0;
  for (const s of segs) {
    const fEnd = Math.max(prevEnd, Math.round(s.fEnd));
    if (fEnd <= prevEnd) continue;
    if (cleaned.length > 0 && cleaned[cleaned.length - 1].mask === s.mask) {
      cleaned[cleaned.length - 1].fEnd = fEnd;
    } else {
      cleaned.push({ fEnd, mask: s.mask });
    }
    prevEnd = fEnd;
    if (fEnd >= endF + 200) break;
  }
  if (cleaned.length === 0) cleaned.push({ fEnd: endF + 200, mask: 1 });
  cleaned[cleaned.length - 1].fEnd = Math.max(cleaned[cleaned.length - 1].fEnd, endF + 200);
  return cleaned;
}

function evalLoop(sim, carId, baseSnap, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let reachedTop = false;
  let crossF = -1, crossX = 0, crossY = 0, crossZ = 0, crossV = 0, crossFx = 0;
  let minY = 999, maxImp = 0;

  for (let f = 0; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
    if (y < 0.25 || maxImp > 5) break;
    if (y > 68) reachedTop = true;
    if (reachedTop && y < 36.2 && z <= TARGET_Z && x >= -1.0 && x <= 7.0) {
      crossF = s.frames;
      crossX = x; crossY = y; crossZ = z;
      crossV = s.speedKmh;
      const q = s.quaternion;
      crossFx = 2 * (q.x * q.z + q.w * q.y);
      break;
    }
  }
  if (crossF < 0 || minY < 0.25 || maxImp > 5) return { score: 1e9, crossF: -1 };
  // Minimize arrival time at z=-198.87 while maximizing speed AND keeping fx >= 0.440 (so upper-deck 90° turn stays fast!)
  const xPen = Math.abs(crossX - 2.65) * 12.0;
  const fxPen = Math.max(0, 0.440 - crossFx) * 500.0 + Math.max(0, crossFx - 0.470) * 100.0;
  const spdBonus = (crossV - 302.4) * 3.5;
  const score = crossF + xPen + fxPen - spdBonus;
  return { score, crossF, crossX, crossY, crossZ, crossV, crossFx };
}

function mutateSegs(segs, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  let activeLen = out.length;
  for (let i = 0; i < out.length; i++) {
    if (out[i].fEnd >= bestF + 20) { activeLen = i + 1; break; }
  }
  const nOps = rng() < 0.45 ? 1 : rng() < 0.80 ? 2 : 3;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.30 && activeLen >= 2) {
      // Ripple-shift
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [2, 5, 12, 30, 75, 160];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? 1 : out[idx - 1].fEnd + 1;
      const newEnd = Math.max(lo, out[idx].fEnd + delta);
      const actualDelta = newEnd - out[idx].fEnd;
      if (actualDelta !== 0) {
        for (let j = idx; j < out.length; j++) out[j].fEnd += actualDelta;
      }
    } else if (r < 0.62 && activeLen >= 2) {
      // Shift single boundary
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [2, 5, 12, 30, 75, 180];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? 1 : out[idx - 1].fEnd + 1;
      const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 100;
      if (hi > lo) out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
    } else if (r < 0.78 && activeLen >= 1) {
      // Window flatten (kills human tap jitter!)
      const t0 = Math.floor(rng() * Math.max(100, bestF - 100));
      const dur = 40 + Math.floor(rng() * 600);
      const t1 = Math.min(bestF + 50, t0 + dur);
      const newMask = rng() < 0.55 ? 1 : STEER_MASKS[Math.floor(rng() * STEER_MASKS.length)];
      const rebuilt = [];
      let prev = 0, inserted = false;
      for (const s of out) {
        const sStart = prev, sEnd = s.fEnd;
        prev = sEnd;
        if (sEnd <= t0) rebuilt.push(s);
        else if (sStart >= t1) {
          if (!inserted) { rebuilt.push({ fEnd: t1, mask: newMask }); inserted = true; }
          rebuilt.push(s);
        } else {
          if (sStart < t0) rebuilt.push({ fEnd: t0, mask: s.mask });
          if (!inserted) { rebuilt.push({ fEnd: t1, mask: newMask }); inserted = true; }
          if (sEnd > t1) rebuilt.push({ fEnd: sEnd, mask: s.mask });
        }
      }
      out.length = 0; out.push(...rebuilt);
      activeLen = out.length;
    } else if (r < 0.90 && activeLen >= 1) {
      // Pulse insert
      const idx = Math.floor(rng() * activeLen);
      const segStart = idx === 0 ? 0 : out[idx - 1].fEnd;
      const segEnd = Math.min(out[idx].fEnd, bestF);
      const span = segEnd - segStart;
      if (span >= 12) {
        const dur = Math.min(span - 4, 8 + Math.floor(rng() * Math.min(180, span - 4)));
        const pStart = segStart + Math.floor(rng() * (span - dur));
        const pEnd = pStart + dur;
        const newMask = STEER_MASKS[Math.floor(rng() * STEER_MASKS.length)];
        if (newMask !== out[idx].mask) {
          const origMask = out[idx].mask, origEnd = out[idx].fEnd;
          const pieces = [];
          if (pStart > segStart) pieces.push({ fEnd: pStart, mask: origMask });
          pieces.push({ fEnd: pEnd, mask: newMask });
          if (pEnd < origEnd) pieces.push({ fEnd: origEnd, mask: origMask });
          out.splice(idx, 1, ...pieces);
          activeLen = out.length;
        }
      }
    } else if (activeLen >= 3) {
      // Delete short segment
      const idx = 1 + Math.floor(rng() * (activeLen - 2));
      out.splice(idx, 1);
      activeLen = out.length;
    }
  }
  return normalizeSegs(out, MAX_FRAME);
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(RNG_SALT * 997 + wid * 7919 + 13);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();

  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let bestSegs = extractFrameSegs(seedToggles, MAX_FRAME);
  let bestRes = evalLoop(sim, carId, baseSnap, bestSegs, MAX_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "update" && msg.score < bestRes.score) {
      bestRes = { score: msg.score, crossF: msg.crossF };
      bestSegs = msg.segs;
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 40; b++) {
      const cutoff = Math.min(MAX_FRAME, (bestRes.crossF > 0 ? bestRes.crossF : MAX_FRAME) + 80);
      const cand = mutateSegs(bestSegs, bestRes.crossF > 0 ? bestRes.crossF : MAX_FRAME, rng);
      const res = evalLoop(sim, carId, baseSnap, cand, cutoff);
      evals++;
      if (res.score < bestRes.score - 0.05) {
        bestRes = res;
        bestSegs = cand;
        process.send({ type: "pb", wid, ...res, segs: bestSegs, evals });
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
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let bestSegs = extractFrameSegs(seedToggles, MAX_FRAME);
  let bestRes = evalLoop(sim, carId, baseSnap, bestSegs, MAX_FRAME);

  console.log(
    `[Master] Loop-Exit Optimizer | seed=${path.basename(SEED_PATH)} | init f=${(bestRes.crossF / 1000).toFixed(3)}s ` +
    `(x=${bestRes.crossX.toFixed(2)}, v=${bestRes.crossV.toFixed(1)} km/h, fx=${bestRes.crossFx.toFixed(3)}) | score=${bestRes.score.toFixed(1)}`
  );

  const workers = [];
  const t0 = Date.now();
  let doneCount = 0, totalEvals = 0;

  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, IS_WORKER: "1", WID: String(i) },
    });
    workers.push(w);
    w.on("message", (msg) => {
      if (msg.type === "pb" && msg.score < bestRes.score - 0.05) {
        const rec = new ReplayRecorder();
        const ver = evalLoop(sim, carId, baseSnap, msg.segs, MAX_FRAME, rec);
        if (ver.score < bestRes.score - 0.05) {
          bestRes = ver;
          bestSegs = msg.segs;
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[${elapsed}s] ★ LOOP PB: f=${(ver.crossF / 1000).toFixed(3)}s ` +
            `(x=${ver.crossX.toFixed(2)}, v=${ver.crossV.toFixed(1)} km/h, fx=${ver.crossFx.toFixed(3)}) | score=${ver.score.toFixed(1)} [w${msg.wid}, segs=${bestSegs.length}]`
          );
          const ser = rec.serialize();
          fs.writeFileSync(path.join(OUT_DIR, `loop_${(ver.crossF / 1000).toFixed(3)}s.replay`), ser);
          fs.writeFileSync(path.join(OUT_DIR, "loop_latest.replay"), ser);
          for (const ow of workers) ow.send({ type: "update", score: bestRes.score, crossF: bestRes.crossF, segs: bestSegs });
        }
      } else if (msg.type === "done") {
        totalEvals += msg.evals;
        if (++doneCount === N_PROCS) {
          console.log(
            `[Master] Done in ${((Date.now() - t0) / 1000).toFixed(1)}s | evals=${totalEvals.toLocaleString()} | ` +
            `BEST f=${(bestRes.crossF / 1000).toFixed(3)}s (x=${bestRes.crossX.toFixed(2)}, v=${bestRes.crossV.toFixed(1)} km/h)`
          );
          process.exit(0);
        }
      }
    });
  }
}

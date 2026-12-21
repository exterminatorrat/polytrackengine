import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const SEED_PATH = process.argv[2] || path.join(REPO, "runs/summer2_tas/summer2_tas_latest.replay");
const N_PROCS = Number(process.argv[3] || 8);
const DURATION_SEC = Number(process.argv[4] || 90);
const OUT_DIR = process.argv[5] || path.join(REPO, "runs/summer2_s1_shred");
const RNG_SALT = Number(process.argv[6] || 303);
const MAX_FRAME = 11500;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 6, 12, 0, 2, 8];
const STEER_MASKS = [1, 3, 9];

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
  segs.push({ fEnd: endF + 500, mask: curM });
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
    if (fEnd >= endF + 500) break;
  }
  if (cleaned.length === 0) cleaned.push({ fEnd: endF + 500, mask: 1 });
  cleaned[cleaned.length - 1].fEnd = Math.max(cleaned[cleaned.length - 1].fEnd, endF + 500);
  return cleaned;
}

function evalS1S2(sim, carId, baseSnap, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp0F = -1, cp0Z = 0, cp0V = 0;
  let cp1F = -1, cp1Z = 0, cp1V = 0, cp1X = 0, cp1Y = 0;
  let postF = -1, postV = 0, postZ = 0, postImp = 0;
  let minY = 999;

  for (let f = 0; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.25) break;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) {
      cp0F = s.frames;
      cp0Z = z;
      cp0V = s.speedKmh;
    }
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = s.frames;
      cp1X = x;
      cp1Y = y;
      cp1Z = z;
      cp1V = s.speedKmh;
    }
    if (cp1F > 0) {
      postF = cp1F;
      postV = cp1V;
      postZ = cp1Z;
      break;
    }
  }
  if (cp1F < 0 || postF < 0 || minY < 0.25) return { score: 1e9, cp0F, cp1F };
  // Objective: fastest CP1 + high CP1 arrival speed while staying inside z >= -286.8 (cleaner than 15.178s's -287.0!)
  const zPen = Math.max(0, -286.8 - cp1Z) * 40.0;
  const spdBonus = (cp1V - 283.4) * 2.5;
  const score = cp1F + zPen - spdBonus;
  return { score, cp0F, cp0Z, cp0V, cp1F, cp1X, cp1Y, cp1Z, cp1V, minY };
}

function mutateSegs(segs, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  let activeLen = out.length;
  for (let i = 0; i < out.length; i++) {
    if (out[i].fEnd >= bestF + 50) {
      activeLen = i + 1;
      break;
    }
  }
  const nOps = rng() < 0.45 ? 1 : rng() < 0.80 ? 2 : 3 + Math.floor(rng() * 3);

  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.25 && activeLen >= 2) {
      // Ripple-shift: edit segment duration and shift all downstream boundaries together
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
    } else if (r < 0.48 && activeLen >= 2) {
      // Shift single boundary
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [2, 5, 12, 30, 75, 180, 400];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? 1 : out[idx - 1].fEnd + 1;
      const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 200;
      if (hi > lo) out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
    } else if (r < 0.65 && activeLen >= 1) {
      // Window flatten/straighten: replace a range [t0, t1] with a single clean mask (kills S-swerves!)
      const t0 = Math.floor(rng() * Math.max(100, bestF - 100));
      const dur = 40 + Math.floor(rng() * 800);
      const t1 = Math.min(bestF + 100, t0 + dur);
      const newMask = rng() < 0.55 ? 1 : STEER_MASKS[Math.floor(rng() * STEER_MASKS.length)];
      const rebuilt = [];
      let prev = 0;
      let inserted = false;
      for (const s of out) {
        const sStart = prev;
        const sEnd = s.fEnd;
        prev = sEnd;
        if (sEnd <= t0) {
          rebuilt.push(s);
        } else if (sStart >= t1) {
          if (!inserted) {
            rebuilt.push({ fEnd: t1, mask: newMask });
            inserted = true;
          }
          rebuilt.push(s);
        } else {
          if (sStart < t0) rebuilt.push({ fEnd: t0, mask: s.mask });
          if (!inserted) {
            rebuilt.push({ fEnd: t1, mask: newMask });
            inserted = true;
          }
          if (sEnd > t1) rebuilt.push({ fEnd: sEnd, mask: s.mask });
        }
      }
      out.length = 0;
      out.push(...rebuilt);
      activeLen = out.length;
    } else if (r < 0.80 && activeLen >= 1) {
      // Pulse insert
      const idx = Math.floor(rng() * activeLen);
      const segStart = idx === 0 ? 0 : out[idx - 1].fEnd;
      const segEnd = Math.min(out[idx].fEnd, bestF);
      const span = segEnd - segStart;
      if (span >= 12) {
        const dur = Math.min(span - 4, 8 + Math.floor(rng() * Math.min(250, span - 4)));
        const pStart = segStart + Math.floor(rng() * (span - dur));
        const pEnd = pStart + dur;
        const pool = rng() < 0.7 ? STEER_MASKS : VALID_MASKS;
        const newMask = pool[Math.floor(rng() * pool.length)];
        if (newMask !== out[idx].mask) {
          const origMask = out[idx].mask;
          const origEnd = out[idx].fEnd;
          const pieces = [];
          if (pStart > segStart) pieces.push({ fEnd: pStart, mask: origMask });
          pieces.push({ fEnd: pEnd, mask: newMask });
          if (origEnd > pEnd) pieces.push({ fEnd: origEnd, mask: origMask });
          out.splice(idx, 1, ...pieces);
          activeLen += pieces.length - 1;
        }
      }
    } else if (r < 0.92 && activeLen >= 1) {
      const idx = Math.floor(rng() * activeLen);
      const pool = rng() < 0.65 ? STEER_MASKS : VALID_MASKS;
      out[idx].mask = pool[Math.floor(rng() * pool.length)];
    } else if (activeLen >= 3) {
      const idx = 1 + Math.floor(rng() * (activeLen - 2));
      out[idx].mask = rng() < 0.5 ? out[idx - 1].mask : out[idx + 1].mask;
    }
  }
  return normalizeSegs(out, bestF + 600);
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(RNG_SALT * 997 + wid * 7919 + 17);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();

  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let bestSegs = extractFrameSegs(seedToggles, MAX_FRAME);
  let bestRes = evalS1S2(sim, carId, baseSnap, bestSegs, MAX_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "update" && msg.score < bestRes.score) {
      bestRes = { score: msg.score, cp1F: msg.cp1F };
      bestSegs = msg.segs;
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 25; b++) {
      const cutoff = Math.min(MAX_FRAME, (bestRes.cp1F > 0 ? bestRes.cp1F : MAX_FRAME) + 600);
      const cand = mutateSegs(bestSegs, bestRes.cp1F > 0 ? bestRes.cp1F : MAX_FRAME, rng);
      const res = evalS1S2(sim, carId, baseSnap, cand, cutoff);
      evals++;
      if (res.score < bestRes.score - 0.1) {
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
  let bestRes = evalS1S2(sim, carId, baseSnap, bestSegs, MAX_FRAME);

  console.log(
    `[Master] Summer 2 S1+S2 Shredder | seed=${path.basename(SEED_PATH)} | ` +
    `init CP0=${(bestRes.cp0F / 1000).toFixed(3)}s (z=${bestRes.cp0Z?.toFixed(1)}, ${bestRes.cp0V?.toFixed(1)}km/h) | ` +
    `CP1=${(bestRes.cp1F / 1000).toFixed(3)}s (z=${bestRes.cp1Z?.toFixed(1)}, ${bestRes.cp1V?.toFixed(1)}km/h) | score=${bestRes.score.toFixed(1)}`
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
        const vRes = evalS1S2(sim, carId, baseSnap, msg.segs, msg.cp1F + 400, rec);
        if (vRes.score < bestRes.score - 0.1) {
          bestRes = vRes;
          bestSegs = msg.segs;
          const cp0s = (vRes.cp0F / 1000).toFixed(3);
          const cp1s = (vRes.cp1F / 1000).toFixed(3);
          const ser = rec.serialize();
          fs.writeFileSync(path.join(OUT_DIR, `s1s2_cp1_${cp1s}s.replay`), ser);
          fs.writeFileSync(path.join(OUT_DIR, "s1s2_latest.replay"), ser);
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[${elapsed}s] ★ S1+S2 PB: CP0=${cp0s}s (z=${vRes.cp0Z.toFixed(1)}, ${vRes.cp0V.toFixed(1)}km/h) | ` +
            `CP1=${cp1s}s (z=${vRes.cp1Z.toFixed(1)}, ${vRes.cp1V.toFixed(1)}km/h) | score=${vRes.score.toFixed(1)} [w${msg.wid}, segs=${msg.segs.length}]`
          );
          for (const ow of workers) {
            if (ow.connected) {
              try { ow.send({ type: "update", score: bestRes.score, cp1F: bestRes.cp1F, segs: bestSegs }); } catch {}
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

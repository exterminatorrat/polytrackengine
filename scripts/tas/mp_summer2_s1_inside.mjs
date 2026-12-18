import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const SEED_PATH = process.argv[2] || path.join(REPO, "runs/summer2_tas_s2s3/summer2_tas_15.493s.replay");
const START_FRAME = Number(process.argv[3] || 5400);
const N_PROCS = Number(process.argv[4] || 8);
const DURATION_SEC = Number(process.argv[5] || 120);
const OUT_DIR = process.argv[6] || path.join(REPO, "runs/summer2_s1_x240");
const RNG_SALT = Number(process.argv[7] || 1001);
const MAX_FRAME = 11500;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
const STEER_MASKS = [1, 3, 9, 7, 5];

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

function extractFrameSegs(toggles, startF, endF = MAX_FRAME) {
  const segs = [];
  let curM = -1;
  for (let f = startF; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) {
      if (curM !== -1) segs.push({ fEnd: f, mask: curM });
      curM = m;
    }
  }
  segs.push({ fEnd: endF + 500, mask: curM });
  return segs;
}

function normalizeSegs(segs, startF, endF) {
  const cleaned = [];
  let prevEnd = startF;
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

// Target: pass CP0 + CP1 and reach x >= 245 (wallride approach!) as EARLY, FAST, and INSIDE (+Z) as possible!
function evalToX245(sim, carId, baseSnap, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp0F = -1, cp0Z = 0, cp0V = 0;
  let cp1F = -1, cp1Z = 0, cp1V = 0;
  let x245F = -1, x245Z = 0, x245V = 0;
  let minY = 999;
  let maxImp = 0;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.25) break;
    if (s.nextCheckpointIndex >= 1 && cp0F === -1) {
      cp0F = s.frames; cp0Z = z; cp0V = s.speedKmh;
    }
    if (s.nextCheckpointIndex >= 2 && cp1F === -1) {
      cp1F = s.frames; cp1Z = z; cp1V = s.speedKmh;
    }
    if (cp1F > 0) {
      if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
      if (x >= 245 && y >= 14.5 && y <= 22.0) {
        x245F = s.frames;
        x245Z = z;
        x245V = s.speedKmh;
        break;
      }
    }
  }
  if (x245F < 0 || minY < 0.25) return { score: 1e9, cp0F, cp1F, x245F };
  // Wallride entry is around [280, 20, -220]. At x=245, closer to z=-235 and higher speed is HUGE!
  const zPen = Math.max(0, -235 - x245Z) * 5.0; // each 10m wider costs ~50ms
  const spdBonus = (x245V - 240) * 5.0;        // each +10 km/h entering wallride saves ~50ms!
  const impPen = maxImp > 20 ? (maxImp - 20) * 2.0 : 0;
  const score = x245F + zPen - spdBonus + impPen;
  return { score, cp0F, cp0Z, cp0V, cp1F, cp1Z, cp1V, x245F, x245Z, x245V, minY };
}

function mutateSegs(segs, startF, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  let activeLen = out.length;
  for (let i = 0; i < out.length; i++) {
    if (out[i].fEnd >= bestF + 50) { activeLen = i + 1; break; }
  }
  const nOps = rng() < 0.45 ? 1 : rng() < 0.80 ? 2 : 3 + Math.floor(rng() * 3);

  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.42 && activeLen >= 2) {
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [2, 5, 12, 30, 75, 180, 350];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? startF + 1 : out[idx - 1].fEnd + 1;
      const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 200;
      if (hi > lo) out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
    } else if (r < 0.62 && activeLen >= 1) {
      const t0 = startF + Math.floor(rng() * Math.max(50, bestF - startF - 50));
      const dur = 15 + Math.floor(rng() * 450);
      const t1 = Math.min(bestF + 100, t0 + dur);
      const newMask = rng() < 0.4 ? 1 : STEER_MASKS[Math.floor(rng() * STEER_MASKS.length)];
      const rebuilt = [];
      let prev = startF, inserted = false;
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
    } else if (r < 0.80 && activeLen >= 1) {
      const idx = Math.floor(rng() * activeLen);
      const segStart = idx === 0 ? startF : out[idx - 1].fEnd;
      const segEnd = Math.min(out[idx].fEnd, bestF);
      const span = segEnd - segStart;
      if (span >= 10) {
        const dur = Math.min(span - 4, 6 + Math.floor(rng() * Math.min(220, span - 4)));
        const pStart = segStart + Math.floor(rng() * (span - dur));
        const pEnd = pStart + dur;
        const pool = rng() < 0.7 ? STEER_MASKS : VALID_MASKS;
        const newMask = pool[Math.floor(rng() * pool.length)];
        if (newMask !== out[idx].mask) {
          const origMask = out[idx].mask, origEnd = out[idx].fEnd;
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
  return normalizeSegs(out, startF, bestF + 500);
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(RNG_SALT * 997 + wid * 7919 + 29);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);

  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) {
    sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1, MAX_FRAME);
  }
  const baseSnap = sim.snapshot();

  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let bestRes = evalToX245(sim, carId, baseSnap, START_FRAME, bestSegs, MAX_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "update" && msg.score < bestRes.score) {
      bestRes = { score: msg.score, x245F: msg.x245F };
      bestSegs = msg.segs;
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 30; b++) {
      const cutoff = Math.min(MAX_FRAME, (bestRes.x245F > 0 ? bestRes.x245F : MAX_FRAME) + 250);
      const cand = mutateSegs(bestSegs, START_FRAME, bestRes.x245F > 0 ? bestRes.x245F : MAX_FRAME, rng);
      const res = evalToX245(sim, carId, baseSnap, START_FRAME, cand, cutoff);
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
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const prefixRec = new ReplayRecorder();
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim.step(carId, c, 1, MAX_FRAME);
    prefixRec.recordFrame(c);
  }
  const baseSnap = sim.snapshot();
  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let bestRes = evalToX245(sim, carId, baseSnap, START_FRAME, bestSegs, MAX_FRAME);

  console.log(
    `[Master] Summer 2 S1+S2->x245 | startF=${START_FRAME} | init CP0=${(bestRes.cp0F/1000).toFixed(3)}s | ` +
    `CP1=${(bestRes.cp1F/1000).toFixed(3)}s (z=${bestRes.cp1Z?.toFixed(1)}) | ` +
    `x245=${(bestRes.x245F/1000).toFixed(3)}s (z=${bestRes.x245Z?.toFixed(1)}, ${bestRes.x245V?.toFixed(1)}km/h) | score=${bestRes.score.toFixed(1)}`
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
      if (msg.type === "pb" && msg.score < bestRes.score - 0.1) {
        const fullRec = prefixRec.clone();
        const vRes = evalToX245(sim, carId, baseSnap, START_FRAME, msg.segs, msg.x245F + 10, fullRec);
        if (vRes.score < bestRes.score - 0.1) {
          bestRes = vRes;
          bestSegs = msg.segs;
          const ser = fullRec.serialize();
          fs.writeFileSync(path.join(OUT_DIR, `x245_${(vRes.x245F/1000).toFixed(3)}s.replay`), ser);
          fs.writeFileSync(path.join(OUT_DIR, "x245_latest.replay"), ser);
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[${elapsed}s] ★ PB: CP0=${(vRes.cp0F/1000).toFixed(3)}s (z=${vRes.cp0Z.toFixed(1)}) | ` +
            `CP1=${(vRes.cp1F/1000).toFixed(3)}s (z=${vRes.cp1Z.toFixed(1)}) | ` +
            `x245=${(vRes.x245F/1000).toFixed(3)}s (z=${vRes.x245Z.toFixed(1)}, ${vRes.x245V.toFixed(1)}km/h) | score=${vRes.score.toFixed(1)} [w${msg.wid}]`
          );
          for (const ow of workers) {
            if (ow.connected) {
              try { ow.send({ type: "update", score: bestRes.score, x245F: bestRes.x245F, segs: bestSegs }); } catch {}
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
            `BEST CP0=${(bestRes.cp0F/1000).toFixed(3)}s | CP1=${(bestRes.cp1F/1000).toFixed(3)}s | ` +
            `x245=${(bestRes.x245F/1000).toFixed(3)}s (z=${bestRes.x245Z.toFixed(1)}, ${bestRes.x245V.toFixed(1)} km/h)`
          );
          process.exit(0);
        }
      }
    });
  }
}

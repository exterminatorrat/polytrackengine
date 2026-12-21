import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer2.track");

const SEED_PATH = process.argv[2];
const START_FRAME = Number(process.argv[3] || 0);
const N_PROCS = Number(process.argv[4] || 8);
const DURATION_SEC = Number(process.argv[5] || 180);
const OUT_DIR = process.argv[6] || path.join(REPO, "runs/summer2_tas");
const RNG_SALT = Number(process.argv[7] || 101);
const MAX_FRAME = 20000;

// 1=W, 3=W+R, 9=W+L, 5=W+S, 7=W+R+S, 13=W+L+S, 6=S+R (lift-off drift!), 12=S+L, 0=coast, 2=R, 8=L, 4=S
const VALID_MASKS = [1, 3, 9, 5, 7, 13, 6, 12, 0, 2, 8, 4];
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

function evalFrameLap(sim, carId, baseSnap, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let finishF = -1;
  let finV = 0;
  let cp0F = -1;
  let cp1F = -1;
  let minY = 999;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { y } = s.position;
    if (y < minY) minY = y;
    if (y < 0.25) break; // fell onto green ground plane
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) cp0F = f + 1;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (s.hasFinished) {
      finishF = s.finishFrames ?? f + 1;
      finV = s.speedKmh;
      break;
    }
  }
  return { finishF, finV, cp0F, cp1F, minY };
}

function mutateSegs(segs, startF, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  // Only mutate segments that end before bestF + 50
  let activeLen = out.length;
  for (let i = 0; i < out.length; i++) {
    if (out[i].fEnd >= bestF + 50) {
      activeLen = i + 1;
      break;
    }
  }
  const nOps = rng() < 0.55 ? 1 : rng() < 0.85 ? 2 : 3 + Math.floor(rng() * 3);

  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.28 && activeLen >= 2) {
      // Ripple-shift: edit duration of segment idx and ripple ALL downstream segments by +delta!
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [1, 2, 4, 8, 15, 30, 60];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const prevEnd = idx === 0 ? startF : out[idx - 1].fEnd;
      const newEnd = Math.max(prevEnd + 1, out[idx].fEnd + delta);
      const actualDelta = newEnd - out[idx].fEnd;
      if (actualDelta !== 0) {
        for (let j = idx; j < out.length; j++) out[j].fEnd = Math.max(startF + 1, out[j].fEnd + actualDelta);
      }
    } else if (r < 0.56 && activeLen >= 2) {
      // Shift a boundary without rippling downstream frames
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [1, 2, 4, 8, 15, 30, 60, 120, 250];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? startF + 1 : out[idx - 1].fEnd + 1;
      const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 200;
      if (hi > lo) {
        out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
      }
    } else if (r < 0.70 && activeLen >= 1) {
      // Window flatten/straighten: replace a range [t0, t1] with a clean mask (breaks wide arcs & jitter!)
      const t0 = startF + Math.floor(rng() * Math.max(50, bestF - startF - 50));
      const dur = 20 + Math.floor(rng() * 500);
      const t1 = Math.min(bestF + 100, t0 + dur);
      const newMask = rng() < 0.5 ? 1 : STEER_MASKS[Math.floor(rng() * STEER_MASKS.length)];
      const rebuilt = [];
      let prev = startF;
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
      // Insert a micro-pulse (steer or drift or coast) inside an existing segment
      const idx = Math.floor(rng() * activeLen);
      const segStart = idx === 0 ? startF : out[idx - 1].fEnd;
      const segEnd = Math.min(out[idx].fEnd, bestF);
      const span = segEnd - segStart;
      if (span >= 12) {
        const dur = Math.min(span - 4, 5 + Math.floor(rng() * Math.min(180, span - 4)));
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
    } else if (r < 0.88 && activeLen >= 1) {
      // Flip a segment's control mask
      const idx = Math.floor(rng() * activeLen);
      const pool = rng() < 0.65 ? STEER_MASKS : VALID_MASKS;
      out[idx].mask = pool[Math.floor(rng() * pool.length)];
    } else if (activeLen >= 3) {
      // Prune a short segment (absorb into neighbor)
      const idx = 1 + Math.floor(rng() * (activeLen - 2));
      out[idx].mask = rng() < 0.5 ? out[idx - 1].mask : out[idx + 1].mask;
    }
  }
  return normalizeSegs(out, startF, bestF + 500);
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(RNG_SALT * 997 + wid * 7919 + 13);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);

  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) {
    sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1, MAX_FRAME);
  }
  const baseSnap = sim.snapshot();

  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  const initRes = evalFrameLap(sim, carId, baseSnap, START_FRAME, bestSegs, MAX_FRAME);
  let bestF = initRes.finishF > 0 ? initRes.finishF : MAX_FRAME;
  let bestV = initRes.finV;

  process.on("message", (msg) => {
    if (msg.type === "update" && (msg.finishF < bestF || (msg.finishF === bestF && msg.finV > bestV))) {
      bestF = msg.finishF;
      bestV = msg.finV;
      bestSegs = msg.segs;
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    // Yield occasionally so IPC messages are processed
    for (let batch = 0; batch < 25; batch++) {
      const cand = mutateSegs(bestSegs, START_FRAME, bestF, rng);
      const res = evalFrameLap(sim, carId, baseSnap, START_FRAME, cand, bestF + 1);
      evals++;
      if (
        res.finishF > 0 &&
        res.minY >= 0.25 &&
        (res.finishF < bestF || (res.finishF === bestF && res.finV > bestV + 0.05))
      ) {
        bestF = res.finishF;
        bestV = res.finV;
        bestSegs = cand;
        process.send({ type: "pb", wid, finishF: bestF, finV: bestV, cp0F: res.cp0F, cp1F: res.cp1F, segs: bestSegs, evals });
      }
    }
    await new Promise((r) => setImmediate(r));
  }
  process.send({ type: "done", wid, evals });
  process.exit(0);
} else {
  if (!SEED_PATH) {
    console.error("Usage: node scripts/tas/mp_summer2_shredder.mjs <seed.replay> [startFrame=0] [procs=8] [durationSec=180] [outDir] [salt]");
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
  const initSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  const initRes = evalFrameLap(sim, carId, baseSnap, START_FRAME, initSegs, MAX_FRAME);

  let globalBestF = initRes.finishF > 0 ? initRes.finishF : MAX_FRAME;
  let globalBestV = initRes.finV;
  console.log(
    `[Master] Summer 2 Shredder | seed=${path.basename(SEED_PATH)} | startF=${START_FRAME} | ` +
    `init=${(globalBestF / 1000).toFixed(3)}s (${globalBestV.toFixed(1)} km/h) | procs=${N_PROCS} | dur=${DURATION_SEC}s`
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
      if (msg.type === "pb") {
        if (msg.finishF < globalBestF || (msg.finishF === globalBestF && msg.finV > globalBestV + 0.05)) {
          // Re-verify from frame 0 before accepting & saving
          const fullRec = prefixRec.clone();
          const vRes = evalFrameLap(sim, carId, baseSnap, START_FRAME, msg.segs, msg.finishF + 5, fullRec);
          if (vRes.finishF > 0 && vRes.minY >= 0.25 && vRes.finishF <= globalBestF) {
            globalBestF = vRes.finishF;
            globalBestV = vRes.finV;
            const sec = (globalBestF / 1000).toFixed(3);
            const outPath = path.join(OUT_DIR, `summer2_tas_${sec}s.replay`);
            const latestPath = path.join(OUT_DIR, "summer2_tas_latest.replay");
            const serialized = fullRec.serialize();
            fs.writeFileSync(outPath, serialized);
            fs.writeFileSync(latestPath, serialized);
            const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
            console.log(
              `[${elapsed}s] ★ NEW PB: ${sec}s (${globalBestV.toFixed(1)} km/h | ` +
              `cp0=${(vRes.cp0F / 1000).toFixed(3)}s cp1=${(vRes.cp1F / 1000).toFixed(3)}s) ` +
              `[w${msg.wid}, segs=${msg.segs.length}] -> ${path.basename(outPath)}`
            );
            for (const ow of workers) {
              if (ow.connected) {
                try { ow.send({ type: "update", finishF: globalBestF, finV: globalBestV, segs: msg.segs }); } catch {}
              }
            }
          }
        }
      } else if (msg.type === "done") {
        totalEvals += msg.evals;
        doneCount++;
        if (doneCount === N_PROCS) {
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[Master] Finished in ${elapsed}s | totalEvals=${totalEvals.toLocaleString()} | ` +
            `BEST=${(globalBestF / 1000).toFixed(3)}s (${globalBestV.toFixed(1)} km/h)`
          );
          process.exit(0);
        }
      }
    });
  }
}

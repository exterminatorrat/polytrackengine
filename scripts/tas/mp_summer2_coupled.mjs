import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer2_wr_15.155s.replay");
const START_FRAME = Number(process.argv[3] || 6850);
const SPLIT_FRAME = Number(process.argv[4] || 10100);
const N_PROCS = Number(process.argv[5] || 4);
const DURATION_SEC = Number(process.argv[6] || 150);
const OUT_DIR = process.argv[7] || path.join(REPO, "runs/summer2_coupled");
const RNG_SALT = Number(process.argv[8] || 6851);
const MAX_FRAME = 15400;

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

function extractFrameSegs(toggles, startF, endF) {
  const segs = [];
  let curM = -1;
  for (let f = startF; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) {
      if (curM !== -1) segs.push({ fEnd: f, mask: curM });
      curM = m;
    }
  }
  segs.push({ fEnd: endF + 200, mask: curM });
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
    if (fEnd >= endF + 200) break;
  }
  if (cleaned.length === 0) cleaned.push({ fEnd: endF + 200, mask: 1 });
  cleaned[cleaned.length - 1].fEnd = Math.max(cleaned[cleaned.length - 1].fEnd, endF + 200);
  return cleaned;
}

function evalCand(sim, carId, startSnap, startF, segs, cutoffF) {
  sim.restore(startSnap);
  let si = 0;
  let minY = 999, maxImp = 0;
  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const s = sim.step(carId, maskToCtrl(segs[si].mask), 1, cutoffF);
    if (s.position.y < minY) minY = s.position.y;
    if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
    if (minY < 0.25 || maxImp > 5) return { finished: false, finishFrames: 99999, speedKmh: 0 };
    if (s.hasFinished) {
      return { finished: true, finishFrames: s.frames, speedKmh: s.speedKmh, finZ: s.position.z };
    }
  }
  return { finished: false, finishFrames: 99999, speedKmh: 0 };
}

function mutateOneZone(out, startF, bestF, loIdx, hiIdx, rng) {
  if (hiIdx <= loIdx) return;
  const r = rng();
  const idx = loIdx + Math.floor(rng() * (hiIdx - loIdx));
  if (r < 0.42 && idx < out.length - 1) {
    // Ripple-shift
    const scales = [1, 2, 3, 5, 10, 20];
    const scale = scales[Math.floor(rng() * scales.length)];
    const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
    const prevEnd = idx === 0 ? startF : out[idx - 1].fEnd;
    const newEnd = Math.max(prevEnd + 1, out[idx].fEnd + delta);
    const actualDelta = newEnd - out[idx].fEnd;
    if (actualDelta !== 0) {
      for (let j = idx; j < out.length; j++) out[j].fEnd = Math.max(startF + 1, out[j].fEnd + actualDelta);
    }
  } else if (r < 0.80 && idx < out.length - 1) {
    // Boundary shift
    const scales = [1, 2, 3, 5, 10, 20, 40];
    const scale = scales[Math.floor(rng() * scales.length)];
    const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
    const lo = idx === 0 ? startF + 1 : out[idx - 1].fEnd + 1;
    const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 100;
    if (hi > lo) out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
  } else if (r < 0.92) {
    // Flip mask
    const pool = rng() < 0.5 ? STEER_MASKS : VALID_MASKS;
    out[idx].mask = pool[Math.floor(rng() * pool.length)];
  } else if (out.length >= 4 && idx > 0 && idx < out.length - 1) {
    // Delete segment
    out.splice(idx, 1);
  }
}

function mutateCoupled(segs, startF, splitF, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  let splitIdx = out.findIndex((s) => s.fEnd >= splitF);
  if (splitIdx < 1) splitIdx = Math.min(10, out.length - 1);
  let activeLen = out.findIndex((s) => s.fEnd >= bestF + 20);
  if (activeLen < 0) activeLen = out.length;

  const mode = rng();
  if (mode < 0.45) {
    // Early zone ONLY (1-2 ops in 6850..10100)
    const n = rng() < 0.65 ? 1 : 2;
    for (let i = 0; i < n; i++) mutateOneZone(out, startF, bestF, 0, Math.min(splitIdx, out.length - 1), rng);
  } else if (mode < 0.85) {
    // COUPLED: 1 op in early zone (6850..10100) + 1 op in late zone (10100..15155)
    mutateOneZone(out, startF, bestF, 0, Math.min(splitIdx, out.length - 1), rng);
    const newSplit = out.findIndex((s) => s.fEnd >= splitF);
    const newActive = out.findIndex((s) => s.fEnd >= bestF + 20);
    const lo = newSplit >= 0 ? newSplit : splitIdx;
    const hi = newActive >= 0 ? newActive : out.length;
    mutateOneZone(out, startF, bestF, lo, Math.min(hi, out.length - 1), rng);
  } else {
    // Late zone ONLY (1-2 ops in 10100..15155)
    const n = rng() < 0.6 ? 1 : 2;
    for (let i = 0; i < n; i++) mutateOneZone(out, startF, bestF, splitIdx, Math.min(activeLen, out.length - 1), rng);
  }
  return normalizeSegs(out, startF, MAX_FRAME);
}

if (process.env.IS_WORKER === "1") {
  const wid = Number(process.env.WID || 0);
  const rng = makeRng(RNG_SALT * 997 + wid * 7919 + 17);
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);

  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1, MAX_FRAME);
  const startSnap = sim.snapshot();

  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let bestRes = evalCand(sim, carId, startSnap, START_FRAME, bestSegs, MAX_FRAME);

  process.on("message", (msg) => {
    if (msg.type === "update") {
      if (msg.finishFrames < bestRes.finishFrames || (msg.finishFrames === bestRes.finishFrames && msg.speedKmh > bestRes.speedKmh)) {
        bestRes = { finished: true, finishFrames: msg.finishFrames, speedKmh: msg.speedKmh };
        bestSegs = msg.segs;
      }
    }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0;
  while (Date.now() < endTime) {
    for (let b = 0; b < 25; b++) {
      const cutoff = Math.min(MAX_FRAME, bestRes.finishFrames + 1);
      const cand = mutateCoupled(bestSegs, START_FRAME, SPLIT_FRAME, bestRes.finishFrames, rng);
      const res = evalCand(sim, carId, startSnap, START_FRAME, cand, cutoff);
      evals++;
      if (res.finished && (res.finishFrames < bestRes.finishFrames || (res.finishFrames === bestRes.finishFrames && res.speedKmh > bestRes.speedKmh + 0.05))) {
        bestRes = res;
        bestSegs = cand;
        process.send({ type: "new_best", wid, segs: cand, evals, ...res });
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
  const prefixMasks = new Uint8Array(START_FRAME);
  for (let f = 0; f < START_FRAME; f++) prefixMasks[f] = ctrlToMask(ReplayRecorder.getControlsAtFrame(seedToggles, f));
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, maskToCtrl(prefixMasks[f]), 1, MAX_FRAME);
  const startSnap = sim.snapshot();

  let globalSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let globalRes = evalCand(sim, carId, startSnap, START_FRAME, globalSegs, MAX_FRAME);

  console.log(`[Master] Coupled Zone Shredder | seed=${path.basename(SEED_PATH)} | startF=${START_FRAME} splitF=${SPLIT_FRAME} | init=${(globalRes.finishFrames / 1000).toFixed(3)}s (${globalRes.speedKmh.toFixed(1)} km/h) | procs=${N_PROCS} | dur=${DURATION_SEC}s`);

  function saveFull(segs, finF) {
    const rec = new ReplayRecorder();
    sim.restore(baseSnap);
    let si = 0;
    for (let f = 0; f < finF + 5; f++) {
      let m;
      if (f < START_FRAME) m = prefixMasks[f];
      else {
        while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
        m = segs[si].mask;
      }
      const c = maskToCtrl(m);
      rec.recordFrame(c);
      const s = sim.step(carId, c, 1, finF + 5);
      if (s.hasFinished) {
        const outP = path.join(OUT_DIR, `summer2_coupled_${(s.frames / 1000).toFixed(3)}s.replay`);
        fs.writeFileSync(outP, rec.serialize());
        return { outP, frames: s.frames, speedKmh: s.speedKmh, finZ: s.position.z };
      }
    }
    return null;
  }

  const workers = [];
  let doneCount = 0, totalEvals = 0;
  const t0 = Date.now();

  for (let w = 0; w < N_PROCS; w++) {
    const child = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, IS_WORKER: "1", WID: String(w) },
    });
    workers.push(child);
    child.on("message", (msg) => {
      if (msg.type === "new_best") {
        if (msg.finishFrames < globalRes.finishFrames || (msg.finishFrames === globalRes.finishFrames && msg.speedKmh > globalRes.speedKmh + 0.05)) {
          globalRes = msg;
          globalSegs = msg.segs;
          const saved = saveFull(globalSegs, msg.finishFrames);
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(`[${elapsed}s w${msg.wid}] ★ NEW PB: ${(msg.finishFrames / 1000).toFixed(3)}s (${msg.speedKmh.toFixed(1)} km/h | finZ=${msg.finZ?.toFixed(2)} | segs=${globalSegs.length}) -> ${saved?.outP}`);
          for (const wk of workers) wk.send({ type: "update", finishFrames: globalRes.finishFrames, speedKmh: globalRes.speedKmh, segs: globalSegs });
        }
      } else if (msg.type === "done") {
        totalEvals += msg.evals;
        doneCount++;
        if (doneCount === N_PROCS) {
          console.log(`[Master] Done in ${((Date.now() - t0) / 1000).toFixed(1)}s | evals=${totalEvals} | BEST=${(globalRes.finishFrames / 1000).toFixed(3)}s (${globalRes.speedKmh.toFixed(1)} km/h)`);
          process.exit(0);
        }
      }
    });
  }
}

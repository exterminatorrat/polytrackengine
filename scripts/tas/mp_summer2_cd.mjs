import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");

const MODE = process.argv[2] || "s3"; // "s3" | "loop"
const SEED_PATH = process.argv[3] || path.join(REPO, "replays/summer2_wr_15.155s.replay");
const START_FRAME = Number(process.argv[4] || (MODE === "loop" ? 0 : 10050));
const N_PROCS = Number(process.argv[5] || 8);
const OUT_DIR = process.argv[6] || path.join(REPO, `runs/summer2_cd_${MODE}`);
const MAX_PASSES = Number(process.argv[7] || 10);
const MAX_FRAME = MODE === "loop" ? 7100 : 15300;
const TARGET_Z = -198.87;

function ctrlToMask(c) {
  return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
}
function maskToCtrl(m) {
  return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false };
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

function evalS3(sim, carId, startSnap, startF, segs, cutoffF) {
  sim.restore(startSnap);
  let si = 0;
  let minY = 999, maxImp = 0;
  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const s = sim.step(carId, maskToCtrl(segs[si].mask), 1, cutoffF);
    if (s.position.y < minY) minY = s.position.y;
    if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
    if (minY < 0.25 || maxImp > 5) return { ok: false, score: 1e9 };
    if (s.hasFinished) {
      // Lower score is better: primary finishFrames, tie-break higher speedKmh
      const score = s.frames - s.speedKmh * 0.001;
      return { ok: true, score, finishFrames: s.frames, speedKmh: s.speedKmh, finZ: s.position.z };
    }
  }
  return { ok: false, score: 1e9 };
}

function evalLoop(sim, carId, startSnap, startF, segs, cutoffF) {
  sim.restore(startSnap);
  let si = 0;
  let reachedTop = false;
  let crossF = -1, crossX = 0, crossV = 0, crossFx = 0;
  let minY = 999, maxImp = 0;
  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const s = sim.step(carId, maskToCtrl(segs[si].mask), 1, cutoffF);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
    if (minY < 0.25 || maxImp > 5) break;
    if (y > 68) reachedTop = true;
    if (reachedTop && y < 36.2 && z <= TARGET_Z && x >= -1.0 && x <= 7.0) {
      crossF = s.frames;
      crossX = x;
      crossV = s.speedKmh;
      const q = s.quaternion;
      crossFx = 2 * (q.x * q.z + q.w * q.y);
      break;
    }
  }
  if (crossF < 0 || minY < 0.25 || maxImp > 5) return { ok: false, score: 1e9 };
  const xPen = Math.abs(crossX - 2.62) * 10.0;
  const fxPen = Math.max(0, 0.431 - crossFx) * 400.0 + Math.max(0, crossFx - 0.465) * 100.0;
  const spdBonus = (crossV - 304.0) * 3.5;
  const score = crossF + xPen + fxPen - spdBonus;
  return { ok: true, score, crossF, crossX, crossV, crossFx };
}

function buildCandidates(segs, startF, activeEndF, mode) {
  const cands = [];
  let activeLen = segs.findIndex((s) => s.fEnd >= activeEndF + 10);
  if (activeLen < 0) activeLen = segs.length;

  const bDeltas = mode === "loop"
    ? [-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32]
    : [-12, -6, -3, -2, -1, 1, 2, 3, 6, 12];
  const rDeltas = mode === "loop"
    ? [-16, -8, -4, -2, -1, 1, 2, 4, 8, 16]
    : [-6, -3, -2, -1, 1, 2, 3, 6];
  const altMasks = mode === "loop" ? [1, 3, 9] : [1, 3, 6, 7, 2];

  for (let i = 0; i < activeLen - 1; i++) {
    const lo = i === 0 ? startF + 1 : segs[i - 1].fEnd + 1;
    const hi = i + 1 < segs.length ? segs[i + 1].fEnd - 1 : activeEndF + 100;

    // 1. Boundary shifts
    for (const d of bDeltas) {
      const nf = segs[i].fEnd + d;
      if (nf >= lo && nf <= hi && nf !== segs[i].fEnd) {
        const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
        out[i].fEnd = nf;
        cands.push({ desc: `b[${i}]${d > 0 ? "+" : ""}${d}`, segs: normalizeSegs(out, startF, MAX_FRAME) });
      }
    }

    // 2. Ripple shifts
    for (const d of rDeltas) {
      const prevEnd = i === 0 ? startF : segs[i - 1].fEnd;
      const nf = segs[i].fEnd + d;
      if (nf > prevEnd) {
        const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
        for (let j = i; j < out.length; j++) out[j].fEnd = Math.max(startF + 1, out[j].fEnd + d);
        cands.push({ desc: `r[${i}]${d > 0 ? "+" : ""}${d}`, segs: normalizeSegs(out, startF, MAX_FRAME) });
      }
    }

    // 3. Delete segment i
    if (i > 0 && activeLen >= 3) {
      const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
      out.splice(i, 1);
      cands.push({ desc: `del[${i}]`, segs: normalizeSegs(out, startF, MAX_FRAME) });
    }

    // 4. Replace mask
    for (const m of altMasks) {
      if (m !== segs[i].mask) {
        const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
        out[i].mask = m;
        cands.push({ desc: `m[${i}]=${m}`, segs: normalizeSegs(out, startF, MAX_FRAME) });
      }
    }
  }
  return cands;
}

if (process.env.IS_WORKER === "1") {
  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1, MAX_FRAME);
  const startSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "eval_batch") {
      let best = { ok: false, score: 1e9, desc: null, segs: null };
      for (const c of msg.cands) {
        const res = MODE === "loop"
          ? evalLoop(sim, carId, startSnap, START_FRAME, c.segs, msg.cutoff)
          : evalS3(sim, carId, startSnap, START_FRAME, c.segs, msg.cutoff);
        if (res.ok && res.score < best.score) {
          best = { ...res, desc: c.desc, segs: c.segs };
        }
      }
      process.send({ type: "batch_result", best, count: msg.cands.length });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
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

  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let bestRes = MODE === "loop"
    ? evalLoop(sim, carId, startSnap, START_FRAME, bestSegs, MAX_FRAME)
    : evalS3(sim, carId, startSnap, START_FRAME, bestSegs, MAX_FRAME);

  console.log(`=== Deterministic CD Sweeper (mode=${MODE}, ${N_PROCS} cores, startF=${START_FRAME}) ===`);
  console.log(`Seed: ${SEED_PATH} | segs=${bestSegs.length} | init:`, bestRes);

  // Spawn workers
  const workers = [];
  await Promise.all(
    Array.from({ length: N_PROCS }, (_, w) => new Promise((resolve) => {
      const child = fork(__filename, process.argv.slice(2), { env: { ...process.env, IS_WORKER: "1", WID: String(w) } });
      workers.push(child);
      child.once("message", (m) => { if (m.type === "ready") resolve(); });
    }))
  );

  function saveReplay(segs, res) {
    const rec = new ReplayRecorder();
    sim.restore(baseSnap);
    let si = 0;
    const endF = MODE === "loop" ? (res.crossF + 100) : (res.finishFrames + 5);
    for (let f = 0; f < endF; f++) {
      let m;
      if (f < START_FRAME) m = prefixMasks[f];
      else {
        while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
        m = segs[si].mask;
      }
      const c = maskToCtrl(m);
      rec.recordFrame(c);
      const s = sim.step(carId, c, 1, endF);
      if (MODE === "s3" && s.hasFinished) break;
    }
    const fname = MODE === "loop"
      ? `loop_cd_${(res.crossF / 1000).toFixed(3)}s.replay`
      : `s3_cd_${(res.finishFrames / 1000).toFixed(3)}s.replay`;
    const p = path.join(OUT_DIR, fname);
    fs.writeFileSync(p, rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "latest.replay"), rec.serialize());
    return p;
  }

  const t0 = Date.now();
  for (let pass = 1; pass <= MAX_PASSES; pass++) {
    const activeEnd = MODE === "loop" ? bestRes.crossF : bestRes.finishFrames;
    const cutoff = MODE === "loop" ? Math.min(MAX_FRAME, activeEnd + 60) : Math.min(MAX_FRAME, activeEnd + 1);
    const cands = buildCandidates(bestSegs, START_FRAME, activeEnd, MODE);
    const chunkSize = Math.ceil(cands.length / N_PROCS);
    const results = await Promise.all(
      workers.map((wk, i) => new Promise((resolve) => {
        const slice = cands.slice(i * chunkSize, (i + 1) * chunkSize);
        wk.once("message", (m) => resolve(m.best));
        wk.send({ type: "eval_batch", cands: slice, cutoff });
      }))
    );
    let passBest = { ok: false, score: 1e9 };
    for (const r of results) {
      if (r && r.ok && r.score < passBest.score) passBest = r;
    }
    const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
    if (passBest.ok && passBest.score < bestRes.score - 1e-4) {
      bestRes = passBest;
      bestSegs = passBest.segs;
      const saved = saveReplay(bestSegs, bestRes);
      if (MODE === "loop") {
        console.log(`[pass ${pass} @ ${elapsed}s] ★ IMPROVED (${passBest.desc}): score=${bestRes.score.toFixed(2)} f=${(bestRes.crossF/1000).toFixed(3)}s x=${bestRes.crossX.toFixed(2)} v=${bestRes.crossV.toFixed(1)} fx=${bestRes.crossFx.toFixed(3)} segs=${bestSegs.length} -> ${saved}`);
      } else {
        console.log(`[pass ${pass} @ ${elapsed}s] ★ IMPROVED (${passBest.desc}): FIN=${(bestRes.finishFrames/1000).toFixed(3)}s v=${bestRes.speedKmh.toFixed(1)} finZ=${bestRes.finZ?.toFixed(2)} segs=${bestSegs.length} -> ${saved}`);
      }
    } else {
      console.log(`[pass ${pass} @ ${elapsed}s] Converged (${cands.length} cands tested, no further single-op improvement).`);
      break;
    }
  }
  for (const wk of workers) wk.send({ type: "exit" });
  process.exit(0);
}

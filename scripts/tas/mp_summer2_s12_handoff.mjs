import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const TRACK_PATH = path.join(REPO, "vendor/polytrack/0.6.3/tracks/official/summer2.track");
const TAIL_PATH = path.join(REPO, "replays/summer2_wr_latest.replay");
const TAIL_JOIN_F = 10065;

const SEED_PATH = process.argv[2] || path.join(REPO, "runs/summer2_9517/prefix_9517.replay");
const START_FRAME = Number(process.argv[3] || 6600);
const N_PROCS = Number(process.argv[4] || 8);
const DURATION_SEC = Number(process.argv[5] || 120);
const OUT_DIR = process.argv[6] || path.join(REPO, "runs/summer2_s12_handoff");
const RNG_SALT = Number(process.argv[7] || 10072);
const MAX_FRAME = 10200;

// Target handoff matching 15.165s @ f=10072:
// pos=(237.36, 15.35, -286.92) v=265.6 fx=0.981 fz=0.192
const TARGET_X = 237.36;
const TARGET_Z = -286.92;
const TARGET_FZ = 0.192;
const TARGET_V = 265.6;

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
  if (cleaned.length === 0) cleaned.push({ fEnd: endF + 200, mask: 3 });
  cleaned[cleaned.length - 1].fEnd = Math.max(cleaned[cleaned.length - 1].fEnd, endF + 200);
  return cleaned;
}

function evalHandoff(sim, carId, startSnap, startF, segs, cutoffF = MAX_FRAME) {
  sim.restore(startSnap);
  let si = 0;
  let crossF = -1, crossX = 0, crossY = 0, crossZ = 0, crossV = 0, crossFz = 0;
  let cp0 = -1, cp1 = -1;
  let minY = 999, maxImp = 0;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const s = sim.step(carId, maskToCtrl(segs[si].mask), 1, cutoffF);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (s.maxImpulse > maxImp) maxImp = s.maxImpulse;
    if (y < 0.25 || maxImp > 5) break;
    if (cp0 < 0 && s.lastCheckpointIndex >= 0) cp0 = s.frames;
    if (cp1 < 0 && s.lastCheckpointIndex >= 1) cp1 = s.frames;
    if (x >= TARGET_X && z < -250) {
      crossF = s.frames;
      crossX = x; crossY = y; crossZ = z;
      crossV = s.speedKmh;
      const q = s.quaternion;
      crossFz = 1 - 2 * (q.x * q.x + q.y * q.y);
      break;
    }
  }
  if (crossF < 0 || minY < 0.25 || maxImp > 5) return { score: 1e9, crossF: -1 };
  const zPen = Math.abs(crossZ - TARGET_Z) * 20.0;
  const fzPen = Math.abs(crossFz - TARGET_FZ) * 220.0;
  const spdBonus = (crossV - TARGET_V) * 3.5;
  const score = crossF + zPen + fzPen - spdBonus;
  return { score, crossF, cp0, cp1, crossX, crossY, crossZ, crossV, crossFz };
}

function mutateSegs(segs, startF, bestF, rng) {
  const out = segs.map((s) => ({ fEnd: s.fEnd, mask: s.mask }));
  let activeLen = out.length;
  for (let i = 0; i < out.length; i++) {
    if (out[i].fEnd >= bestF + 20) { activeLen = i + 1; break; }
  }
  const nOps = rng() < 0.45 ? 1 : rng() < 0.80 ? 2 : 3;

  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.35 && activeLen >= 2) {
      // Ripple-shift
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
    } else if (r < 0.70 && activeLen >= 2) {
      // Boundary shift
      const idx = Math.floor(rng() * (activeLen - 1));
      const scales = [1, 2, 4, 8, 15, 30, 60];
      const scale = scales[Math.floor(rng() * scales.length)];
      const delta = Math.round((rng() * 2 - 1) * scale) || (rng() < 0.5 ? 1 : -1);
      const lo = idx === 0 ? startF + 1 : out[idx - 1].fEnd + 1;
      const hi = idx + 1 < out.length ? out[idx + 1].fEnd - 1 : bestF + 100;
      if (hi > lo) out[idx].fEnd = Math.max(lo, Math.min(hi, out[idx].fEnd + delta));
    } else if (r < 0.82 && activeLen >= 1) {
      // Flip mask
      const idx = Math.floor(rng() * activeLen);
      const pool = rng() < 0.55 ? STEER_MASKS : VALID_MASKS;
      out[idx].mask = pool[Math.floor(rng() * pool.length)];
    } else if (r < 0.94 && activeLen >= 1) {
      // Insert micro-pulse
      const idx = Math.floor(rng() * activeLen);
      const segStart = idx === 0 ? startF : out[idx - 1].fEnd;
      const segEnd = Math.min(out[idx].fEnd, bestF);
      const span = segEnd - segStart;
      if (span >= 12) {
        const dur = Math.min(span - 4, 4 + Math.floor(rng() * Math.min(120, span - 4)));
        const pStart = segStart + Math.floor(rng() * (span - dur));
        const pEnd = pStart + dur;
        const pool = rng() < 0.55 ? STEER_MASKS : VALID_MASKS;
        const newMask = pool[Math.floor(rng() * pool.length)];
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
      const idx = 1 + Math.floor(rng() * (activeLen - 2));
      out.splice(idx, 1);
      activeLen = out.length;
    }
  }
  return normalizeSegs(out, startF, MAX_FRAME);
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
  const startSnap = sim.snapshot();

  let bestSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let bestRes = evalHandoff(sim, carId, startSnap, START_FRAME, bestSegs, MAX_FRAME);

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
      const cand = mutateSegs(bestSegs, START_FRAME, bestRes.crossF > 0 ? bestRes.crossF : MAX_FRAME, rng);
      const res = evalHandoff(sim, carId, startSnap, START_FRAME, cand, cutoff);
      evals++;
      if (res.score < bestRes.score - 0.05) {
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
  const tailToggles = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());
  const tailMasks = new Uint8Array(16000);
  for (let f = 0; f < 16000; f++) tailMasks[f] = ctrlToMask(ReplayRecorder.getControlsAtFrame(tailToggles, f));

  const prefixMasks = new Uint8Array(START_FRAME);
  for (let f = 0; f < START_FRAME; f++) prefixMasks[f] = ctrlToMask(ReplayRecorder.getControlsAtFrame(seedToggles, f));

  for (let f = 0; f < START_FRAME; f++) sim.step(carId, maskToCtrl(prefixMasks[f]), 1, MAX_FRAME);
  const startSnap = sim.snapshot();

  let globalSegs = extractFrameSegs(seedToggles, START_FRAME, MAX_FRAME);
  let globalRes = evalHandoff(sim, carId, startSnap, START_FRAME, globalSegs, MAX_FRAME);
  let bestFullFin = 99999;

  console.log(`=== S1+S2 Handoff Optimizer (${N_PROCS} cores, ${DURATION_SEC}s, startF=${START_FRAME}) ===`);
  console.log(`Seed: ${SEED_PATH}`);
  console.log(`Initial: score=${globalRes.score.toFixed(1)} crossF=${globalRes.crossF} z=${globalRes.crossZ?.toFixed(2)} fz=${globalRes.crossFz?.toFixed(3)} v=${globalRes.crossV?.toFixed(1)} segs=${globalSegs.length}`);

  function testSpliceAndSave(segs, crossF) {
    // Save prefix replay
    const rec = new ReplayRecorder();
    sim.restore(baseSnap);
    let si = 0;
    for (let f = 0; f < crossF + 100; f++) {
      let m;
      if (f < START_FRAME) m = prefixMasks[f];
      else {
        while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
        m = segs[si].mask;
      }
      const c = maskToCtrl(m);
      rec.recordFrame(c);
      sim.step(carId, c, 1, crossF + 100);
    }
    fs.writeFileSync(path.join(OUT_DIR, "handoff_latest.replay"), rec.serialize());

    // Quick splice test onto 15.165s tail around f=10072
    sim.restore(baseSnap);
    si = 0;
    for (let f = 0; f < crossF - 10; f++) {
      let m;
      if (f < START_FRAME) m = prefixMasks[f];
      else {
        while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
        m = segs[si].mask;
      }
      sim.step(carId, maskToCtrl(m), 1, 16000);
    }
    const snapJoin = sim.snapshot();
    for (let dt = -6; dt <= 6; dt += 2) {
      sim.restore(snapJoin);
      let sIdx = si;
      for (let f = crossF - 10; f < 15250; f++) {
        let m;
        if (f < crossF) {
          while (sIdx < segs.length - 1 && f >= segs[sIdx].fEnd) sIdx++;
          m = segs[sIdx].mask;
        } else {
          m = tailMasks[TAIL_JOIN_F + dt + (f - crossF)];
        }
        const s = sim.step(carId, maskToCtrl(m), 1, 15250);
        if (s.hasFinished) {
          if (s.frames < bestFullFin) {
            bestFullFin = s.frames;
            // Record verified full lap from frame 0
            const frec = new ReplayRecorder();
            sim.restore(baseSnap);
            let fsi = 0;
            for (let ff = 0; ff < s.frames + 5; ff++) {
              let fm;
              if (ff < START_FRAME) fm = prefixMasks[ff];
              else if (ff < crossF) {
                while (fsi < segs.length - 1 && ff >= segs[fsi].fEnd) fsi++;
                fm = segs[fsi].mask;
              } else {
                fm = tailMasks[TAIL_JOIN_F + dt + (ff - crossF)];
              }
              const fc = maskToCtrl(fm);
              frec.recordFrame(fc);
              const fs2 = sim.step(carId, fc, 1, s.frames + 5);
              if (fs2.hasFinished) {
                const fp = path.join(OUT_DIR, `spliced_${(fs2.frames / 1000).toFixed(3)}s.replay`);
                fs.writeFileSync(fp, frec.serialize());
                console.log(`  >>> FULL LAP SPLICE PB: ${(fs2.frames / 1000).toFixed(3)}s (dt=${dt}, finV=${fs2.speedKmh.toFixed(1)}, finZ=${fs2.position.z.toFixed(2)}) -> ${fp}`);
                break;
              }
            }
          }
          break;
        }
      }
    }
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
        if (msg.score < globalRes.score - 0.05) {
          globalRes = msg;
          globalSegs = msg.segs;
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(`[${elapsed}s w${msg.wid}] score=${msg.score.toFixed(1)} crossF=${msg.crossF} z=${msg.crossZ.toFixed(2)} fz=${msg.crossFz.toFixed(3)} v=${msg.crossV.toFixed(1)} segs=${globalSegs.length}`);
          testSpliceAndSave(globalSegs, msg.crossF);
          for (const wk of workers) wk.send({ type: "update", score: globalRes.score, crossF: globalRes.crossF, segs: globalSegs });
        }
      } else if (msg.type === "done") {
        totalEvals += msg.evals;
        doneCount++;
        if (doneCount === N_PROCS) {
          console.log(`\n=== DONE (${totalEvals} evals in ${((Date.now() - t0) / 1000).toFixed(1)}s) ===`);
          console.log(`Best handoff: crossF=${globalRes.crossF} z=${globalRes.crossZ?.toFixed(2)} fz=${globalRes.crossFz?.toFixed(3)} v=${globalRes.crossV?.toFixed(1)} | bestFullFin=${bestFullFin}`);
          process.exit(0);
        }
      }
    });
  }
}

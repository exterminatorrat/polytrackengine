import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.947s.replay");
const START_FRAME = Number(process.argv[3] || 9400);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const RNG_SALT = Number(process.argv[6] || 101);
const MAX_FRAME = 22300;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 6, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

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

function evalFrameLap(sim, carId, baseSnap, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, cp1F = -1, cp2F = -1, cp2V = 0, minZLeft = 0;
  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
    if (x >= -205 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, minY, cp1F, cp2F, cp2V, minZLeft };
}

function mutateFrameSegs(inSegs, startF, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const idx = Math.floor(rng() * Math.max(1, segs.length - 1));
    if (r < 0.44 && segs.length > 2) {
      // Zero-ripple single boundary tweak!
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 45 : 6));
      const lo = idx === 0 ? startF + 2 : segs[idx - 1].fEnd + 2;
      const hi = idx === segs.length - 2 ? MAX_FRAME : segs[idx + 1].fEnd - 2;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.68 && segs.length > 3) {
      // Local block shift (shifts 2..6 segments together)
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 35 : 5));
      const lo = idx === 0 ? startF + 2 : segs[idx - 1].fEnd + 2;
      const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
      const hi = endK >= segs.length - 1 ? MAX_FRAME : segs[endK].fEnd - 2;
      if (segs[idx].fEnd + df > lo && segs[endK - 1].fEnd + df < hi) {
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.80 && segs.length > 8) {
      // Delete chatter / redundant segment!
      segs.splice(idx, 1);
    } else if (r < 0.90) {
      // Mask flip (bias toward clean full-throttle W/WD/WA)
      segs[idx].mask = rng() < 0.72 ? [1, 3, 9][Math.floor(rng() * 3)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (segs.length < 220) {
      // Insert segment
      const prevF = idx === 0 ? startF : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 12) {
        const mid = Math.round(prevF + (segs[idx].fEnd - prevF) * (0.2 + rng() * 0.6));
        segs.splice(idx, 0, { fEnd: mid, mask: [1, 3, 9, 5, 6][Math.floor(rng() * 5)] });
      }
    }
  }
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].fEnd = s.fEnd;
    else clean.push(s);
  }
  clean[clean.length - 1].fEnd = MAX_FRAME + 500;
  return clean;
}

if (process.env.MP_FRAME_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const initSegs = extractFrameSegs(seedT, START_FRAME, MAX_FRAME);
  const chk = evalFrameLap(sim, carId, baseSnap, START_FRAME, initSegs, MAX_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003) ^ (RNG_SALT * 2654435761)) >>> 0));
  let pool = [initSegs];
  let bestFin = chk.finishF > 0 ? chk.finishF : 22500;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateFrameSegs(parent, START_FRAME, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalFrameLap(sim, carId, baseSnap, START_FRAME, cand, bestFin + 60);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin) {
        bestFin = res.finishF;
        process.send({ type: "pb", segs: cand, res });
      } else if (res.finishF <= bestFin + 15 && (res.cp2V > 249 || res.minZLeft < -141 || res.finZ < 280)) {
        process.send({ type: "diverse", segs: cand, res });
      }
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 200 === 0) {
      process.send({ type: "stats", evals: 200, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const initSegs = extractFrameSegs(seedT, START_FRAME, MAX_FRAME);
  const baseRes = evalFrameLap(sim0, car0, baseSnap, START_FRAME, initSegs, MAX_FRAME);

  console.log(`MP Frame-Based Full-Lap Shredder (${N_PROCS} OS processes!) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${initSegs.length} segs`);
  console.log(`  Baseline: ${(baseRes.finishF/1000).toFixed(3)}s @ ${baseRes.finV.toFixed(1)} | CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)} | finZ=${baseRes.finZ.toFixed(1)}`);

  let bestFin = baseRes.finishF;
  let pool = [{ segs: initSegs, res: baseRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(segs) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalFrameLap(sim0, car0, baseSnap, START_FRAME, segs, MAX_FRAME, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      fs.mkdirSync(path.join(REPO, "runs"), { recursive: true });
      const str = rec.serialize() + "\n";
      const name = `frame_wr_${(v.finishF/1000).toFixed(3)}s.replay`;
      fs.writeFileSync(path.join(REPO, "runs", name), str);
      fs.writeFileSync(path.join(REPO, "runs/best_frame_wr.replay"), str);
      console.log(`  💾 SAVED VERIFIED WR -> runs/${name}!!`);
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_FRAME_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) bestWR=${(bestFin/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb" || msg.type === "diverse") {
        const r = msg.res;
        let improved = false;
        if (r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW FRAME WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | finZ=${r.finZ.toFixed(1)} | segs=${msg.segs.length}`);
          saveWR(msg.segs);
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 14) pool.length = 14;
        if (improved || totalFins % 35 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${(bestFin/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

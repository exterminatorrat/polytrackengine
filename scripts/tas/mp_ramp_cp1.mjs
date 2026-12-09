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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const START_FRAME = Number(process.argv[3] || 3200);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const OUT_DIR = path.join(REPO, "runs/ramp_cp1");

const HOOK_MASKS = [1, 2, 3, 5, 6, 7, 8, 9, 13, 0];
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

function extractSeedSegs(toggles, startF = START_FRAME, endF = 9550) {
  const segs = [];
  let curM = -1;
  for (let f = startF; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) { if (curM !== -1) segs.push({ fEnd: f, mask: curM }); curM = m; }
  }
  segs.push({ fEnd: 9700, mask: curM });
  return segs;
}

function mutateSegs(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const idx = Math.floor(rng() * Math.max(1, segs.length - 1));
    if (r < 0.48 && segs.length > 2) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 90 : 8));
      const lo = idx === 0 ? START_FRAME + 5 : segs[idx - 1].fEnd + 3;
      const hi = idx === segs.length - 2 ? 9500 : segs[idx + 1].fEnd - 3;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.70 && segs.length > 3) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 70 : 6));
      const lo = idx === 0 ? START_FRAME + 5 : segs[idx - 1].fEnd + 3;
      const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
      const hi = endK >= segs.length - 1 ? 9500 : segs[endK].fEnd - 3;
      if (segs[idx].fEnd + df > lo && segs[endK - 1].fEnd + df < hi) {
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.84) {
      segs[idx].mask = rng() < 0.7 ? [1, 3, 9][Math.floor(rng() * 3)] : HOOK_MASKS[Math.floor(rng() * HOOK_MASKS.length)];
    } else if (r < 0.93 && segs.length < 95) {
      const prevF = idx === 0 ? START_FRAME : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 12) {
        segs.splice(idx, 0, { fEnd: Math.round(prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5)), mask: [1, 3, 9, 5, 7][Math.floor(rng() * 5)] });
      }
    } else if (segs.length > 8) {
      segs.splice(idx, 1);
    }
  }
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].fEnd = s.fEnd;
    else clean.push(s);
  }
  clean[clean.length - 1].fEnd = 9700;
  return clean;
}

function evalCp1(sim, carId, baseSnap, segs, cutoffF = 9500, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, cp0F = -1, cp0V = 0, cp1F = -1, cp1V = 0, minY = 999, v5500 = 0, x8000 = 0;
  for (let f = START_FRAME; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 62.0) break;
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (f + 1 === 8000) x8000 = x;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }
  const effCp1 = cp1F > 0 ? cp1F - (cp1V - 350.0) * 1.2 : 99999;
  return { cp0F, cp0V, cp1F, cp1V, minY, v5500, x8000, effCp1 };
}

if (process.env.RCP1_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const seedSegs = extractSeedSegs(seedT, START_FRAME, 9550);
  const initRes = evalCp1(sim, carId, baseSnap, seedSegs, 9600);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [seedSegs];
  let bestCp1 = initRes.cp1F;
  let bestEff = initRes.effCp1;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestCp1 = msg.bestCp1; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateSegs(parent, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalCp1(sim, carId, baseSnap, cand, bestCp1 + 50);
    evals++;
    if (res.cp1F > 0 && res.minY >= 0.22) {
      hits++;
      if (res.cp1F < bestCp1 || res.effCp1 < bestEff + 8) process.send({ type: "hit", segs: cand, res });
    }
    if (evals % 30 === 0) await new Promise(r => setImmediate(r));
    if (evals % 300 === 0) {
      process.send({ type: "stat", evals: 300, hits });
      hits = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();
  const seedSegs = extractSeedSegs(seedT, START_FRAME, 9550);
  const initRes = evalCp1(sim0, car0, baseSnap, seedSegs, 9600);

  console.log(`MP Frame-Based Ramp->CP1 Shredder (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME}->CP1 | ${seedSegs.length} segs`);
  console.log(`  Baseline: CP1=${(initRes.cp1F/1000).toFixed(3)}s @ ${initRes.cp1V.toFixed(1)} | CP0=${(initRes.cp0F/1000).toFixed(3)}s@${initRes.cp0V.toFixed(1)} | v5500=${initRes.v5500.toFixed(1)} | x8000=${initRes.x8000.toFixed(1)}`);

  let bestCp1 = initRes.cp1F, bestEff = initRes.effCp1;
  let pool = [{ segs: seedSegs, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();

  function saveBest(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalCp1(sim0, car0, baseSnap, segs, 9600, rec);
    if (v.cp1F > 0 && v.minY >= 0.22) {
      const w = { up: true, right: false, down: false, left: false, reset: false };
      for (let f = 0; f < 300; f++) { sim0.step(car0, w, 1); rec.recordFrame(w); }
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `cp1_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_ramp_cp1.replay"), str);
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestCp1, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, RCP1_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 3000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) | bestCP1=${(bestCp1/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp1F < bestCp1) {
          bestCp1 = r.cp1F; improved = true;
          console.log(`🏆🏆🏆 NEW RAMP CP1 PB: ${(r.cp1F/1000).toFixed(3)}s @ ${r.cp1V.toFixed(1)} | CP0=${(r.cp0F/1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | v5500=${r.v5500.toFixed(1)} | x8000=${r.x8000.toFixed(1)}`);
          saveBest(msg.segs, `${(r.cp1F/1000).toFixed(3)}s`);
        }
        if (r.effCp1 < bestEff) { bestEff = r.effCp1; improved = true; }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => a.res.effCp1 - b.res.effCp1);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalHits % 45 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestCP1=${(bestCp1/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

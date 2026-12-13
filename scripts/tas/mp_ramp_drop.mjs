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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.934s.replay");
const START_FRAME = Number(process.argv[3] || 3200);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 240);
const OUT_DIR = path.join(REPO, "runs/ramp_drop");

// Masks: W=1, D=2, WD=3, S=4, WS=5, DS=6, WSD=7, A=8, WA=9, WAS=13
const HOOK_MASKS = [1, 2, 3, 5, 6, 7, 8, 9, 13, 0];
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

function randomRampSegs(rng) {
  const f0 = START_FRAME + Math.round(100 + rng() * 550);   // approach to CP0 bevel
  const f1 = f0 + Math.round(60 + rng() * 380);             // curb hook / bevel drop!
  const f2 = f1 + Math.round(60 + rng() * 420);             // pitch-down / ramp catch!
  const f3 = f2 + Math.round(80 + rng() * 600);             // 4-wheel stabilization
  const f4 = f3 + Math.round(150 + rng() * 800);            // downward ramp acceleration
  return [
    { fEnd: f0, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: f1, mask: HOOK_MASKS[Math.floor(rng() * HOOK_MASKS.length)] },
    { fEnd: f2, mask: HOOK_MASKS[Math.floor(rng() * HOOK_MASKS.length)] },
    { fEnd: f3, mask: [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)] },
    { fEnd: f4, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: 7200, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: 8200, mask: [1, 9, 3][Math.floor(rng() * 3)] },
  ];
}

function mutateRamp(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 2)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const idx = Math.floor(rng() * Math.max(1, segs.length - 1));
    if (r < 0.55 && segs.length > 2) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 110 : 12));
      const lo = idx === 0 ? START_FRAME + 10 : segs[idx - 1].fEnd + 4;
      const hi = idx === segs.length - 2 ? 7950 : segs[idx + 1].fEnd - 4;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.80) {
      segs[idx].mask = HOOK_MASKS[Math.floor(rng() * HOOK_MASKS.length)];
    } else if (r < 0.92 && segs.length < 80) {
      const prevF = idx === 0 ? START_FRAME : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 20) {
        segs.splice(idx, 0, { fEnd: Math.round(prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5)), mask: HOOK_MASKS[Math.floor(rng() * HOOK_MASKS.length)] });
      }
    } else if (segs.length > 4) {
      segs.splice(idx, 1);
    }
  }
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].fEnd = s.fEnd;
    else clean.push(s);
  }
  clean[clean.length - 1].fEnd = 8200;
  return clean;
}

// Baseline at f=8000 (21.934s): x=-46.4, y=0.33, z=-14.8, v=305.2 | v5500=175.2 | CP0=4079@186.0
// Hard on-road gate at f=8000: y in [0.22, 0.85], z in [-24, 6], v >= 285 -> guarantees true 4-wheel ramp landing!
function evalRamp(sim, carId, baseSnap, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, cp0F = -1, cp0V = 0, v5500 = 0, x8000 = 999, y8000 = 99, z8000 = 0, v8000 = 0, ok = true;
  for (let f = START_FRAME; f < 8000; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, 8000);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < 0.22 || y > 62.0 || z < -28 || z > 22) { ok = false; break; }
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (f + 1 === 8000) { x8000 = x; y8000 = y; z8000 = z; v8000 = s.speedKmh; }
  }
  if (!ok || cp0F === -1 || y8000 > 0.85 || z8000 < -24 || z8000 > 6 || v8000 < 285 || x8000 > -20) {
    return { ok: false, score: -99999 };
  }
  // 1m further (-x) at 305 km/h (84.7 m/s) = 11.8 ms gained!
  const score = (-46.4 - x8000) * 11.8 + (v8000 - 305.2) * 2.5;
  return { ok: true, score, cp0F, cp0V, v5500, x6500: x8000, y6500: y8000, z6500: z8000, v6500: v8000 };
}

function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }

function extractSeedRampSegs(toggles, startF = START_FRAME, endF = 8000) {
  const segs = [];
  let curM = -1;
  for (let f = startF; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) { if (curM !== -1) segs.push({ fEnd: f, mask: curM }); curM = m; }
  }
  segs.push({ fEnd: 8200, mask: curM });
  return segs;
}

if (process.env.RAMP_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  const seedSegs = extractSeedRampSegs(seedT, START_FRAME, 8000);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [seedSegs];
  let bestScore = 0;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const cand = rng() < 0.08
      ? randomRampSegs(rng)
      : mutateRamp(pool[Math.floor(rng() * pool.length)], rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalRamp(sim, carId, baseSnap, cand);
    evals++;
    if (res.ok) {
      hits++;
      if (res.score > bestScore - 35) process.send({ type: "hit", segs: cand, res });
    }
    if (evals % 40 === 0) await new Promise(r => setImmediate(r));
    if (evals % 500 === 0) {
      process.send({ type: "stat", evals: 500, hits });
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

  console.log(`MP Early 4-Wheel Ramp Drop Explorer (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME}->6500`);
  console.log(`  21.934s Baseline at f=6500: x=64.4, v=238.9, v5500=175.2 (score=0.0)`);

  let bestScore = -9999;
  let pool = [];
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
    evalRamp(sim0, car0, baseSnap, segs, rec);
    fs.writeFileSync(path.join(OUT_DIR, `ramp_${tag}.replay`), rec.serialize() + "\n");
    fs.writeFileSync(path.join(OUT_DIR, "best_ramp.replay"), rec.serialize() + "\n");
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestScore }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, RAMP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 4000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} | bestScore=${bestScore > -9000 ? bestScore.toFixed(1) + "ms" : "-"}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.score > bestScore) {
          bestScore = r.score; improved = true;
          console.log(`🏆🏆🏆 NEW RAMP DROP PB: +${r.score.toFixed(1)}ms | x6500=${r.x6500.toFixed(1)} v6500=${r.v6500.toFixed(1)} | v5500=${r.v5500.toFixed(1)} | CP0=${(r.cp0F/1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | z=${r.z6500.toFixed(1)}`);
          saveBest(msg.segs, `ms${Math.round(r.score)}_v${Math.round(r.v6500)}`);
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => b.res.score - a.res.score);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalHits % 60 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestScore=+${bestScore.toFixed(1)}ms`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

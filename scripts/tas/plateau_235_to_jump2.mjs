import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/bank_220/bank_exit13.167s_v235.6.replay");
const START_FRAME = Number(process.argv[3] || 13100); // right at the left-wall exit (235.6 km/h!)
const N_WORKERS = Number(process.argv[4] || 4);       // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 120);
const MAX_LAUNCH_F = 16000;
const OUT_DIR = path.join(REPO, "runs/plateau_235");

// Plateau + Jump-2 needs mostly W(1), WD(3), WA(9), occasionally WS(5)/WSD(7)/WSA(13)
const MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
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

function randomPlateauPlan(rng) {
  const f1 = 20 + rng() * 450;           // left-wall cruise / early turn-in
  const f2 = f1 + 80 + rng() * 650;      // diagonal sweep across plateau (WD)
  const f3 = f2 + 60 + rng() * 550;      // tighten into right corner CP2 (WD / W)
  const f4 = f3 + 60 + rng() * 450;      // straighten through CP2 onto Jump-2 (W / WA / WD)
  const f5 = f4 + 60 + rng() * 450;      // climb Jump-2 ramp
  const f6 = 3500;
  return [
    { fEnd: f1, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: f2, mask: [3, 1, 7][Math.floor(rng() * 3)] },
    { fEnd: f3, mask: [3, 1, 9][Math.floor(rng() * 3)] },
    { fEnd: f4, mask: [1, 9, 3][Math.floor(rng() * 3)] },
    { fEnd: f5, mask: [1, 9, 3][Math.floor(rng() * 3)] },
    { fEnd: f6, mask: [1, 9, 3][Math.floor(rng() * 3)] },
  ];
}

function mutatePlan(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.45 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 160 : 18);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      const hi = idx === segs.length - 2 ? 2900 : segs[idx + 1].fEnd - 5;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.65 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 120 : 15);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      if (segs[idx].fEnd + df > lo) {
        for (let k = idx; k < segs.length - 1; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.85 ? [1, 3, 9][Math.floor(rng() * 3)] : MASKS[Math.floor(rng() * MASKS.length)];
    } else if (r < 0.94 && segs.length < 18) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 20) {
        segs.splice(idx, 0, { fEnd: prevF + (segs[idx].fEnd - prevF) * (0.2 + rng() * 0.6), mask: [1, 3, 9][Math.floor(rng() * 3)] });
      }
    } else if (segs.length > 4) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 5;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].fEnd < prev + 5) segs[i].fEnd = prev + 5;
    prev = segs[i].fEnd;
  }
  segs[segs.length - 1].fEnd = 3500;
  return segs;
}

function evalPlateau(sim, carId, baseSnap, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchY = 0;
  let maxZ = -999, minY = 999, bestProx = 999;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const dt = f - startF;
    while (si < segs.length - 1 && dt >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_LAUNCH_F);
    if (recordRec) recordRec.recordFrame(c);

    const x = s.position.x, y = s.position.y, z = s.position.z;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 40 || x < -210 || x > -75 || z < -160) break;

    if (cp2F === -1) {
      const dCp2 = Math.hypot(x - (-100), z - (-93));
      if (dCp2 < bestProx) bestProx = dCp2;
      if (s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    } else {
      if (z > maxZ) maxZ = z;
      if (z >= -25.0) {
        if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
          launchF = f + 1; launchV = s.speedKmh; launchX = x; launchY = y;
        }
        break;
      }
    }
  }

  let score = -99999;
  let effLaunch = 99999;
  if (launchF > 0) {
    // Baseline 21.983s WR has launch=15.579s @ 261.6 km/h -> eff=15579
    effLaunch = launchF - (launchV - 261.6) * 7.0;
    score = 100000 - effLaunch;
  } else if (cp2F > 0) {
    score = 20000 + (maxZ + 95) * 150 + cp2V * 20;
  } else {
    score = 10000 - bestProx * 100;
  }
  return { score, effLaunch, cp2F, cp2V, cp2X, launchF, launchV, launchX, launchY, minY };
}

if (!isMainThread) {
  const { wid, startF } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < startF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  let pool = [];
  let bestScore = -99999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    let cand;
    if (pool.length === 0 || rng() < 0.22) cand = randomPlateauPlan(rng);
    else cand = mutatePlan(pool[Math.floor(rng() * pool.length)], rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalPlateau(sim, carId, baseSnap, startF, cand);
    evals++;
    if (res.launchF > 0) hits++;
    if (res.score > bestScore - 300 || res.launchF > 0) {
      parentPort.postMessage({ type: "cand", segs: cand, res });
    }
    if (evals % 500 === 0) {
      parentPort.postMessage({ type: "stat", evals, hits });
      evals = 0; hits = 0;
    }
  }
  parentPort.postMessage({ type: "done", evals, hits });
  process.exit(0);
}

// ===== MAIN THREAD =====
fs.mkdirSync(OUT_DIR, { recursive: true });
const sim0 = await PolyTrackSim.create(ASSET_DIR);
const track0 = sim0.loadTrackFile(TRACK_PATH);
const car0 = sim0.createCar(track0);
const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
const baseSnap = sim0.snapshot();

console.log(`Plateau 235 km/h -> Right-Corner CP2 -> Jump-2 Explorer (${N_WORKERS} cores = ~75% MacBook)`);
console.log(`  Seed: ${path.basename(SEED_PATH)} | f=${START_FRAME} | Target vs 21.983s WR: beat launch=15.579s@261.6 (eff=15579)!`);

let bestScore = -99999;
let bestRes = null;
let bestCp2F = 99999;
let maxLaunchV = 0;
let pool = [];

function saveLaunchReplay(segs, tag) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  evalPlateau(sim0, car0, baseSnap, START_FRAME, segs, rec);
  const wCtrl = { up: true, down: false, left: false, right: false, reset: false };
  for (let f = 0; f < 300; f++) { sim0.step(car0, wCtrl, 1); rec.recordFrame(wCtrl); }
  fs.writeFileSync(path.join(OUT_DIR, `jump2_${tag}.replay`), rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_jump2.replay"), rec.serialize());
}

function rebuildPool(item) {
  pool.push(item);
  const launchers = pool.filter(x => x.res.launchF > 0);
  const src = launchers.length > 0 ? launchers : pool;
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const x of arr.slice(0, k)) {
      const key = `${x.res.launchF}_${x.res.launchV.toFixed(1)}_${Math.round(x.res.score)}`;
      if (!keep.has(key)) keep.set(key, x);
    }
  };
  addTop([...src].sort((a, b) => b.res.score - a.res.score), 16);
  addTop([...launchers].sort((a, b) => b.res.launchV - a.res.launchV), 6);
  pool = Array.from(keep.values());
}

const workers = [];
let totalEvals = 0, totalHits = 0, doneCount = 0;
const t0 = Date.now();
function broadcast() {
  const segsPool = pool.map(p => p.segs);
  for (const w of workers) w.postMessage({ type: "sync", pool: segsPool, bestScore });
}

for (let i = 0; i < N_WORKERS; i++) {
  const w = new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { wid: i, startF: START_FRAME } });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalHits += msg.hits;
      if (totalEvals % 2000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        const bStr = bestRes && bestRes.launchF > 0
          ? `eff=${bestRes.effLaunch.toFixed(1)} launch=${(bestRes.launchF / 1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)} CP2=${(bestRes.cp2F / 1000).toFixed(3)}s@${bestRes.cp2V.toFixed(1)}(x=${bestRes.cp2X.toFixed(1)})`
          : `score=${bestScore.toFixed(0)}`;
        console.log(`[${dt}s] evals=${totalEvals} (${rate}/s) hits=${totalHits} | maxV=${maxLaunchV.toFixed(1)} | bestCP2=${bestCp2F < 99999 ? (bestCp2F / 1000).toFixed(3) + "s" : "-"} | ${bStr}`);
      }
    } else if (msg.type === "cand") {
      const r = msg.res;
      if (r.launchF > 0 && r.launchV > maxLaunchV) maxLaunchV = r.launchV;
      if (r.cp2F > 0 && r.cp2F < bestCp2F) bestCp2F = r.cp2F;
      let improved = false;
      if (r.score > bestScore + 1.0) {
        bestScore = r.score;
        bestRes = r;
        improved = true;
        if (r.launchF > 0) {
          saveLaunchReplay(msg.segs, `eff${Math.round(r.effLaunch)}_v${r.launchV.toFixed(1)}`);
          console.log(
            `★★★ NEW 235-EXIT JUMP2: eff=${r.effLaunch.toFixed(1)} | launch=${(r.launchF / 1000).toFixed(3)}s@${r.launchV.toFixed(1)} (x=${r.launchX.toFixed(1)})` +
            ` | CP2=${(r.cp2F / 1000).toFixed(3)}s@${r.cp2V.toFixed(1)} (x=${r.cp2X.toFixed(1)})`
          );
        }
      }
      rebuildPool({ segs: msg.segs, res: r });
      if (improved || totalHits % 40 === 0) broadcast();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalHits += msg.hits;
      doneCount++;
      if (doneCount === N_WORKERS) {
        console.log(`\nDONE | evals=${totalEvals} hits=${totalHits} | maxV=${maxLaunchV.toFixed(1)} | bestCP2=${(bestCp2F / 1000).toFixed(3)}s`);
        if (bestRes && bestRes.launchF > 0) {
          console.log(`  BEST: eff=${bestRes.effLaunch.toFixed(1)} | launch=${(bestRes.launchF / 1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)} | CP2=${(bestRes.cp2F / 1000).toFixed(3)}s@${bestRes.cp2V.toFixed(1)} (x=${bestRes.cp2X.toFixed(1)})`);
        }
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

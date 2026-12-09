import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const N_WORKERS = Number(process.argv[2] || 4); // 4 cores = ~75% MacBook
const DURATION_SEC = Number(process.argv[3] || 180);
const MAX_F = 6750;
const TARGET_X = 65.0; // lower downhill ramp (current WR: 6.490s @ 238.2 km/h, CP0=4.079s@186.0, v5500=175.2)
const OUT_DIR = path.join(REPO, "runs/clean_start");

// Pure full-throttle masks: W=1, WD=3, WA=9
const MASKS = [1, 3, 9];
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

// Smooth zero-chatter 9-segment opening from f=0:
// 0: initial launch (W/WD)
// 1: smooth right arc toward left curb at x=261, z~+2
// 2: straighten onto left curb (WA / W)
// 3: dead-straight left-curb glide (W)
// 4: smooth 7-deg diagonal turn-in toward right curb bevel (WD)
// 5: straight glide into right curb bevel + CP0 bicycle grind (W)
// 6: crest attitude / early 4-wheel ramp drop (WA / WD / W)
// 7: ramp stabilization (WD / WA / W)
// 8: downhill ramp full-throttle sprint (W)
function randomCleanStart(rng) {
  const f0 = 20 + rng() * 650;
  const f1 = f0 + 250 + rng() * 1100;
  const f2 = f1 + 100 + rng() * 750;
  const f3 = f2 + 150 + rng() * 900;
  const f4 = f3 + 80 + rng() * 650;
  const f5 = f4 + 250 + rng() * 1100;
  const f6 = f5 + 80 + rng() * 650;
  const f7 = f6 + 80 + rng() * 650;
  return [
    { fEnd: f0, mask: rng() < 0.5 ? 1 : 3 },
    { fEnd: f1, mask: 3 },
    { fEnd: f2, mask: rng() < 0.7 ? 9 : 1 },
    { fEnd: f3, mask: 1 },
    { fEnd: f4, mask: rng() < 0.75 ? 3 : 1 },
    { fEnd: f5, mask: 1 },
    { fEnd: f6, mask: [9, 1, 3][Math.floor(rng() * 3)] },
    { fEnd: f7, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: 7000, mask: 1 },
  ];
}

function mutateSegs(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.45 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 220 : 18);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      const hi = idx === segs.length - 2 ? 6400 : segs[idx + 1].fEnd - 5;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.68 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 150 : 15);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      if (segs[idx].fEnd + df > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.84) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = MASKS[Math.floor(rng() * MASKS.length)];
    } else if (r < 0.94 && segs.length < 18) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 30) {
        segs.splice(idx, 0, { fEnd: prevF + (segs[idx].fEnd - prevF) * (0.2 + rng() * 0.6), mask: MASKS[Math.floor(rng() * MASKS.length)] });
      }
    } else if (segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 5;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].fEnd < prev + 5) segs[i].fEnd = prev + 5;
    prev = segs[i].fEnd;
  }
  segs[segs.length - 1].fEnd = 7000;
  return segs;
}

function evalStart(sim, carId, segs, recordRec = null) {
  sim.resetCar(carId);
  let si = 0;
  let cp0F = -1, cp0V = 0, v5500 = 0, x2405 = 999, z2405 = 0;
  let reachF = -1, reachV = 0, reachZ = 0, minX = 999, minY = 999;

  for (let f = 0; f < MAX_F; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_F);
    if (recordRec) recordRec.recordFrame(c);

    const x = s.position.x, y = s.position.y, z = s.position.z;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 75 || z < -25 || z > 32) break;
    if (x < minX) minX = x;
    if (f + 1 === 2405) { x2405 = x; z2405 = z; }
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (cp0F > 0 && x <= TARGET_X) {
      if (Math.abs(z) <= 10.5 && y >= 9.0 && y <= 16.5) {
        reachF = f + 1; reachV = s.speedKmh; reachZ = z;
      }
      break;
    }
  }

  let score = -99999;
  let effRamp = 99999;
  if (reachF > 0) {
    // Baseline 21.957s WR: reachF=6490 @ 238.2 km/h -> effRamp = 6490.0
    effRamp = reachF - (reachV - 238.2) * 5.5;
    score = 50000 - effRamp;
  } else {
    score = (320 - minX) * 20 + (cp0F > 0 ? 5000 + cp0V * 10 : 0);
  }
  return { score, effRamp, cp0F, cp0V, v5500, x2405, z2405, reachF, reachV, reachZ, minY };
}

if (!isMainThread) {
  const { wid } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);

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
    if (pool.length === 0 || rng() < 0.25) cand = randomCleanStart(rng);
    else cand = mutateSegs(pool[Math.floor(rng() * pool.length)], rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalStart(sim, carId, cand);
    evals++;
    if (res.reachF > 0) hits++;
    if (res.score > bestScore - 200 || (res.reachF > 0 && res.v5500 > 188)) {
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

console.log(`Clean Zero-Chatter Start -> Right-Curb -> Early Ramp Drop (${N_WORKERS} cores = ~75% MacBook)`);
console.log(`  Target vs 21.957s WR: beat eff=6490.0 (x65=6.490s@238.2, CP0=4.079s@186.0, v5500=175.2, x@2405=267.4)!`);

let bestScore = -99999;
let bestRes = null;
let bestCp0F = 99999;
let bestV5500 = 0;
let pool = [];

function saveStartReplay(segs, tag) {
  const rec = new ReplayRecorder();
  evalStart(sim0, car0, segs, rec);
  fs.writeFileSync(path.join(OUT_DIR, `start_${tag}.replay`), rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_clean_start.replay"), rec.serialize());
}

function rebuildPool(item) {
  pool.push(item);
  const hits = pool.filter(x => x.res.reachF > 0);
  const src = hits.length > 0 ? hits : pool;
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const x of arr.slice(0, k)) {
      const key = `${x.res.reachF}_${x.res.reachV.toFixed(1)}_${Math.round(x.res.score)}`;
      if (!keep.has(key)) keep.set(key, x);
    }
  };
  addTop([...src].sort((a, b) => b.res.score - a.res.score), 14);
  addTop([...hits].sort((a, b) => b.res.v5500 - a.res.v5500), 6);
  addTop([...hits].sort((a, b) => a.res.cp0F - b.res.cp0F), 4);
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
  const w = new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { wid: i } });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalHits += msg.hits;
      if (totalEvals % 2000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        const bStr = bestRes && bestRes.reachF > 0
          ? `eff=${bestRes.effRamp.toFixed(1)} x65=${(bestRes.reachF / 1000).toFixed(3)}s@${bestRes.reachV.toFixed(1)} CP0=${(bestRes.cp0F / 1000).toFixed(3)}s@${bestRes.cp0V.toFixed(1)} v5500=${bestRes.v5500.toFixed(1)} x2405=${bestRes.x2405.toFixed(1)}`
          : `score=${bestScore.toFixed(0)}`;
        console.log(`[${dt}s] evals=${totalEvals} (${rate}/s) hits=${totalHits} | maxV5500=${bestV5500.toFixed(1)} | bestCP0=${bestCp0F < 99999 ? (bestCp0F / 1000).toFixed(3) + "s" : "-"} | ${bStr}`);
      }
    } else if (msg.type === "cand") {
      const r = msg.res;
      if (r.reachF > 0 && r.v5500 > bestV5500) bestV5500 = r.v5500;
      if (r.cp0F > 0 && r.cp0F < bestCp0F) bestCp0F = r.cp0F;
      let improved = false;
      if (r.score > bestScore + 1.0) {
        bestScore = r.score;
        bestRes = r;
        improved = true;
        if (r.reachF > 0) {
          saveStartReplay(msg.segs, `eff${Math.round(r.effRamp)}_cp0_${(r.cp0F / 1000).toFixed(3)}s`);
          console.log(
            `★★★ NEW CLEAN START: eff=${r.effRamp.toFixed(1)} | x65=${(r.reachF / 1000).toFixed(3)}s@${r.reachV.toFixed(1)} (z=${r.reachZ.toFixed(1)})` +
            ` | CP0=${(r.cp0F / 1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | v5500=${r.v5500.toFixed(1)} | @2405=(${r.x2405.toFixed(1)}, z=${r.z2405.toFixed(1)})`
          );
        }
      }
      rebuildPool({ segs: msg.segs, res: r });
      if (improved || totalHits % 40 === 0) broadcast();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalHits += msg.hits;
      doneCount++;
      if (doneCount === N_WORKERS) {
        console.log(`\nDONE | evals=${totalEvals} hits=${totalHits} | maxV5500=${bestV5500.toFixed(1)} | bestCP0=${(bestCp0F / 1000).toFixed(3)}s`);
        if (bestRes && bestRes.reachF > 0) {
          console.log(`  BEST: eff=${bestRes.effRamp.toFixed(1)} | x65=${(bestRes.reachF / 1000).toFixed(3)}s@${bestRes.reachV.toFixed(1)} | CP0=${(bestRes.cp0F / 1000).toFixed(3)}s@${bestRes.cp0V.toFixed(1)} | v5500=${bestRes.v5500.toFixed(1)}`);
        }
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

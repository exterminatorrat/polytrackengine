import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.451s.replay");
const START_FRAME = Number(process.argv[3] || 3400); // before pre-CP0 right-curb kiss -> full freedom over curb angle, crest roll, and early 4-wheel downhill ramp landing!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% MacBook
const DURATION_SEC = Number(process.argv[5] || 180);
const MAX_RAMP_F = 6800;
const TARGET_X = 65.0; // lower downhill ramp (going in -x direction from x=219 -> x=65, y=55.3 -> y=12.8)
const OUT_DIR = path.join(REPO, "runs/early_ramp");

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractRampSegs(sim, carId, toggles, startF) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_RAMP_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 1 && s.position.x <= TARGET_X) {
      segs.push({ dEnd: arc + 100, mask: curMask });
      break;
    }
  }
  return { segs, startPos, baseSnap };
}

function evalRamp(sim, carId, baseSnap, startPos, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp0F = -1, cp0V = 0, landF = -1, v5500 = 0, reachF = -1, reachV = 0, reachZ = 0, minY = 999;

  for (let f = startF; f < MAX_RAMP_F; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_RAMP_F);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 75 || z < -25 || z > 25) break;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (cp0F > 0 && landF === -1 && f > 4600 && (s.wheelsInContact >= 4 || (s.wheelContactCount >= 4))) {
      landF = f + 1;
    }
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (cp0F > 0 && x <= TARGET_X) {
      // Must be cleanly on-track on the lower downhill ramp
      if (Math.abs(z) <= 10.5 && y >= 9.0 && y <= 16.5) {
        reachF = f + 1; reachV = s.speedKmh; reachZ = z;
      }
      break;
    }
  }
  // Effective time at x=25: reward both earlier arrival AND higher speed (1 km/h ~ 5.5 ms over chicane)
  const effRamp = reachF > 0 ? reachF - (reachV - 230.0) * 5.5 : 99999;
  return { cp0F, cp0V, landF, v5500, reachF, reachV, reachZ, minY, effRamp };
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

function mutateRamp(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.38 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 5.0 : 0.6);
      const lo = idx === 0 ? 0.3 : segs[idx - 1].dEnd + 0.06;
      const hi = idx === segs.length - 2 ? 320.0 : segs[idx + 1].dEnd - 0.06;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.62 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 4.0 : 0.5);
      const lo = idx === 0 ? 0.3 : segs[idx - 1].dEnd + 0.06;
      if (segs[idx].dEnd + dd > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 8));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.80) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.85 ? [1, 3, 9][Math.floor(rng() * 3)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.92 && segs.length < 70) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 0.8) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9][Math.floor(rng() * 3)] });
      }
    } else if (segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.06) segs[i].dEnd = prev + 0.06;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 80, 320);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, seedSegs, startF } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { startPos, baseSnap } = extractRampSegs(sim, carId, toggles, startF);

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  let pool = [seedSegs];
  let bestEff = 99999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateRamp(parent, rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalRamp(sim, carId, baseSnap, startPos, startF, cand);
    evals++;
    if (res.reachF > 0) {
      hits++;
      if (res.effRamp < bestEff + 40 || res.v5500 > 182) {
        parentPort.postMessage({ type: "hit", segs: cand, res });
      }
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
const { segs: seedSegs, startPos, baseSnap } = extractRampSegs(sim0, car0, seedToggles, START_FRAME);
const baseRes = evalRamp(sim0, car0, baseSnap, startPos, START_FRAME, seedSegs);

console.log(`Early 4-Wheel Ramp-Drop Optimizer (${N_WORKERS} cores = ~75% MacBook) | f=${START_FRAME} | ${seedSegs.length} segs`);
console.log(
  `  Baseline: eff=${baseRes.effRamp.toFixed(1)} | x25=${(baseRes.reachF / 1000).toFixed(3)}s@${baseRes.reachV.toFixed(1)} (z=${baseRes.reachZ.toFixed(1)})` +
  ` | CP0=${(baseRes.cp0F / 1000).toFixed(3)}s@${baseRes.cp0V.toFixed(1)} | v5500=${baseRes.v5500.toFixed(1)}`
);

let bestEff = baseRes.effRamp;
let bestRes = baseRes;
let bestV5500 = baseRes.v5500;
let pool = [{ segs: seedSegs, res: baseRes }];

function saveRampReplay(segs, tag) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  evalRamp(sim0, car0, baseSnap, startPos, START_FRAME, segs, rec);
  fs.writeFileSync(path.join(OUT_DIR, `ramp_${tag}.replay`), rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_ramp.replay"), rec.serialize());
}

function rebuildPool(item) {
  pool.push(item);
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const x of arr.slice(0, k)) {
      const key = `${x.res.reachF}_${x.res.reachV.toFixed(2)}`;
      if (!keep.has(key)) keep.set(key, x);
    }
  };
  addTop([...pool].sort((a, b) => a.res.effRamp - b.res.effRamp), 14);
  addTop([...pool].sort((a, b) => b.res.v5500 - a.res.v5500), 6);
  addTop([...pool].sort((a, b) => a.res.cp0F - b.res.cp0F), 4);
  pool = Array.from(keep.values());
}

const workers = [];
let totalEvals = 0, totalHits = 0, doneCount = 0;
const t0 = Date.now();
function broadcastPool() {
  const segsPool = pool.map(p => p.segs);
  for (const w of workers) w.postMessage({ type: "sync", pool: segsPool, bestEff });
}

for (let i = 0; i < N_WORKERS; i++) {
  const w = new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { wid: i, seedSegs, startF: START_FRAME } });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalHits += msg.hits;
      if (totalEvals % 2000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        console.log(
          `[${dt}s] evals=${totalEvals} (${rate}/s) hits=${totalHits} (${(100 * totalHits / totalEvals).toFixed(1)}%)` +
          ` | bestEff=${bestEff.toFixed(1)} | x25=${(bestRes.reachF / 1000).toFixed(3)}s@${bestRes.reachV.toFixed(1)} | maxV5500=${bestV5500.toFixed(1)}`
        );
      }
    } else if (msg.type === "hit") {
      const r = msg.res;
      if (r.v5500 > bestV5500) bestV5500 = r.v5500;
      let improved = false;
      if (r.effRamp < bestEff - 0.5) {
        bestEff = r.effRamp; bestRes = r; improved = true;
        saveRampReplay(msg.segs, `eff${Math.round(r.effRamp)}_v5500_${r.v5500.toFixed(1)}`);
        console.log(
          `★★★ NEW RAMP EFF: ${r.effRamp.toFixed(1)} | x25=${(r.reachF / 1000).toFixed(3)}s@${r.reachV.toFixed(1)} (z=${r.reachZ.toFixed(1)})` +
          ` | CP0=${(r.cp0F / 1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | v5500=${r.v5500.toFixed(1)}`
        );
      }
      rebuildPool({ segs: msg.segs, res: r });
      if (improved || totalHits % 40 === 0) broadcastPool();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalHits += msg.hits;
      doneCount++;
      if (doneCount === N_WORKERS) {
        console.log(`\nDONE | evals=${totalEvals} hits=${totalHits} | bestEff=${bestEff.toFixed(1)} (x25=${(bestRes.reachF / 1000).toFixed(3)}s@${bestRes.reachV.toFixed(1)}, v5500=${bestRes.v5500.toFixed(1)})`);
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

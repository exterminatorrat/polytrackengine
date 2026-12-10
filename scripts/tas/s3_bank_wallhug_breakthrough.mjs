import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.996s.replay");
const START_FRAME = Number(process.argv[3] || 8700); // before late-brake into CP1 -> full freedom over CP1 speed + banked U-turn!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_LAUNCH_F = 16100;
const OUT_DIR = path.join(REPO, "runs/s3_breakthrough");

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function aimCtrl(s, tx, tz, db = 0.012) {
  const px = s.position.x, pz = s.position.z, q = s.quaternion;
  const fx = 2 * (q.x * q.z + q.w * q.y), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const dx = tx - px, dz = tz - pz;
  const err = Math.atan2(fz * dx - fx * dz, fx * dx + fz * dz);
  return { up: true, right: err < -db, left: err > db, down: false, reset: false };
}

// Closed-loop TAS wall-hugging plateau driver:
// 1) Hug LEFT wall exiting U-turn (z ~ -144.8)
// 2) Diagonal plateau sweep to almost touch RIGHT border through CP2 (x ~ -103.5)
// 3) Climb Jump-2 ramp cleanly to z = -25
function drivePlateauWallHug(s, params) {
  const px = s.position.x, pz = s.position.z;
  if (s.nextCheckpointIndex < 3) {
    if (px < params.leftEndX) return aimCtrl(s, params.leftAimX, params.leftZTarget, 0.010);
    if (px < -124) return aimCtrl(s, params.cp2XTarget, -96.0, 0.010);
    return aimCtrl(s, params.cp2XTarget, -68.0, 0.010);
  }
  return aimCtrl(s, params.rampAimX, -20.0, 0.010);
}

function extractBankSegs(sim, carId, toggles, startF) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  let lastS = null;
  for (let f = 0; f < startF; f++) {
    lastS = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = lastS.position.x; prevY = lastS.position.y; prevZ = lastS.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const baseState = lastS;
  const segs = [];
  let curMask = -1;
  let cp1Seen = false;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 2) cp1Seen = true;
    // Stop bank segments right as car exits banked U-turn onto plateau
    if (cp1Seen && s.position.y < 12.2 && s.position.z < -118 && s.position.x > -206) {
      segs.push({ dEnd: arc + 120, mask: curMask });
      break;
    }
  }
  return { segs, startPos, baseSnap, baseState };
}

function evalBankAndPlateau(sim, carId, baseSnap, baseState, startPos, startF, plan, cutoffF = MAX_LAUNCH_F, recordRec = null) {
  sim.restore(baseSnap);
  const { segs, handoffX, leftEndX, leftAimX, leftZTarget, cp2XTarget, rampAimX } = plan;
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let lastS = baseState;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0;
  let minBankV = 999, minZLeft = 0, minY = 999, inPlateau = false, exitV = 0;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (!inPlateau) {
      while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
      c = maskToCtrl(segs[si].mask);
    } else {
      c = drivePlateauWallHug(lastS, plan);
    }
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    lastS = s;
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -330 || z < -165) break;

    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh;
    }
    if (cp1F > 0 && !inPlateau && x < -205 && s.speedKmh < minBankV) {
      minBankV = s.speedKmh;
    }
    if (!inPlateau && cp1F > 0 && y < 12.5 && z < -118 && x > handoffX) {
      inPlateau = true;
      exitV = s.speedKmh;
    }
    if (cp1F > 0 && x >= -212 && x <= -162 && y < 12.5 && z < minZLeft) {
      minZLeft = z;
    }
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) {
      cp2F = f + 1; cp2V = s.speedKmh; cp2X = x;
    }
    if (cp2F > 0 && z >= -25.0) {
      if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
        launchF = f + 1; launchV = s.speedKmh; launchX = x;
      }
      break;
    }
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 261.6) * 6.5 : 99999;
  return { cp1F, cp1V, cp2F, cp2V, cp2X, launchF, launchV, launchX, minBankV, exitV, minZLeft, minY, effLaunch };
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

function mutatePlan(inPlan, mode, rng) {
  const plan = { ...inPlan, segs: inPlan.segs.map(s => ({ ...s })) };
  const segs = plan.segs;

  // 30% chance to also tweak closed-loop wall-hug targets
  if (rng() < 0.30) {
    const k = Math.floor(rng() * 6);
    if (k === 0) plan.handoffX = Math.max(-222, Math.min(-188, plan.handoffX + (rng() * 2 - 1) * (mode === "macro" ? 6 : 1.5)));
    else if (k === 1) plan.leftEndX = Math.max(-195, Math.min(-162, plan.leftEndX + (rng() * 2 - 1) * (mode === "macro" ? 6 : 1.5)));
    else if (k === 2) plan.leftAimX = Math.max(-175, Math.min(-148, plan.leftAimX + (rng() * 2 - 1) * (mode === "macro" ? 5 : 1.5)));
    else if (k === 3) plan.leftZTarget = Math.max(-145.5, Math.min(-136.0, plan.leftZTarget + (rng() * 2 - 1) * (mode === "macro" ? 2.5 : 0.5)));
    else if (k === 4) plan.cp2XTarget = Math.max(-105.0, Math.min(-96.0, plan.cp2XTarget + (rng() * 2 - 1) * (mode === "macro" ? 2.0 : 0.4)));
    else plan.rampAimX = Math.max(-101.0, Math.min(-92.0, plan.rampAimX + (rng() * 2 - 1) * (mode === "macro" ? 2.0 : 0.4)));
  }

  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.30 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 8.0 : 0.9);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 400.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.52 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 6.0 : 0.8);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 12));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.70) {
      // Aggressive speed climber: strip braking OR replace steering jitter with pure W (1) mid-bank!
      const idx = Math.floor(rng() * (segs.length - 1));
      if (segs[idx].mask & 4) {
        segs[idx].mask = (segs[idx].mask & ~4) | 1;
      } else if (rng() < 0.65) {
        segs[idx].mask = 1; // pure full-throttle W (minimal steering like 21.824s TAS WR!)
      } else {
        segs[idx].mask = [1, 3, 9][Math.floor(rng() * 3)];
      }
    } else if (r < 0.84) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.82 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.93 && segs.length < 90) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.0) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 5][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 6) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }

  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 450);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  plan.segs = clean;
  return plan;
}

if (!isMainThread) {
  const { wid, seedPlan, startF } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { startPos, baseSnap, baseState } = extractBankSegs(sim, carId, toggles, startF);

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  let pool = [seedPlan];
  let bestEff = 99999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.58 ? "macro" : "micro";
    const cand = mutatePlan(parent, mode, rng);
    const res = evalBankAndPlateau(sim, carId, baseSnap, baseState, startPos, startF, cand, MAX_LAUNCH_F);
    evals++;
    if (res.launchF > 0) {
      hits++;
      if (res.effLaunch < bestEff + 45 || res.launchV > 264.5 || res.minBankV > 202 || res.cp2F < 14720) {
        parentPort.postMessage({ type: "hit", plan: cand, res });
      }
    }
    if (evals % 250 === 0) {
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
const { segs: seedSegs, startPos, baseSnap, baseState } = extractBankSegs(sim0, car0, seedToggles, START_FRAME);

const seedPlan = {
  segs: seedSegs,
  handoffX: -206,
  leftEndX: -178,
  leftAimX: -160,
  leftZTarget: -144.2,
  cp2XTarget: -103.2,
  rampAimX: -97.5,
};
const baseRes = evalBankAndPlateau(sim0, car0, baseSnap, baseState, startPos, START_FRAME, seedPlan, MAX_LAUNCH_F);

console.log(`S3 Bank-WallHug Breakthrough (${N_WORKERS} cores = ~75% MacBook) | f=${START_FRAME} | ${seedSegs.length} bank segs`);
console.log(
  `  Baseline: eff=${baseRes.effLaunch.toFixed(1)} | launch=${(baseRes.launchF / 1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)}` +
  ` | CP2=${(baseRes.cp2F / 1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} (x=${baseRes.cp2X.toFixed(1)})` +
  ` | CP1=${(baseRes.cp1F / 1000).toFixed(3)}s@${baseRes.cp1V.toFixed(1)} | bankV=${baseRes.minBankV.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)}`
);

let bestEff = baseRes.effLaunch;
let bestRes = baseRes;
let bestLaunchV = baseRes.launchV;
let bestCp2F = baseRes.cp2F > 0 ? baseRes.cp2F : 99999;
let bestBankV = baseRes.minBankV < 900 ? baseRes.minBankV : 0;
let bestLeftZ = baseRes.minZLeft;

let pool = [{ plan: seedPlan, res: baseRes }];

function saveReplay(plan, tag) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  const v = evalBankAndPlateau(sim0, car0, baseSnap, baseState, startPos, START_FRAME, plan, MAX_LAUNCH_F, rec);
  const wCtrl = { up: true, down: false, left: false, right: false, reset: false };
  for (let f = 0; f < 300; f++) { sim0.step(car0, wCtrl, 1); rec.recordFrame(wCtrl); }
  fs.writeFileSync(path.join(OUT_DIR, `s3_${tag}.replay`), rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_breakthrough.replay"), rec.serialize());
  return v;
}

function rebuildPool(item) {
  pool.push(item);
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const x of arr.slice(0, k)) {
      const key = `${x.res.launchF}_${x.res.launchV.toFixed(2)}_${x.res.cp2F}`;
      if (!keep.has(key)) keep.set(key, x);
    }
  };
  addTop([...pool].sort((a, b) => a.res.effLaunch - b.res.effLaunch), 12);
  addTop([...pool].sort((a, b) => b.res.launchV - a.res.launchV), 5);
  addTop([...pool].sort((a, b) => a.res.cp2F - b.res.cp2F), 4);
  addTop([...pool].sort((a, b) => b.res.minBankV - a.res.minBankV), 5);
  pool = Array.from(keep.values());
}

const workers = [];
let totalEvals = 0, totalHits = 0, doneCount = 0;
const t0 = Date.now();

function broadcastPool() {
  const plans = pool.map(p => p.plan);
  for (const w of workers) w.postMessage({ type: "sync", pool: plans, bestEff });
}

for (let i = 0; i < N_WORKERS; i++) {
  const w = new Worker(new URL(import.meta.url), {
    workerData: { wid: i, seedPlan, startF: START_FRAME },
  });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalHits += msg.hits;
      if (totalEvals % 1000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        console.log(
          `[${dt}s] evals=${totalEvals} (${rate}/s) hits=${totalHits} (${(100 * totalHits / totalEvals).toFixed(1)}%)` +
          ` | bestEff=${bestEff.toFixed(1)} | bestLaunch=${(bestRes.launchF / 1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)}` +
          ` | maxV=${bestLaunchV.toFixed(1)} | bestCP2=${(bestCp2F / 1000).toFixed(3)}s | maxBankV=${bestBankV.toFixed(1)} | bestLeftZ=${bestLeftZ.toFixed(1)}`
        );
      }
    } else if (msg.type === "hit") {
      const r = msg.res;
      let improved = false;
      if (r.launchV > bestLaunchV) bestLaunchV = r.launchV;
      if (r.cp2F > 0 && r.cp2F < bestCp2F) bestCp2F = r.cp2F;
      if (r.minBankV < 900 && r.minBankV > bestBankV) bestBankV = r.minBankV;
      if (r.minZLeft < bestLeftZ) bestLeftZ = r.minZLeft;

      if (r.effLaunch < bestEff - 0.5) {
        bestEff = r.effLaunch;
        bestRes = r;
        improved = true;
        saveReplay(msg.plan, `eff${Math.round(r.effLaunch)}_v${r.launchV.toFixed(1)}`);
        console.log(
          `★★★ NEW BREAKTHROUGH EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF / 1000).toFixed(3)}s@${r.launchV.toFixed(1)} (x=${r.launchX.toFixed(1)})` +
          ` | CP2=${(r.cp2F / 1000).toFixed(3)}s@${r.cp2V.toFixed(1)} (x=${r.cp2X.toFixed(1)})` +
          ` | CP1=${(r.cp1F / 1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)}`
        );
      }
      rebuildPool({ plan: msg.plan, res: r });
      if (improved || totalHits % 25 === 0) broadcastPool();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalHits += msg.hits;
      doneCount++;
      if (doneCount === N_WORKERS) {
        const dt = ((Date.now() - t0) / 1000).toFixed(1);
        console.log(
          `\nDONE in ${dt}s | evals=${totalEvals} hits=${totalHits}` +
          ` | BEST EFF=${bestEff.toFixed(1)} (launch=${(bestRes.launchF / 1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)}, CP2=${(bestRes.cp2F / 1000).toFixed(3)}s@${bestRes.cp2V.toFixed(1)}, bankV=${bestRes.minBankV.toFixed(1)}, leftZ=${bestRes.minZLeft.toFixed(1)})`
        );
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

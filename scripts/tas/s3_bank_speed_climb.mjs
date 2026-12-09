import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_22.026s.replay");
const START_FRAME = Number(process.argv[3] || 8700); // just before late-brake into CP1 -> full freedom over CP1 speed, banked U-turn, left-wall touch, right-corner CP2, and Jump-2 launch!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_LAUNCH_F = 16150;
const OUT_DIR = path.join(REPO, "runs/s3_climb");

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractS3Segs(sim, carId, toggles, startF) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 3 && s.position.z >= -25.0) {
      segs.push({ dEnd: arc + 120, mask: curMask });
      break;
    }
  }
  return { segs, startPos, baseSnap };
}

function evalS3(sim, carId, baseSnap, startPos, startF, segs, cutoffF = MAX_LAUNCH_F, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchY = 0;
  let minBankV = 999, minZLeft = 0, minY = 999;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -330 || z < -165) break;

    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh;
    }
    if (cp1F > 0 && cp2F === -1 && x < -205 && s.speedKmh < minBankV) {
      minBankV = s.speedKmh;
    }
    if (cp1F > 0 && x >= -210 && x <= -165 && y < 12.5 && z < minZLeft) {
      minZLeft = z;
    }
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) {
      cp2F = f + 1; cp2V = s.speedKmh; cp2X = x;
    }
    if (cp2F > 0 && z >= -25.0) {
      // Must be cleanly on the Jump-2 ramp (x in [-105.5, -86], y >= 11.5)
      if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
        launchF = f + 1;
        launchV = s.speedKmh;
        launchX = x;
        launchY = y;
      }
      break;
    }
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 261.6) * 7.5 : 99999;
  return { cp1F, cp1V, cp2F, cp2V, cp2X, launchF, launchV, launchX, launchY, minBankV, minZLeft, minY, effLaunch };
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

function mutateS3(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.36 && segs.length > 2) {
      // Single boundary tweak
      const idx = Math.floor(rng() * (segs.length - 1));
      const maxDd = mode === "macro" ? 7.0 : 0.85;
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 600.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.62 && segs.length > 4) {
      // Block shift (keeps downstream steering in phase!)
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 5.5 : 0.7);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 14));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.74) {
      // Brake stripper: remove down-bit (4) from a braking segment to push higher bank speed!
      const brakeIdxs = [];
      for (let i = 0; i < segs.length - 1; i++) if (segs[i].mask & 4) brakeIdxs.push(i);
      if (brakeIdxs.length > 0) {
        const idx = brakeIdxs[Math.floor(rng() * brakeIdxs.length)];
        if (rng() < 0.55) {
          segs[idx].mask = (segs[idx].mask & ~4) | 1; // replace brake with full throttle
        } else {
          // Shorten the braking segment and shift downstream
          const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
          const shrink = Math.min((segs[idx].dEnd - prevD) * (0.15 + rng() * 0.55), 5.0);
          if (shrink > 0.1) {
            for (let k = idx; k < segs.length - 1; k++) segs[k].dEnd -= shrink;
          }
        }
      } else {
        const idx = Math.floor(rng() * (segs.length - 1));
        segs[idx].mask = rng() < 0.65 ? 1 : [1, 3, 9][Math.floor(rng() * 3)]; // pure W bank smoother!
      }
    } else if (r < 0.85) {
      // Change mask
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.80 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.94 && segs.length < 130) {
      // Split a segment
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.0) {
        const splitD = prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6);
        segs.splice(idx, 0, { dEnd: splitD, mask: [1, 3, 9, 5][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 8) {
      // Delete a segment
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 600);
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
  const { startPos, baseSnap } = extractS3Segs(sim, carId, toggles, startF);

  const rng = makeRng(Date.now() ^ (wid * 1000003));
  let pool = [seedSegs];
  let bestEff = 99999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.50 ? "macro" : "micro";
    const cand = mutateS3(parent, mode, rng);
    const res = evalS3(sim, carId, baseSnap, startPos, startF, cand, MAX_LAUNCH_F);
    evals++;
    if (res.launchF > 0) {
      hits++;
      if (res.effLaunch < bestEff + 45 || res.launchV > 263 || res.minBankV > 195 || res.minZLeft < -140.5) {
        parentPort.postMessage({ type: "hit", segs: cand, res });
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
const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim0, car0, seedToggles, START_FRAME);
const baseRes = evalS3(sim0, car0, baseSnap, startPos, START_FRAME, seedSegs, MAX_LAUNCH_F);

console.log(`S3 High-Speed Bank & Wall-Hug Climber (${N_WORKERS} cores = ~75% MacBook) | f=${START_FRAME} | ${seedSegs.length} segs`);
console.log(
  `  Baseline: eff=${baseRes.effLaunch.toFixed(1)} | launch=${(baseRes.launchF / 1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)} (x=${baseRes.launchX.toFixed(1)})` +
  ` | CP2=${(baseRes.cp2F / 1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} (x=${baseRes.cp2X.toFixed(1)})` +
  ` | CP1=${(baseRes.cp1F / 1000).toFixed(3)}s@${baseRes.cp1V.toFixed(1)} | bankV=${baseRes.minBankV.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)}`
);

let bestEff = baseRes.effLaunch;
let bestRes = baseRes;
let bestLaunchV = baseRes.launchV;
let bestCp2F = baseRes.cp2F;
let bestBankV = baseRes.minBankV;
let bestLeftZ = baseRes.minZLeft;

// Pool entries: { segs, res }
let pool = [{ segs: seedSegs, res: baseRes }];

function saveS3Replay(segs, res, tag) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  // Step S3 with segs up to launch, then coast W for 500 frames so viewer shows Jump-2 launch
  const v = evalS3(sim0, car0, baseSnap, startPos, START_FRAME, segs, MAX_LAUNCH_F, rec);
  const wCtrl = { up: true, down: false, left: false, right: false, reset: false };
  for (let f = 0; f < 300; f++) { sim0.step(car0, wCtrl, 1); rec.recordFrame(wCtrl); }
  const outPath = path.join(OUT_DIR, `s3_${tag}.replay`);
  fs.writeFileSync(outPath, rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_s3_launch.replay"), rec.serialize());
  return v;
}

function rebuildPool(candidate) {
  pool.push(candidate);
  // Keep Pareto-diverse top 24: top 12 effLaunch, top 4 launchV, top 3 cp2F, top 3 minBankV, top 2 minZLeft
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const item of arr.slice(0, k)) {
      const key = `${item.res.launchF}_${item.res.launchV.toFixed(2)}_${item.res.cp2F}`;
      if (!keep.has(key)) keep.set(key, item);
    }
  };
  addTop([...pool].sort((a, b) => a.res.effLaunch - b.res.effLaunch), 12);
  addTop([...pool].sort((a, b) => b.res.launchV - a.res.launchV), 4);
  addTop([...pool].sort((a, b) => a.res.cp2F - b.res.cp2F), 3);
  addTop([...pool].sort((a, b) => b.res.minBankV - a.res.minBankV), 3);
  addTop([...pool].sort((a, b) => a.res.minZLeft - b.res.minZLeft), 2);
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
  const w = new Worker(new URL(import.meta.url), {
    argv: process.argv.slice(2),
    workerData: { wid: i, seedSegs, startF: START_FRAME },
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
      if (r.launchV > bestLaunchV + 0.3) {
        bestLaunchV = r.launchV;
        saveS3Replay(msg.segs, r, `maxv_${r.launchV.toFixed(1)}_${(r.launchF / 1000).toFixed(3)}s`);
      }
      if (r.cp2F > 0 && r.cp2F < bestCp2F - 3) {
        bestCp2F = r.cp2F;
        saveS3Replay(msg.segs, r, `cp2_${(r.cp2F / 1000).toFixed(3)}s_v${r.launchV.toFixed(1)}`);
      }
      if (r.minBankV < 900 && r.minBankV > bestBankV) bestBankV = r.minBankV;
      if (r.minZLeft < bestLeftZ) bestLeftZ = r.minZLeft;

      if (r.effLaunch < bestEff - 0.5) {
        bestEff = r.effLaunch;
        bestRes = r;
        improved = true;
        saveS3Replay(msg.segs, r, `eff${Math.round(r.effLaunch)}_v${r.launchV.toFixed(1)}`);
        console.log(
          `★★★ NEW S3 EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF / 1000).toFixed(3)}s@${r.launchV.toFixed(1)} (x=${r.launchX.toFixed(1)})` +
          ` | CP2=${(r.cp2F / 1000).toFixed(3)}s@${r.cp2V.toFixed(1)} (x=${r.cp2X.toFixed(1)})` +
          ` | CP1=${(r.cp1F / 1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)}`
        );
      }
      rebuildPool({ segs: msg.segs, res: r });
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

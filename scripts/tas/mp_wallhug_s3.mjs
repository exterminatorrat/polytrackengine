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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.921s.replay");
const START_FRAME = Number(process.argv[3] || 10800);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const PWM_Q = Number(process.argv[6] || 5);
const OUT_DIR = path.join(REPO, "runs/wallhug_s3");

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

// Pure S3 (10800 -> Jump-2 lip z=-25) — NO fixed S4 tail restricting us to leftZ=-139.3!
// 2x faster per eval (~240+ evals/s on 16 cores!) and multi-objective Pareto pool rewarding:
// 1) effLaunch (earliest + fastest Jump-2 lip!)
// 2) leftZ -> -144.8 (kissing the left wall out of the U-turn!)
// 3) CP2 time & speed (attacking the right corner aggressively!)
function evalWallHugS3(sim, carId, baseSnap, startF, g, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0, dir = 0;
  let cp2F = -1, cp2V = 0, cp2X = 0, launchF = -1, launchV = 0, launchX = 0, minY = 999, minZLeft = 0, minBankV = 999;
  const u = g.u, n = u.length, span = 15600 - startF;
  const bEnd = g.bStart + g.bDur;

  for (let f = startF; f < 15900; f++) {
    let c;
    if (g.bDur > 0 && f >= g.bStart && f < bEnd) {
      c = maskToCtrl(g.bMask);
    } else {
      const dt = f - startF;
      if (dt % PWM_Q === 0) {
        const pos = Math.min(n - 1, Math.max(0, (dt / span) * (n - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), frac = pos - i0;
        err += u[i0] * (1 - frac) + u[i1] * frac;
        if (err >= 0.5) { dir = 1; err -= 1.0; }
        else if (err <= -0.5) { dir = -1; err += 1.0; }
        else { dir = 0; }
      }
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    }

    const s = sim.step(carId, c, 1, 15900);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52 || x > -72) break;
    if (x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (x >= -210 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (cp2F > 0 && z >= -25.0) {
      if (x >= -106.0 && x <= -86.0 && y >= 11.5 && s.speedKmh >= 250) {
        launchF = f + 1; launchV = s.speedKmh; launchX = x;
      }
      break;
    }
    if (f > 15100 && cp2F === -1) break;
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 267.1) * 7.5 : 99999;
  return { cp2F, cp2V, cp2X, launchF, launchV, launchX, effLaunch, minY, minZLeft, minBankV };
}

function mutateG(inG, mode, rng) {
  const g = { u: inG.u.slice(), bStart: inG.bStart, bDur: inG.bDur, bMask: inG.bMask };
  const n = g.u.length;
  const r = rng();
  if (r < 0.45) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 4.0;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.42 : 0.08);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      g.u[k] = Math.max(-1, Math.min(1, g.u[k] + amp * Math.exp(-d * d)));
    }
  } else if (r < 0.78) {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
    const step = mode === "macro" ? 0.35 : 0.06;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      g.u[idx] = Math.max(-1, Math.min(1, g.u[idx] + (rng() * 2 - 1) * step));
    }
  } else {
    if (rng() < 0.55) g.bStart = Math.max(11400, Math.min(13800, g.bStart + Math.round((rng() * 2 - 1) * (mode === "macro" ? 260 : 25))));
    if (rng() < 0.75) g.bDur = Math.max(0, Math.min(260, g.bDur + Math.round((rng() * 2 - 1) * (mode === "macro" ? 80 : 12))));
    if (rng() < 0.25) g.bMask = [6, 7, 2, 3][Math.floor(rng() * 4)];
  }
  return g;
}

if (process.env.WH3_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const initG = { u: new Array(24).fill(1.0), bStart: 12472, bDur: 111, bMask: 6 };
  const initRes = evalWallHugS3(sim, carId, baseSnap, START_FRAME, initG);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [initG];
  let bestEff = initRes.effLaunch;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateG(parent, rng() < 0.60 ? "macro" : "fine", rng);
    const res = evalWallHugS3(sim, carId, baseSnap, START_FRAME, cand);
    evals++;
    if (res.launchF > 0 && res.minY >= 0.22) {
      hits++;
      if (res.effLaunch < bestEff + 35 || res.minZLeft < -142.0 || res.cp2F < 14700 || res.launchV > 270.0) {
        process.send({ type: "hit", g: cand, res });
      }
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

  const initG = { u: new Array(24).fill(1.0), bStart: 12472, bDur: 111, bMask: 6 };
  const initRes = evalWallHugS3(sim0, car0, baseSnap, START_FRAME, initG);

  console.log(`MP AGGRESSIVE WALL-HUG S3 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | 24 knots | Q=${PWM_Q}ms`);
  console.log(`  Baseline: eff=${initRes.effLaunch.toFixed(1)} | launch=${(initRes.launchF/1000).toFixed(3)}s@${initRes.launchV.toFixed(1)} | CP2=${(initRes.cp2F/1000).toFixed(3)}s@${initRes.cp2V.toFixed(1)} | leftZ=${initRes.minZLeft.toFixed(1)}`);

  let bestEff = initRes.effLaunch, bestCp2 = initRes.cp2F, bestLeftZ = initRes.minZLeft, bestV = initRes.launchV;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();

  function saveBest(g, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalWallHugS3(sim0, car0, baseSnap, START_FRAME, g, rec);
    const w = { up: true, right: false, down: false, left: false, reset: false };
    for (let f = 0; f < 300; f++) { sim0.step(car0, w, 1); rec.recordFrame(w); }
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, `wh3_${tag}.replay`), str);
    fs.writeFileSync(path.join(OUT_DIR, "best_wh3.replay"), str);
  }

  function rebuildPool(item) {
    pool.push(item);
    const keep = new Map();
    const addTop = (arr, k) => {
      for (const x of arr.slice(0, k)) {
        const key = `${x.res.launchF}_${x.res.launchV.toFixed(1)}_${x.res.minZLeft.toFixed(1)}`;
        if (!keep.has(key)) keep.set(key, x);
      }
    };
    addTop([...pool].sort((a, b) => a.res.effLaunch - b.res.effLaunch), 10);
    addTop([...pool].sort((a, b) => a.res.minZLeft - b.res.minZLeft), 4);
    addTop([...pool].sort((a, b) => a.res.cp2F - b.res.cp2F), 4);
    addTop([...pool].sort((a, b) => b.res.launchV - a.res.launchV), 4);
    pool = Array.from(keep.values());
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, WH3_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 3000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) | bestEff=${bestEff.toFixed(1)} | maxV=${bestV.toFixed(1)} | bestCP2=${(bestCp2/1000).toFixed(3)}s | bestLeftZ=${bestLeftZ.toFixed(1)}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.launchV > bestV) bestV = r.launchV;
        if (r.cp2F < bestCp2) bestCp2 = r.cp2F;
        if (r.minZLeft < bestLeftZ) bestLeftZ = r.minZLeft;
        if (r.effLaunch < bestEff) {
          bestEff = r.effLaunch; improved = true;
          console.log(`★★★ NEW WALL-HUG S3 EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)}(x=${r.launchX.toFixed(1)}) | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)}) | leftZ=${r.minZLeft.toFixed(1)} | b=${msg.g.bStart}+${msg.g.bDur}ms`);
          saveBest(msg.g, `eff${Math.round(r.effLaunch)}_v${r.launchV.toFixed(1)}`);
        }
        rebuildPool({ g: msg.g, res: r });
        if (improved || totalHits % 50 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestEff=${bestEff.toFixed(1)} | bestCP2=${(bestCp2/1000).toFixed(3)}s | bestLeftZ=${bestLeftZ.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

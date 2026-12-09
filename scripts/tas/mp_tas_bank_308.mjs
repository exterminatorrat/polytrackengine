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
const OPENER_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const START_FRAME = Number(process.argv[3] || 8750);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_F = 16000;
const OUT_DIR = path.join(REPO, "runs/tas_bank_308");

// Masks: W=1, WD=3, WA=9, WS=5, WSD=7, WSA=13, D=2, DS=6, S=4
const MASKS = [1, 3, 9, 5, 7, 2, 6, 4, 13];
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

// Compact 10-segment high-speed 308 km/h CP1 -> 215+ km/h banked U-turn -> left wall -> CP2 -> Jump-2 recipe
function randomRecipe(rng) {
  const f0 = 150 + rng() * 400;        // approach CP1 (W/WD)
  const f1 = f0 + 120 + rng() * 320;   // short late-brake + right-turn entry (DS / WSD / WS) -> ~308 km/h at CP1!
  const f2 = f1 + 150 + rng() * 600;   // bank entry (WD / D / DS)
  const f3 = f2 + 250 + rng() * 900;   // mid-bank climb (WD / W)
  const f4 = f3 + 250 + rng() * 900;   // bank apex (W / WD / WA)
  const f5 = f4 + 250 + rng() * 900;   // bank descent to left wall (WD / W)
  const f6 = f5 + 50 + rng() * 350;    // left-wall rotation tap (DS / D / WD)
  const f7 = f6 + 400 + rng() * 1100;  // diagonal plateau sweep to right-corner CP2 (WD / W)
  const f8 = f7 + 250 + rng() * 900;   // through CP2 onto Jump-2 ramp (WD / W)
  return [
    { fEnd: f0, mask: rng() < 0.6 ? 1 : 3 },
    { fEnd: f1, mask: [6, 7, 5, 2][Math.floor(rng() * 4)] },
    { fEnd: f2, mask: [3, 6, 2, 1][Math.floor(rng() * 4)] },
    { fEnd: f3, mask: rng() < 0.65 ? 3 : 1 },
    { fEnd: f4, mask: [3, 1, 9][Math.floor(rng() * 3)] },
    { fEnd: f5, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f6, mask: [6, 2, 3, 1][Math.floor(rng() * 4)] },
    { fEnd: f7, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f8, mask: [3, 1, 9][Math.floor(rng() * 3)] },
    { fEnd: 7500, mask: 1 },
  ];
}

function mutateRecipe(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.42 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 220 : 20);
      const lo = idx === 0 ? 10 : segs[idx - 1].fEnd + 10;
      const hi = idx === segs.length - 2 ? 7000 : segs[idx + 1].fEnd - 10;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.66 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 160 : 18);
      const lo = idx === 0 ? 10 : segs[idx - 1].fEnd + 10;
      if (segs[idx].fEnd + df > lo) {
        const endK = rng() < 0.5 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.65 ? [3, 1, 6, 2][Math.floor(rng() * 4)] : MASKS[Math.floor(rng() * MASKS.length)];
    } else if (r < 0.94 && segs.length < 18) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 30) {
        segs.splice(idx, 0, { fEnd: prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5), mask: [3, 1, 6, 2][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 6) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 10;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].fEnd < prev + 10) segs[i].fEnd = prev + 10;
    prev = segs[i].fEnd;
  }
  segs[segs.length - 1].fEnd = 7500;
  return segs;
}

function evalRecipe(sim, carId, baseSnap, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp1F = -1, cp1V = 0, minBankV = 999, minZLeft = 0;
  let exitF = -1, exitV = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0;
  let maxBankProg = 0, minDistCp2 = 999, maxRampZ = -999, minY = 999;

  for (let f = startF; f < MAX_F; f++) {
    const dt = f - startF;
    while (si < segs.length - 1 && dt >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_F);
    if (recordRec) recordRec.recordFrame(c);

    const x = s.position.x, y = s.position.y, z = s.position.z;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165 || x > -72) break;

    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh;
      // HARD GATE: must enter CP1 at TAS-WR pace (>= 303 km/h and <= 9.470s)!
      if (cp1V < 303.0 || cp1F > 9470) break;
    }
    if (cp1F > 0) {
      if (cp2F === -1 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
      if (x >= -210 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
      // Bank progress: z goes 0 -> -145, then x goes -245 -> -170
      const bp = z < -90 ? (150 + Math.max(0, x + 250)) : Math.max(0, -z);
      if (bp > maxBankProg) maxBankProg = bp;
      if (exitF === -1 && x >= -190 && z <= -118 && z >= -146.5 && y < 12.3) {
        const q = s.quaternion;
        const fx = 2 * (q.x * q.z + q.w * q.y);
        if (fx > 0.65) { exitF = f + 1; exitV = s.speedKmh; }
      }
      if (exitF > 0 && cp2F === -1) {
        const dCp2 = Math.hypot(x - (-100), z - (-93));
        if (dCp2 < minDistCp2) minDistCp2 = dCp2;
      }
      if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
      if (cp2F > 0) {
        if (z > maxRampZ) maxRampZ = z;
        if (z >= -25.0) {
          if (x >= -105.5 && x <= -86.0 && y >= 11.5) { launchF = f + 1; launchV = s.speedKmh; launchX = x; }
          break;
        }
      }
      // Early abort if stalled
      if (f > cp1F + 1200 && s.speedKmh < 140) break;
    }
  }

  let score = -99999;
  let effLaunch = 99999;
  if (launchF > 0) {
    effLaunch = launchF - (launchV - 267.6) * 7.5;
    score = 200000 - effLaunch;
  } else if (cp2F > 0) {
    score = 100000 + (maxRampZ + 95) * 150 + cp2V * 35 + (15000 - cp2F) * 10;
  } else if (exitF > 0) {
    score = 50000 + Math.max(0, 140 - minDistCp2) * 320 + exitV * 20 + (minBankV < 900 ? minBankV * 15 : 0);
  } else if (cp1F > 0) {
    score = maxBankProg * 120 + (minBankV < 900 ? minBankV * 15 : 0);
  }
  return { score, effLaunch, cp1F, cp1V, minBankV, minZLeft, exitF, exitV, cp2F, cp2V, cp2X, launchF, launchV, launchX };
}

if (process.env.MP_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [];
  let bestScore = -99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, launches = 0, cp2s = 0;
  while (Date.now() < endTime) {
    let cand;
    if (pool.length === 0 || rng() < 0.22) cand = randomRecipe(rng);
    else cand = mutateRecipe(pool[Math.floor(rng() * pool.length)], rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalRecipe(sim, carId, baseSnap, START_FRAME, cand);
    evals++;
    if (res.cp2F > 0) cp2s++;
    if (res.launchF > 0) launches++;
    if (res.score > bestScore - 2000 || res.launchF > 0 || (res.cp2F > 0 && res.cp2V > 245)) {
      process.send({ type: "cand", segs: cand, res });
    }
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, cp2s, launches });
      cp2s = 0; launches = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim0.snapshot();

  console.log(`MP TAS-308 Global Bank Explorer (${N_PROCS} OS processes!) | opener=${path.basename(OPENER_PATH)} | f=${START_FRAME}`);
  console.log(`  HARD GATE: CP1 <= 9.470s & CP1_v >= 303 km/h -> hunting 211-225 km/h bank + 14.65s@257 CP2 + 271+ km/h Jump-2!`);

  let bestScore = -99999, bestRes = null, bestEff = 99999, bestCp2 = 99999, maxBankV = 0;
  let pool = [];
  const procs = [];
  let totalEvals = 0, totalCp2 = 0, totalLaunch = 0, doneCount = 0;
  const t0 = Date.now();

  function saveReplay(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerT, f);
      sim0.step(car0, c, 1);
      rec.recordFrame(c);
    }
    evalRecipe(sim0, car0, baseSnap, START_FRAME, segs, rec);
    const wCtrl = { up: true, down: false, left: false, right: false, reset: false };
    for (let f = 0; f < 300; f++) { sim0.step(car0, wCtrl, 1); rec.recordFrame(wCtrl); }
    fs.writeFileSync(path.join(OUT_DIR, `tas308_${tag}.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_tas308.replay"), rec.serialize());
  }

  function rebuildPool(item) {
    pool.push(item);
    const launchers = pool.filter(x => x.res.launchF > 0);
    const src = launchers.length >= 6 ? launchers : pool;
    const keep = new Map();
    const addTop = (arr, k) => {
      for (const x of arr.slice(0, k)) {
        const key = `${Math.round(x.res.score)}_${x.res.launchF}_${x.res.cp2F}`;
        if (!keep.has(key)) keep.set(key, x);
      }
    };
    addTop([...src].sort((a, b) => b.res.score - a.res.score), 16);
    addTop([...pool].filter(x => x.res.exitF > 0 && x.res.minBankV < 900).sort((a, b) => b.res.minBankV - a.res.minBankV), 6);
    pool = Array.from(keep.values());
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) p.send({ type: "sync", pool: segsPool, bestScore }); }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalCp2 += msg.cp2s; totalLaunch += msg.launches;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          const bStr = bestRes && bestRes.launchF > 0
            ? `eff=${bestRes.effLaunch.toFixed(1)} launch=${(bestRes.launchF/1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)} CP2=${(bestRes.cp2F/1000).toFixed(3)}s@${bestRes.cp2V.toFixed(1)} CP1=${(bestRes.cp1F/1000).toFixed(3)}s@${bestRes.cp1V.toFixed(0)} bankV=${bestRes.minBankV.toFixed(1)}`
            : `score=${bestScore.toFixed(0)} maxBankV=${maxBankV.toFixed(1)}`;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) cp2=${totalCp2} launch=${totalLaunch} | ${bStr}`);
        }
      } else if (msg.type === "cand") {
        const r = msg.res;
        if (r.exitF > 0 && r.minBankV < 900 && r.minBankV > maxBankV) maxBankV = r.minBankV;
        if (r.cp2F > 0 && r.cp2F < bestCp2) bestCp2 = r.cp2F;
        let improved = false;
        if (r.score > bestScore + 2.0) {
          bestScore = r.score; bestRes = r; improved = true;
          if (r.launchF > 0) {
            bestEff = r.effLaunch;
            saveReplay(msg.segs, `eff${Math.round(r.effLaunch)}_cp1_${(r.cp1F/1000).toFixed(3)}s_v${r.launchV.toFixed(1)}`);
            console.log(
              `★★★ NEW TAS-308 LAUNCH: eff=${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)}` +
              ` | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)})` +
              ` | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)}`
            );
          } else if (r.cp2F > 0 && totalCp2 <= 5) {
            console.log(`  🎯 First TAS-308 CP2: ${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)}`);
          } else if (r.exitF > 0 && totalCp2 === 0 && Math.round(r.score) % 5 === 0) {
            console.log(`  🌀 High-speed bank exit: ${(r.exitF/1000).toFixed(3)}s@${r.exitV.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)}`);
          }
        }
        rebuildPool({ segs: msg.segs, res: r });
        if (improved || totalLaunch % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) cp2=${totalCp2} launch=${totalLaunch} | bestEff=${bestEff.toFixed(1)} bestCP2=${(bestCp2/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

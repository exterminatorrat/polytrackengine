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
const START_FRAME = Number(process.argv[3] || 8930);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const OUT_DIR = path.join(REPO, "runs/surgery_s3");

// Clean masks: W=1, D=2, WD=3, S=4, WS=5, DS=6, WSD=7, WA=9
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

// Extract the working S4 tail from z >= -52 (so ANY faster S3 launch immediately gets a working S4 finish!)
function extractS4Tail(sim, carId, toggles) {
  sim.resetCar(carId);
  let lipF = -1, px = 0, py = 0, pz = 0;
  for (let f = 0; f < 22200; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (lipF === -1 && s.nextCheckpointIndex >= 3 && s.position.z >= -52.0) {
      lipF = f + 1; px = s.position.x; py = s.position.y; pz = s.position.z; break;
    }
  }
  let arc = 0, curM = -1;
  const tail = [];
  for (let f = lipF; f < 22200; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curM) { if (curM !== -1) tail.push({ dEnd: arc, mask: curM }); curM = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.hasFinished) { tail.push({ dEnd: arc + 250, mask: curM }); break; }
  }
  return tail;
}

// Clean 6-segment S3 replacing 28 garbage D/DS segments (8930..10800) + 3 clean segments (10800..15329)!
// Seeded near 21.947s's known working rhythm so hit rate is HUGE from second 1!
function randomCleanS3(rng) {
  const f0 = START_FRAME + Math.round(100 + rng() * 320);   // W / WD approach to CP1
  const f1 = f0 + Math.round(180 + rng() * 520);            // pre-CP1 / CP1 brake-drift (DS / WSD / WS / WD)
  const f2 = f1 + Math.round(150 + rng() * 850);            // bank entry carve (WD / W / DS / D)
  const f3 = f2 + Math.round(1100 + rng() * 1900);          // high-bowl full-throttle WD carve!
  const f4 = f3 + Math.round(40 + rng() * 260);             // brief plateau rotation pulse (DS / WD / D / W)
  return [
    { fEnd: f0, mask: [1, 3, 2][Math.floor(rng() * 3)] },
    { fEnd: f1, mask: [6, 7, 5, 3, 2][Math.floor(rng() * 5)] },
    { fEnd: f2, mask: [3, 1, 6, 2, 7][Math.floor(rng() * 5)] },
    { fEnd: f3, mask: 3 },                                  // pure WD through the banked bowl!
    { fEnd: f4, mask: [6, 3, 2, 1][Math.floor(rng() * 4)] },
    { fEnd: 16200, mask: 3 },                               // pure WD right-corner cut -> CP2 -> Jump-2 lip!
  ];
}

function mutateCleanS3(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const idx = Math.floor(rng() * Math.max(1, segs.length - 1));
    if (r < 0.50 && segs.length > 2) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 120 : 12));
      const lo = idx === 0 ? START_FRAME + 10 : segs[idx - 1].fEnd + 5;
      const hi = idx === segs.length - 2 ? 15500 : segs[idx + 1].fEnd - 5;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.72 && segs.length > 3) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 90 : 10));
      const lo = idx === 0 ? START_FRAME + 10 : segs[idx - 1].fEnd + 5;
      const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 3));
      const hi = endK >= segs.length - 1 ? 15500 : segs[endK].fEnd - 5;
      if (segs[idx].fEnd + df > lo && segs[endK - 1].fEnd + df < hi) {
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.86) {
      segs[idx].mask = [1, 3, 6, 7, 5, 2, 9][Math.floor(rng() * 7)];
    } else if (r < 0.94 && segs.length < 14) {
      const prevF = idx === 0 ? START_FRAME : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 30) {
        segs.splice(idx, 0, { fEnd: Math.round(prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5)), mask: [3, 1, 6, 9][Math.floor(rng() * 4)] });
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
  clean[clean.length - 1].fEnd = 16200;
  return clean;
}

// Evaluate clean S3 -> hit z >= -52 -> immediately replay donor S4 tail to Finish!
function evalSurgeryS3(sim, carId, baseSnap, s3Segs, s4Tail, cutoffF = 22150, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, inS4 = false, ti = 0, arc = 0, px = 0, py = 0, pz = 0;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, finishF = -1, finV = 0;
  let minY = 999, minBankV = 999, minZLeft = 0;

  for (let f = START_FRAME; f < cutoffF; f++) {
    let c;
    if (!inS4) {
      while (si < s3Segs.length - 1 && f >= s3Segs[si].fEnd) si++;
      c = maskToCtrl(s3Segs[si].mask);
    } else {
      while (ti < s4Tail.length - 1 && arc >= s4Tail[ti].dEnd) ti++;
      c = maskToCtrl(s4Tail[ti].mask);
    }
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 52) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (cp1F > 0 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (x >= -205 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    if (!inS4 && cp2F > 0 && z >= -52.0) {
      inS4 = true; px = x; py = y; pz = z; arc = 0;
    } else if (inS4) {
      arc += Math.hypot(x - px, y - py, z - pz);
      px = x; py = y; pz = z;
    }
    if (cp2F > 0 && launchF === -1 && z >= -25.0) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; break; }
    // Fast prune if way too slow to beat CP2
    if (!inS4 && f > 15250 && cp2F === -1) break;
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 267.1) * 7.5 : 99999;
  return { cp1F, cp1V, cp2F, cp2V, launchF, launchV, effLaunch, finishF, finV, minY, minBankV, minZLeft };
}

if (process.env.MP_SURG_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const s4Tail = extractS4Tail(sim, carId, seedT);
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [];
  let bestEff = 99999, bestFin = 99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, launches = 0, fins = 0;
  while (Date.now() < endTime) {
    let cand;
    if (pool.length === 0 || (pool.length < 6 && rng() < 0.50) || rng() < 0.12) {
      cand = randomCleanS3(rng);
    } else {
      cand = mutateCleanS3(pool[Math.floor(rng() * pool.length)], rng() < 0.55 ? "macro" : "fine", rng);
    }
    const res = evalSurgeryS3(sim, carId, baseSnap, cand, s4Tail, bestFin < 99999 ? bestFin + 180 : 22150);
    evals++;
    if (res.launchF > 0) {
      launches++;
      if (res.finishF > 0) fins++;
      if (res.finishF > 0 && res.finishF < bestFin + 60) {
        process.send({ type: "hit", segs: cand, res });
      } else if (res.effLaunch < bestEff + 60) {
        process.send({ type: "hit", segs: cand, res });
      }
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, launches, fins });
      launches = 0; fins = 0;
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
  const s4Tail = extractS4Tail(sim0, car0, seedT);
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  console.log(`MP SURGERY S3 (${N_PROCS} OS processes!) | Seed=${path.basename(SEED_PATH)} | Replacing 8930..15329 (31 legacy segs -> 6 clean segs!)`);
  let bestEff = 99999, bestFin = 99999, bestCp2 = 99999;
  let pool = [];
  const procs = [];
  let totalEvals = 0, totalLaunches = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveHit(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalSurgeryS3(sim0, car0, baseSnap, segs, s4Tail, 22300, rec);
    if (v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `surg_${tag}.replay`), str);
      if (v.finishF > 0) fs.writeFileSync(path.join(OUT_DIR, "best_surg_wr.replay"), str);
      else fs.writeFileSync(path.join(OUT_DIR, "best_surg_s3.replay"), str);
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestEff, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_SURG_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalLaunches += msg.launches; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) launches=${totalLaunches} fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"} | bestEff=${bestEff < 99999 ? bestEff.toFixed(1) : "-"} | bestCP2=${bestCp2 < 99999 ? (bestCp2/1000).toFixed(3)+"s" : "-"}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp2F > 0 && r.cp2F < bestCp2) bestCp2 = r.cp2F;
        if (r.finishF > 0 && r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW SURGERY WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | segs=${msg.segs.length}`);
          saveHit(msg.segs, `wr_${(r.finishF/1000).toFixed(3)}s`);
        }
        if (r.effLaunch < bestEff) {
          bestEff = r.effLaunch; improved = true;
          console.log(`★★★ NEW SURGERY S3 EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | fin=${r.finishF > 0 ? (r.finishF/1000).toFixed(3)+"s" : "DNF"}`);
          saveHit(msg.segs, `eff${Math.round(r.effLaunch)}`);
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => {
          const sa = a.res.finishF > 0 ? a.res.finishF - 5000 : a.res.effLaunch;
          const sb = b.res.finishF > 0 ? b.res.finishF - 5000 : b.res.effLaunch;
          return sa - sb;
        });
        if (pool.length > 16) pool.length = 16;
        if (improved || totalLaunches % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"} | bestEff=${bestEff.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

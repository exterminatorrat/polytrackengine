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
const START_FRAME = Number(process.argv[3] || 18480);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 180);
const OUT_DIR = path.join(REPO, "runs/surgery_s4");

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

// Replace 35 noisy WD/W Final Deck segments (18480..21947) with 5 clean smooth full-throttle segments!
function randomCleanDeck(rng) {
  const f0 = START_FRAME + Math.round(150 + rng() * 650);   // initial landing right carve (WD)
  const f1 = f0 + Math.round(100 + rng() * 700);            // straighten / apex setup (W / WD)
  const f2 = f1 + Math.round(200 + rng() * 900);            // inner curb carve (WD / W)
  const f3 = f2 + Math.round(200 + rng() * 900);            // mid-deck exit (W / WD)
  const f4 = f3 + Math.round(200 + rng() * 900);            // finish straight (W / WD / WA)
  return [
    { fEnd: f0, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f1, mask: [1, 3, 9][Math.floor(rng() * 3)] },
    { fEnd: f2, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f3, mask: [1, 3][Math.floor(rng() * 2)] },
    { fEnd: f4, mask: [3, 1, 9][Math.floor(rng() * 3)] },
    { fEnd: 22400, mask: [1, 3][Math.floor(rng() * 2)] },
  ];
}

function mutateDeck(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const idx = Math.floor(rng() * Math.max(1, segs.length - 1));
    if (r < 0.50 && segs.length > 2) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 140 : 10));
      const lo = idx === 0 ? START_FRAME + 5 : segs[idx - 1].fEnd + 4;
      const hi = idx === segs.length - 2 ? 22100 : segs[idx + 1].fEnd - 4;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.72 && segs.length > 3) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 100 : 8));
      const lo = idx === 0 ? START_FRAME + 5 : segs[idx - 1].fEnd + 4;
      const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 3));
      const hi = endK >= segs.length - 1 ? 22100 : segs[endK].fEnd - 4;
      if (segs[idx].fEnd + df > lo && segs[endK - 1].fEnd + df < hi) {
        for (let k = idx; k < endK; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.86) {
      segs[idx].mask = [1, 3, 9][Math.floor(rng() * 3)];
    } else if (r < 0.94 && segs.length < 16) {
      const prevF = idx === 0 ? START_FRAME : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 20) {
        segs.splice(idx, 0, { fEnd: Math.round(prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5)), mask: [1, 3, 9][Math.floor(rng() * 3)] });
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
  clean[clean.length - 1].fEnd = 22400;
  return clean;
}

function evalDeck(sim, carId, baseSnap, segs, cutoffF = 22200, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, finishF = -1, finV = 0, finZ = 0, minY = 999, minX = 999;
  for (let f = START_FRAME; f < cutoffF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (x < minX) minX = x;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, minY, prog: -minX };
}

if (process.env.MP_SURG4_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [];
  let bestFin = 99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const cand = (pool.length === 0 || (pool.length < 6 && rng() < 0.4) || rng() < 0.1)
      ? randomCleanDeck(rng)
      : mutateDeck(pool[Math.floor(rng() * pool.length)], rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalDeck(sim, carId, baseSnap, cand, bestFin < 99999 ? bestFin + 60 : 22200);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin + 30) process.send({ type: "hit", segs: cand, res });
    }
    if (evals % 40 === 0) await new Promise(r => setImmediate(r));
    if (evals % 500 === 0) {
      process.send({ type: "stat", evals: 500, fins });
      fins = 0;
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

  console.log(`MP SURGERY S4 Final Deck (${N_PROCS} OS processes!) | Seed=${path.basename(SEED_PATH)} | Replacing f=${START_FRAME}..Fin (35 noisy segs -> 6 clean segs!)`);
  let bestFin = 99999;
  let pool = [];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalDeck(sim0, car0, baseSnap, segs, 22400, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `deck_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_deck_wr.replay"), str);
      console.log(`  💾 SAVED -> runs/surgery_s4/deck_${tag}.replay`);
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_SURG4_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 4000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW DECK WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | finZ=${r.finZ.toFixed(1)} | segs=${msg.segs.length}`);
          saveWR(msg.segs, `${(r.finishF/1000).toFixed(3)}s`);
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 14) pool.length = 14;
        if (improved || totalFins % 60 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

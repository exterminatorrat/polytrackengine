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
const START_FRAME = Number(process.argv[3] || 15250);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_FRAME = 22250;

// Clean full-throttle + optional air-pitch masks: W=1, WD=3, WA=9, WS=5, WSD=7, WSA=13
const AIR_MASKS = [1, 3, 9, 5, 7, 13, 0];
const DECK_MASKS = [1, 3, 9];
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

// Clean 10-segment Jump-2 ramp -> mid-air attitude -> smooth Final Deck inner-curb sprint (NO 3-second braking!)
function randomCleanS4(rng) {
  const f0 = 30 + rng() * 250;          // ramp lip cut (WD / W / WA)
  const f1 = f0 + 40 + rng() * 300;     // lip exit (W / WA / WS)
  const f2 = f1 + 400 + rng() * 1400;   // early air flight (mostly W!)
  const f3 = f2 + 100 + rng() * 900;    // mid/late air attitude (W / WS / WA / WD)
  const f4 = f3 + 200 + rng() * 900;    // pre-touchdown straighten (W / WD / WA)
  const f5 = f4 + 250 + rng() * 900;    // touchdown + initial right carve onto inner curb (WD / W)
  const f6 = f5 + 300 + rng() * 1100;   // inner red-and-white curb apex (WD / W)
  const f7 = f6 + 300 + rng() * 1100;   // mid-deck carve (WD / W)
  const f8 = f7 + 300 + rng() * 1100;   // exit onto finish straight (W / WD)
  return [
    { fEnd: f0, mask: [3, 1, 9][Math.floor(rng() * 3)] },
    { fEnd: f1, mask: [1, 9, 3, 5][Math.floor(rng() * 4)] },
    { fEnd: f2, mask: rng() < 0.70 ? 1 : AIR_MASKS[Math.floor(rng() * AIR_MASKS.length)] },
    { fEnd: f3, mask: rng() < 0.45 ? 1 : AIR_MASKS[Math.floor(rng() * AIR_MASKS.length)] },
    { fEnd: f4, mask: [1, 3, 9, 5][Math.floor(rng() * 4)] },
    { fEnd: f5, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f6, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f7, mask: [3, 1][Math.floor(rng() * 2)] },
    { fEnd: f8, mask: [1, 3][Math.floor(rng() * 2)] },
    { fEnd: 7500, mask: 3 },
  ];
}

function mutateS4(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.44 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 220 : 18);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      const hi = idx === segs.length - 2 ? 7000 : segs[idx + 1].fEnd - 5;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.66 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 160 : 15);
      const lo = idx === 0 ? 5 : segs[idx - 1].fEnd + 5;
      if (segs[idx].fEnd + df > lo) {
        const endK = rng() < 0.45 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
        for (let k = idx; k < endK; k++) segs[k].dEnd !== undefined ? null : (segs[k].fEnd += df);
      }
    } else if (r < 0.84) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const isAir = segs[idx].fEnd < 3400;
      segs[idx].mask = isAir ? AIR_MASKS[Math.floor(rng() * AIR_MASKS.length)] : DECK_MASKS[Math.floor(rng() * DECK_MASKS.length)];
    } else if (r < 0.93 && segs.length < 24) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 25) {
        segs.splice(idx, 0, { fEnd: prevF + (segs[idx].fEnd - prevF) * (0.2 + rng() * 0.6), mask: [1, 3, 9][Math.floor(rng() * 3)] });
      }
    } else if (segs.length > 6) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 5;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].fEnd < prev + 5) segs[i].fEnd = prev + 5;
    prev = segs[i].fEnd;
  }
  segs[segs.length - 1].fEnd = 7500;
  return segs;
}

function evalCleanS4(sim, carId, baseSnap, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, launchV = 0, v18800 = 0, maxZ = -999, minX = 999;

  for (let f = startF; f < cutoffF; f++) {
    const dt = f - startF;
    while (si < segs.length - 1 && dt >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);

    const x = s.position.x, y = s.position.y, z = s.position.z;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (launchV === 0 && z >= -25) launchV = s.speedKmh;
    if (f + 1 === 18800) v18800 = s.speedKmh;
    if (z > maxZ) maxZ = z;
    if (z > 160 && y >= 19.5 && y <= 23.0 && x < minX) minX = x;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  const prog = maxZ + (minX < 999 ? Math.max(0, -130 - minX) * 2.5 : 0) + v18800 * 0.5;
  return { finishF, finV, finZ, minY, launchV, v18800, maxZ, prog };
}

if (process.env.MP_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [];
  let bestFin = 99999, bestProg = -999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; bestProg = msg.bestProg; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    let cand;
    if (pool.length === 0 || (bestFin === 99999 && rng() < 0.30) || (bestFin < 99999 && rng() < 0.08)) {
      cand = randomCleanS4(rng);
    } else {
      cand = mutateS4(pool[Math.floor(rng() * pool.length)], rng() < 0.55 ? "macro" : "fine", rng);
    }
    const cutoff = bestFin < 99999 ? bestFin + 100 : MAX_FRAME;
    const res = evalCleanS4(sim, carId, baseSnap, START_FRAME, cand, cutoff);
    evals++;
    if (res.finishF > 0) {
      fins++;
      if (res.finishF < bestFin + 50 || res.v18800 > 188) process.send({ type: "cand", segs: cand, res });
    } else if (bestFin === 99999 && res.prog > bestProg - 30) {
      process.send({ type: "cand", segs: cand, res });
    }
    if (evals % 25 === 0) {
      await new Promise(r => setImmediate(r));
    }
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  console.log(`MP Clean-Landing S4 Explorer (${N_PROCS} OS processes!) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME}`);
  console.log(`  Goal: Eliminate 21.947s's 3-sec mid-air WS brake (-24 km/h touchdown scrub: v18800=174.3 -> 195+ km/h) -> sub-21.91s!`);

  let bestFin = 99999, bestProg = -999, maxV188 = 0;
  let pool = [];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(segs) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalCleanS4(sim0, car0, baseSnap, START_FRAME, segs, MAX_FRAME, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      fs.mkdirSync(path.join(REPO, "runs"), { recursive: true });
      const str = rec.serialize() + "\n";
      const name = `clean_s4_${(v.finishF / 1000).toFixed(3)}s.replay`;
      fs.writeFileSync(path.join(REPO, "runs", name), str);
      if (v.finishF < 21947) {
        fs.writeFileSync(path.join(REPO, "replays/summer1_wr_latest.replay"), str);
        console.log(`  💾 SAVED NEW ALL-TIME WR -> runs/${name} & replays/summer1_wr_latest.replay!!`);
      } else {
        console.log(`  💾 Saved -> runs/${name}`);
      }
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestFin, bestProg }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3) + "s" : "DNF (prog=" + bestProg.toFixed(0) + ")"} | maxV188=${maxV188.toFixed(1)}`);
        }
      } else if (msg.type === "cand") {
        const r = msg.res;
        if (r.finishF > 0 && r.v18800 > maxV188) maxV188 = r.v18800;
        let improved = false;
        if (r.finishF > 0) {
          if (bestFin === 99999) {
            pool = [];
            console.log(`🎯 FIRST CLEAN-LANDING FINISH: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | v18800=${r.v18800.toFixed(1)} | launchV=${r.launchV.toFixed(1)}`);
          }
          if (r.finishF < bestFin) {
            bestFin = r.finishF; improved = true;
            console.log(`🏆🏆🏆 NEW CLEAN-S4 PB: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | v18800=${r.v18800.toFixed(1)} | launchV=${r.launchV.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
            saveWR(msg.segs);
          }
          pool.push({ segs: msg.segs, res: r });
          pool.sort((a, b) => a.res.finishF - b.res.finishF);
          if (pool.length > 14) pool.length = 14;
        } else if (bestFin === 99999) {
          if (r.prog > bestProg) { bestProg = r.prog; improved = true; }
          pool.push({ segs: msg.segs, res: r });
          pool.sort((a, b) => b.res.prog - a.res.prog);
          if (pool.length > 14) pool.length = 14;
        }
        if (improved || totalFins % 35 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3) + "s" : "DNF"} | maxV188=${maxV188.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

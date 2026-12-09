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

// CLI: node scripts/tas/mp_coupled_shredder.mjs <seedReplay> <minF> <maxF> <nProcs> <seconds> [outTag]
// Hybrid Duration-Space + Timestamp-Space + Chatter-Deletion Segment Shredder with Snapshot Caching!
// Mutates segments in [minF, maxF] while automatically shifting the 1000Hz Final Deck tail in lockstep!
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const MIN_F = Number(process.argv[3] || 0);
const MAX_F = Number(process.argv[4] || 15600);
const N_PROCS = Number(process.argv[5] || 16);
const DURATION_SEC = Number(process.argv[6] || 240);
const OUT_TAG = process.argv[7] || `coupled_${MIN_F}_${MAX_F}`;
const OUT_DIR = path.join(REPO, "runs/coupled_shredder", OUT_TAG);

// Convert replay into compact run-length segments: [{ key: 0..15, dur: ms }, ...]
// key bits: 1=up, 2=down, 4=left, 8=right
function replayToSegs(toggles, maxLen = 22500) {
  const segs = [];
  let curK = -1, curDur = 0;
  for (let f = 0; f < maxLen; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const k = (c.up ? 1 : 0) | (c.down ? 2 : 0) | (c.left ? 4 : 0) | (c.right ? 8 : 0);
    if (k === curK) curDur++;
    else {
      if (curDur > 0) segs.push({ k: curK, d: curDur });
      curK = k; curDur = 1;
    }
  }
  if (curDur > 0) segs.push({ k: curK, d: curDur });
  return segs;
}

function keyToCtrl(k) {
  return { up: (k & 1) !== 0, down: (k & 2) !== 0, left: (k & 4) !== 0, right: (k & 8) !== 0, reset: false };
}

function segsToReplayStr(segs) {
  const rec = new ReplayRecorder();
  for (const s of segs) {
    const c = keyToCtrl(s.k);
    for (let i = 0; i < s.d; i++) rec.recordFrame(c);
  }
  return rec.serialize() + "\n";
}

// Build cumulative start frames & snapshot checkpoints every 2000ms up to 16000ms
const SNAP_FRAMES = [0, 2000, 4000, 6000, 8000, 8800, 10500, 12400, 14200, 15200];

function buildSnapshots(sim, carId, segs) {
  const snaps = new Map();
  sim.resetCar(carId);
  snaps.set(0, sim.snapshot());
  let f = 0, snapIdx = 1;
  let fin = -1, finV = 0, minY = 999;
  for (let si = 0; si < segs.length && f < 22500; si++) {
    const c = keyToCtrl(segs[si].k);
    for (let j = 0; j < segs[si].d && f < 22500; j++) {
      const s = sim.step(carId, c, 1);
      f++;
      if (s.position.y < minY) minY = s.position.y;
      while (snapIdx < SNAP_FRAMES.length && f === SNAP_FRAMES[snapIdx]) {
        snaps.set(SNAP_FRAMES[snapIdx], sim.snapshot());
        snapIdx++;
      }
      if (s.hasFinished) { fin = f; finV = s.speedKmh; break; }
    }
    if (fin > 0) break;
  }
  return { snaps, fin, finV, minY };
}

// Fast eval from earliest mutated frame using cached snapshot!
function evalSegsFrom(sim, carId, snaps, segs, mutStartF, cutoffF) {
  let startF = 0;
  for (let i = SNAP_FRAMES.length - 1; i >= 0; i--) {
    if (SNAP_FRAMES[i] <= mutStartF && snaps.has(SNAP_FRAMES[i])) {
      startF = SNAP_FRAMES[i];
      break;
    }
  }
  sim.restore(snaps.get(startF));
  let f = 0, minY = 999, fin = -1, finV = 0;
  for (let si = 0; si < segs.length && f < cutoffF; si++) {
    const d = segs[si].d;
    if (f + d <= startF) { f += d; continue; }
    const skip = f < startF ? startF - f : 0;
    const rem = Math.min(d - skip, cutoffF - (f + skip));
    const c = keyToCtrl(segs[si].k);
    f += skip;
    for (let j = 0; j < rem; j++) {
      const s = sim.step(carId, c, 1, cutoffF);
      f++;
      const y = s.position.y;
      if (y < minY) minY = y;
      if (y < 0.22) return { fin: -1, finV: 0, minY };
      if (s.hasFinished) { fin = f; finV = s.speedKmh; return { fin, finV, minY }; }
    }
  }
  return { fin, finV, minY };
}

function getSegStarts(segs) {
  const starts = new Int32Array(segs.length);
  let f = 0;
  for (let i = 0; i < segs.length; i++) { starts[i] = f; f += segs[i].d; }
  return starts;
}

// Mutate segments in [MIN_F, MAX_F] using 5 high-leverage TAS operators:
// 0: Duration-space nudge (shifts all downstream segments automatically!)
// 1: Timestamp-space boundary slide (preserves downstream timing!)
// 2: Coupled pair (duration nudge + compensating tail shift at ~15250 or opposite-neighbor nudge)
// 3: Chatter deletion / merge (deletes a short noisy segment <= 40ms, smoothing start or U-turn!)
// 4: Micro-key flip or insert (e.g. D/SD -> WD/W to shed unnecessary braking, or W -> WA/WD to hug walls!)
function mutateSegs(baseSegs, starts) {
  // Find segment indices overlapping [MIN_F, MAX_F]
  const idxs = [];
  for (let i = 0; i < baseSegs.length; i++) {
    if (starts[i] >= MIN_F && starts[i] < MAX_F) idxs.push(i);
  }
  if (idxs.length < 3) return null;

  const segs = baseSegs.map(s => ({ k: s.k, d: s.d }));
  const nMuts = Math.random() < 0.55 ? 1 : (Math.random() < 0.75 ? 2 : 3);
  let earliestF = 99999;

  for (let m = 0; m < nMuts; m++) {
    const pick = idxs[Math.floor(Math.random() * idxs.length)];
    if (starts[pick] < earliestF) earliestF = starts[pick];
    const r = Math.random();
    const scale = Math.random() < 0.5 ? 6 : (Math.random() < 0.8 ? 18 : 45);
    const delta = Math.round((Math.random() * 2 - 1) * scale) || (Math.random() < 0.5 ? 1 : -1);

    if (r < 0.35) {
      // Op 0: Duration-space nudge (automatically shifts entire downstream lap in lockstep!)
      segs[pick].d = Math.max(1, segs[pick].d + delta);
    } else if (r < 0.65 && pick + 1 < segs.length) {
      // Op 1: Timestamp-space boundary slide (keeps downstream timing locked)
      const d = Math.max(-segs[pick].d + 1, Math.min(segs[pick + 1].d - 1, delta));
      segs[pick].d += d;
      segs[pick + 1].d -= d;
    } else if (r < 0.80 && segs[pick].d <= 45) {
      // Op 3: Chatter deletion / merge (smooths out noisy PPO taps & choppy U-turn brakes!)
      if (Math.random() < 0.5 && pick > 0) {
        segs[pick - 1].d += segs[pick].d; // replace with previous key
      }
      segs[pick].d = 0; // delete (either duration-shift or merged above)
    } else if (r < 0.92) {
      // Op 4: Shed brake/coast (D/SD -> WD/W) or nudge steering (W -> WA/WD)
      const k = segs[pick].k;
      if ((k & 1) === 0 && Math.random() < 0.7) {
        // Turn coast/brake into throttle (W)
        segs[pick].k = (k & ~2) | 1;
      } else {
        // Flip steering bit
        const steerChoices = [1, 5, 9]; // W, WA, WD
        segs[pick].k = steerChoices[Math.floor(Math.random() * 3)];
      }
    } else if (segs[pick].d >= 20) {
      // Op 5: Split a long straight/turn segment to insert a wall-hugging pulse!
      const splitAt = Math.floor(segs[pick].d * (0.2 + Math.random() * 0.6));
      const pulseD = Math.min(segs[pick].d - splitAt - 1, Math.max(2, Math.floor(Math.random() * 25)));
      if (pulseD >= 2) {
        const origK = segs[pick].k;
        const steerChoices = [1, 5, 9];
        const newK = steerChoices[Math.floor(Math.random() * 3)];
        const rem = segs[pick].d - splitAt - pulseD;
        segs[pick].d = splitAt;
        segs.splice(pick + 1, 0, { k: newK, d: pulseD }, { k: origK, d: rem });
      }
    }
  }

  // Compact zero-duration & adjacent identical segments
  const clean = [];
  for (const s of segs) {
    if (s.d <= 0) continue;
    if (clean.length > 0 && clean[clean.length - 1].k === s.k) clean[clean.length - 1].d += s.d;
    else clean.push(s);
  }
  return { segs: clean, earliestF };
}

if (process.env.SHRED_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  let curSegs = null, curStarts = null, curSnaps = null;
  let bestFin = 22200, bestFinV = 0;
  let running = true;

  process.on("message", (msg) => {
    if (msg.type === "update") {
      curSegs = msg.segs;
      curStarts = getSegStarts(curSegs);
      const b = buildSnapshots(sim, carId, curSegs);
      curSnaps = b.snaps;
      bestFin = msg.bestFin;
      bestFinV = msg.bestFinV;
    } else if (msg.type === "stop") {
      running = false;
      process.exit(0);
    }
  });

  // Wait for initial state
  while (!curSegs && running) await new Promise(r => setTimeout(r, 10));

  let evals = 0, fins = 0;
  while (running) {
    const mut = mutateSegs(curSegs, curStarts);
    if (mut) {
      const res = evalSegsFrom(sim, carId, curSnaps, mut.segs, mut.earliestF, bestFin + 2);
      evals++;
      if (res.fin > 0 && res.minY >= 0.22) {
        fins++;
        if (res.fin < bestFin || (res.fin === bestFin && res.finV > bestFinV + 0.05)) {
          bestFin = res.fin;
          bestFinV = res.finV;
          curSegs = mut.segs;
          curStarts = getSegStarts(curSegs);
          curSnaps = buildSnapshots(sim, carId, curSegs).snaps;
          try { process.send({ type: "wr", fin: res.fin, finV: res.finV, minY: res.minY, segs: curSegs }); } catch {}
        }
      }
    }
    if (evals % 40 === 0) {
      try { process.send({ type: "hb", evals: 40, fins }); } catch {}
      fins = 0;
      await new Promise(r => setImmediate(r));
    }
  }
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let bestSegs = replayToSegs(seedT, 22200);
  const baseB = buildSnapshots(sim0, car0, bestSegs);
  let bestFin = baseB.fin;
  let bestFinV = baseB.finV;

  console.log(`=== Coupled Duration+Timestamp+Chatter Shredder (${N_PROCS} OS procs) | [${MIN_F}..${MAX_F}] | ${DURATION_SEC}s ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Segs=${bestSegs.length} | Baseline=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} | minY=${baseB.minY.toFixed(3)}`);

  const workers = [];
  let totalEvals = 0, totalFins = 0;
  const t0 = Date.now();

  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, SHRED_WORKER: "1", MP_WID: String(i + 1) },
    });
    w.on("message", (msg) => {
      if (msg.type === "hb") {
        totalEvals += msg.evals;
        totalFins += msg.fins;
      } else if (msg.type === "wr") {
        if (msg.fin < bestFin || (msg.fin === bestFin && msg.finV > bestFinV + 0.05)) {
          // Independent full frame-0 verification before accepting!
          const v = buildSnapshots(sim0, car0, msg.segs);
          if (v.fin > 0 && v.minY >= 0.22 && (v.fin < bestFin || (v.fin === bestFin && v.finV > bestFinV + 0.05))) {
            const improvedTime = v.fin < bestFin;
            bestFin = v.fin;
            bestFinV = v.finV;
            bestSegs = msg.segs;
            const dt = ((Date.now() - t0) / 1000).toFixed(1);
            if (improvedTime) {
              console.log(`🏆🏆🏆 [${dt}s | ${totalEvals} evals] NEW COUPLED WR: ${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} km/h | segs=${bestSegs.length} | minY=${v.minY.toFixed(3)}!!`);
              const str = segsToReplayStr(bestSegs);
              fs.writeFileSync(path.join(OUT_DIR, `coupled_${(bestFin/1000).toFixed(3)}s.replay`), str);
              fs.writeFileSync(path.join(OUT_DIR, "best_coupled.replay"), str);
            } else {
              console.log(`⚡ [${dt}s] SPEED GAIN: ${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} km/h | segs=${bestSegs.length}`);
              fs.writeFileSync(path.join(OUT_DIR, "best_coupled.replay"), segsToReplayStr(bestSegs));
            }
            for (const other of workers) {
              try { other.send({ type: "update", segs: bestSegs, bestFin, bestFinV }); } catch {}
            }
          }
        }
      }
    });
    workers.push(w);
    w.send({ type: "update", segs: bestSegs, bestFin, bestFinV });
  }

  const timer = setInterval(() => {
    const dt = (Date.now() - t0) / 1000;
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals/Math.max(1,dt)).toFixed(0)}/s] evals=${totalEvals} fins=${totalFins} (${(100*totalFins/Math.max(1,totalEvals)).toFixed(1)}%) | bestWR=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} | segs=${bestSegs.length}`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`COUPLED SHREDDER DONE in ${dt.toFixed(1)}s | bestWR=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)}`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

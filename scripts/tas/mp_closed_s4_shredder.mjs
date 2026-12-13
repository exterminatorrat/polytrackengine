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

// CLI: node scripts/tas/mp_closed_s4_shredder.mjs <seedReplay> <minF> <maxF> <nProcs> <seconds> [outTag]
// Decouples S1+S2+S3 from S4 by driving the Final Deck (z >= 145) with a Closed-Loop Pure-Pursuit PWM driver!
// Eliminates the open-loop Final Deck local minimum so bold S1/S2/U-turn/wall-hug mutations finish cleanly!
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const MIN_F = Number(process.argv[3] || 0);
const MAX_F = Number(process.argv[4] || 15750);
const N_PROCS = Number(process.argv[5] || 16);
const DURATION_SEC = Number(process.argv[6] || 240);
const OUT_TAG = process.argv[7] || `cl_${MIN_F}_${MAX_F}`;
const OUT_DIR = path.join(REPO, "runs/closed_s4", OUT_TAG);

function replayToSegs(toggles, maxLen = 18600) {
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

function extractFinalDeckSpine(sim, carId) {
  const wrPath = path.join(REPO, "replays/summer1_wr_21.909s.replay");
  const rWR = ReplayRecorder.deserialize(fs.readFileSync(wrPath, "utf8").trim());
  sim.resetCar(carId);
  const spine = [];
  for (let f = 0; f < 21909; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(rWR, f), 1);
    if (f >= 18450 && f % 25 === 0) spine.push({ x: s.position.x, z: s.position.z });
  }
  spine.push({ x: -315, z: 283 });
  return spine;
}

const SNAP_FRAMES = [0, 2000, 4000, 6000, 8000, 8800, 10500, 12400, 14200, 15200];

function buildSnapshotsAndEval(sim, carId, spine, segs, recordRec = null) {
  const snaps = new Map();
  sim.resetCar(carId);
  snaps.set(0, sim.snapshot());
  let f = 0, snapIdx = 1, si = 0, sRem = segs[0]?.d || 0;
  let px = 0, pz = 0, errS = 0, dir = 0, spIdx = 0, closedLoop = false;
  let fin = -1, finV = 0, minY = 999, minZ = 999, cp1F = -1, cp2F = -1;

  for (let step = 0; step < 22600; step++) {
    let c;
    if (!closedLoop) {
      if (si < segs.length) {
        c = keyToCtrl(segs[si].k);
        if (--sRem <= 0) { si++; sRem = segs[si]?.d || 0; }
      } else {
        c = { up: true, down: false, left: false, right: false, reset: false };
      }
    } else {
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    }
    const s = sim.step(carId, c, 1);
    if (recordRec) recordRec.recordFrame(c);
    f++;
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (z < minZ) minZ = z;
    if (cp1F < 0 && x < -177.5 && y < 5 && z > -15) cp1F = f;
    if (cp2F < 0 && x > -115 && x < -85 && z > -86 && z < -68 && y > 6) cp2F = f;

    while (!closedLoop && snapIdx < SNAP_FRAMES.length && f === SNAP_FRAMES[snapIdx]) {
      snaps.set(SNAP_FRAMES[snapIdx], sim.snapshot());
      snapIdx++;
    }
    if (!closedLoop && cp2F > 0 && z >= 146 && y < 27) {
      closedLoop = true;
      spIdx = 0; errS = 0; dir = 0;
    }
    if (closedLoop && f % 2 === 0) {
      const vx = x - px, vz = z - pz, vn = Math.hypot(vx, vz) || 1;
      const fx = vx / vn, fz = vz / vn;
      const rx = -fz, rz = fx;
      while (spIdx < spine.length - 2 && Math.hypot(spine[spIdx].x - x, spine[spIdx].z - z) < 34) spIdx++;
      const tx = spine[spIdx].x - x, tz = spine[spIdx].z - z, tn = Math.hypot(tx, tz) || 1;
      const lat = (tx * rx + tz * rz) / tn;
      const u = Math.max(-1, Math.min(1, lat * 1.9));
      errS += u;
      if (errS >= 0.5) { dir = 1; errS -= 1; } else if (errS <= -0.5) { dir = -1; errS += 1; } else dir = 0;
    }
    px = x; pz = z;
    if (s.hasFinished) { fin = f; finV = s.speedKmh; break; }
  }
  return { snaps, fin, finV, minY, minZ, cp1F, cp2F };
}

function evalFromSnap(sim, carId, spine, snaps, segs, mutStartF, cutoffF) {
  let startF = 0;
  for (let i = SNAP_FRAMES.length - 1; i >= 0; i--) {
    if (SNAP_FRAMES[i] <= mutStartF && snaps.has(SNAP_FRAMES[i])) {
      startF = SNAP_FRAMES[i];
      break;
    }
  }
  sim.restore(snaps.get(startF));
  // Advance seg pointer to startF
  let f = 0, si = 0, sRem = 0;
  while (si < segs.length && f + segs[si].d <= startF) { f += segs[si].d; si++; }
  if (si < segs.length) { sRem = segs[si].d - (startF - f); f = startF; }
  else { f = startF; }

  let px = 0, pz = 0, errS = 0, dir = 0, spIdx = 0, closedLoop = false;
  let fin = -1, finV = 0, minY = 999, cp2Passed = startF > 14800;

  while (f < cutoffF) {
    let c;
    if (!closedLoop) {
      if (si < segs.length) {
        c = keyToCtrl(segs[si].k);
        if (--sRem <= 0) { si++; sRem = segs[si]?.d || 0; }
      } else {
        c = { up: true, down: false, left: false, right: false, reset: false };
      }
    } else {
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    }
    const s = sim.step(carId, c, 1, cutoffF);
    f++;
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) return { fin: -1, finV: 0, minY };
    if (!cp2Passed && x > -115 && x < -85 && z > -86 && z < -68 && y > 6) cp2Passed = true;
    if (!closedLoop && cp2Passed && z >= 146 && y < 27) {
      closedLoop = true;
      spIdx = 0; errS = 0; dir = 0;
    }
    if (closedLoop && f % 2 === 0) {
      const vx = x - px, vz = z - pz, vn = Math.hypot(vx, vz) || 1;
      const fx = vx / vn, fz = vz / vn;
      const rx = -fz, rz = fx;
      while (spIdx < spine.length - 2 && Math.hypot(spine[spIdx].x - x, spine[spIdx].z - z) < 34) spIdx++;
      const tx = spine[spIdx].x - x, tz = spine[spIdx].z - z, tn = Math.hypot(tx, tz) || 1;
      const lat = (tx * rx + tz * rz) / tn;
      const u = Math.max(-1, Math.min(1, lat * 1.9));
      errS += u;
      if (errS >= 0.5) { dir = 1; errS -= 1; } else if (errS <= -0.5) { dir = -1; errS += 1; } else dir = 0;
    }
    px = x; pz = z;
    if (s.hasFinished) { fin = f; finV = s.speedKmh; return { fin, finV, minY }; }
  }
  return { fin, finV, minY };
}

function getSegStarts(segs) {
  const starts = new Int32Array(segs.length);
  let f = 0;
  for (let i = 0; i < segs.length; i++) { starts[i] = f; f += segs[i].d; }
  return starts;
}

function mutateSegs(baseSegs, starts) {
  const idxs = [];
  for (let i = 0; i < baseSegs.length; i++) {
    if (starts[i] >= MIN_F && starts[i] < MAX_F) idxs.push(i);
  }
  if (idxs.length < 3) return null;

  const segs = baseSegs.map(s => ({ k: s.k, d: s.d }));
  const nMuts = Math.random() < 0.50 ? 1 : (Math.random() < 0.80 ? 2 : 3);
  let earliestF = 99999;

  for (let m = 0; m < nMuts; m++) {
    const pick = idxs[Math.floor(Math.random() * idxs.length)];
    if (starts[pick] < earliestF) earliestF = starts[pick];
    const r = Math.random();
    const scale = Math.random() < 0.45 ? 10 : (Math.random() < 0.80 ? 30 : 75);
    const delta = Math.round((Math.random() * 2 - 1) * scale) || (Math.random() < 0.5 ? 1 : -1);

    if (r < 0.35) {
      segs[pick].d = Math.max(1, segs[pick].d + delta);
    } else if (r < 0.65 && pick + 1 < segs.length) {
      const d = Math.max(-segs[pick].d + 1, Math.min(segs[pick + 1].d - 1, delta));
      segs[pick].d += d;
      segs[pick + 1].d -= d;
    } else if (r < 0.78 && segs[pick].d <= 55) {
      if (Math.random() < 0.5 && pick > 0) segs[pick - 1].d += segs[pick].d;
      segs[pick].d = 0;
    } else if (r < 0.90) {
      const k = segs[pick].k;
      if ((k & 1) === 0 && Math.random() < 0.75) segs[pick].k = (k & ~2) | 1;
      else segs[pick].k = [1, 5, 9][Math.floor(Math.random() * 3)];
    } else if (segs[pick].d >= 18) {
      const splitAt = Math.floor(segs[pick].d * (0.2 + Math.random() * 0.6));
      const pulseD = Math.min(segs[pick].d - splitAt - 1, Math.max(3, Math.floor(Math.random() * 35)));
      if (pulseD >= 3) {
        const origK = segs[pick].k;
        const newK = [1, 5, 9][Math.floor(Math.random() * 3)];
        const rem = segs[pick].d - splitAt - pulseD;
        segs[pick].d = splitAt;
        segs.splice(pick + 1, 0, { k: newK, d: pulseD }, { k: origK, d: rem });
      }
    }
  }

  const clean = [];
  for (const s of segs) {
    if (s.d <= 0) continue;
    if (clean.length > 0 && clean[clean.length - 1].k === s.k) clean[clean.length - 1].d += s.d;
    else clean.push(s);
  }
  return { segs: clean, earliestF };
}

if (process.env.CL_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const spine = extractFinalDeckSpine(sim, carId);
  let curSegs = null, curStarts = null, curSnaps = null;
  let bestFin = 22600, bestFinV = 0;
  let running = true;

  process.on("message", (msg) => {
    if (msg.type === "update") {
      curSegs = msg.segs;
      curStarts = getSegStarts(curSegs);
      curSnaps = buildSnapshotsAndEval(sim, carId, spine, curSegs).snaps;
      bestFin = msg.bestFin;
      bestFinV = msg.bestFinV;
    } else if (msg.type === "stop") {
      running = false;
      process.exit(0);
    }
  });

  while (!curSegs && running) await new Promise(r => setTimeout(r, 10));

  let evals = 0, fins = 0;
  while (running) {
    const mut = mutateSegs(curSegs, curStarts);
    if (mut) {
      const res = evalFromSnap(sim, carId, spine, curSnaps, mut.segs, mut.earliestF, bestFin + 15);
      evals++;
      if (res.fin > 0 && res.minY >= 0.22) {
        fins++;
        if (res.fin < bestFin || (res.fin === bestFin && res.finV > bestFinV + 0.1)) {
          bestFin = res.fin;
          bestFinV = res.finV;
          curSegs = mut.segs;
          curStarts = getSegStarts(curSegs);
          curSnaps = buildSnapshotsAndEval(sim, carId, spine, curSegs).snaps;
          try { process.send({ type: "wr", fin: res.fin, finV: res.finV, segs: curSegs }); } catch {}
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
  const spine0 = extractFinalDeckSpine(sim0, car0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  let bestSegs = replayToSegs(seedT, 18600);
  const baseB = buildSnapshotsAndEval(sim0, car0, spine0, bestSegs);
  let bestFin = baseB.fin > 0 ? baseB.fin : 22600;
  let bestFinV = baseB.finV;

  console.log(`=== Closed-Loop-S4 Decoupled Shredder (${N_PROCS} procs) | [${MIN_F}..${MAX_F}] | ${DURATION_SEC}s ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Segs=${bestSegs.length} | CL-Baseline=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} | CP1=${(baseB.cp1F/1000).toFixed(3)}s CP2=${(baseB.cp2F/1000).toFixed(3)}s leftZ=${baseB.minZ.toFixed(1)}`);

  const workers = [];
  let totalEvals = 0, totalFins = 0;
  const t0 = Date.now();

  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, CL_WORKER: "1", MP_WID: String(i + 1) },
    });
    w.on("message", (msg) => {
      if (msg.type === "hb") { totalEvals += msg.evals; totalFins += msg.fins; }
      else if (msg.type === "wr") {
        if (msg.fin < bestFin || (msg.fin === bestFin && msg.finV > bestFinV + 0.1)) {
          const rec = new ReplayRecorder();
          const v = buildSnapshotsAndEval(sim0, car0, spine0, msg.segs, rec);
          if (v.fin > 0 && v.minY >= 0.22 && (v.fin < bestFin || (v.fin === bestFin && v.finV > bestFinV + 0.1))) {
            const improved = v.fin < bestFin;
            bestFin = v.fin;
            bestFinV = v.finV;
            bestSegs = msg.segs;
            const dt = ((Date.now() - t0) / 1000).toFixed(1);
            const str = rec.serialize() + "\n";
            fs.writeFileSync(path.join(OUT_DIR, "best_cl.replay"), str);
            if (improved) {
              fs.writeFileSync(path.join(OUT_DIR, `cl_${(bestFin/1000).toFixed(3)}s.replay`), str);
              console.log(`🏆🚀 [${dt}s | ${totalEvals} evals] NEW CL-S4 WR: ${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} | CP1=${(v.cp1F/1000).toFixed(3)}s CP2=${(v.cp2F/1000).toFixed(3)}s leftZ=${v.minZ.toFixed(1)} | segs=${bestSegs.length}`);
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
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals/Math.max(1,dt)).toFixed(0)}/s] evals=${totalEvals} fins=${totalFins} (${(100*totalFins/Math.max(1,totalEvals)).toFixed(1)}%) | bestCL=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)} | segs=${bestSegs.length}`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`CLOSED-LOOP-S4 SHREDDER DONE in ${dt.toFixed(1)}s | bestCL=${(bestFin/1000).toFixed(3)}s @ ${bestFinV.toFixed(1)}`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

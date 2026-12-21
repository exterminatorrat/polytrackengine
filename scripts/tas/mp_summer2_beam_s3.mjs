// Summer 2 Global Receding-Horizon Beam Search over Sector 3 (f=START_FRAME -> Finish).
// Zero local minima: explores all landing drifts, wallride heights, and inside finish-gate exits
// simultaneously on N_PROCS cores using 1000 Hz PWM macro-actions.
//
// Usage:
//   node scripts/tas/mp_summer2_beam_s3.mjs <seedReplay> <startFrame> <nProcs> <beamW> <chunkMs> <outDir>
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { forwardVectorFromQuat, applyInvQuat } from "../../sim/geometry.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer2.track");

const SEED_PATH = path.resolve(process.argv[2] || path.join(REPO, "replays/summer2_wr_15.341s.replay"));
const START_FRAME = Number(process.argv[3] || 9700);
const N_PROCS = Number(process.argv[4] || 8);
const BEAM_W = Number(process.argv[5] || 96);
const CHUNK_MS = Number(process.argv[6] || 150);
const OUT_DIR = path.resolve(process.argv[7] || path.join(REPO, "runs/summer2/beam_s3_r1"));

// 8 clean 1000Hz full-throttle / WSR-drift macro-actions
const ACTIONS = [
  { name: "W",     steer:  0.00, down: false }, // 0: straight full gas
  { name: "WR35",  steer:  0.35, down: false }, // 1: gentle right
  { name: "WR70",  steer:  0.70, down: false }, // 2: medium-hard right
  { name: "WR",    steer:  1.00, down: false }, // 3: full-lock right
  { name: "WL50",  steer: -0.50, down: false }, // 4: medium left (exit straighten)
  { name: "WL",    steer: -1.00, down: false }, // 5: full left
  { name: "WSR",   steer:  1.00, down: true  }, // 6: drift-brake right
  { name: "WSR50", steer:  0.50, down: true  }, // 7: gentle drift-brake right
];

// 3D arc waypoints from CP1 (198,15,-287) -> Wallride (289,32,-180) -> Finish (120,15,-80)
const ARC_PTS = [
  [198, 15.3, -287],
  [230, 15.3, -284],
  [258, 15.3, -274],
  [278, 17.0, -256],
  [288, 25.0, -234],
  [289.6, 33.0, -205],
  [289.6, 34.0, -175],
  [288.5, 29.0, -145],
  [278, 17.5, -116],
  [255, 15.3, -95],
  [225, 15.3, -84],
  [185, 15.3, -80],
  [145, 15.3, -80],
  [120, 15.3, -80],
];

function arcProgress(x, y, z) {
  let bestD = 1e9, bestS = 0, cum = 0;
  for (let i = 0; i < ARC_PTS.length - 1; i++) {
    const [x0, y0, z0] = ARC_PTS[i], [x1, y1, z1] = ARC_PTS[i + 1];
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    const len2 = dx * dx + dy * dy + dz * dz;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy + (z - z0) * dz) / len2));
    const px = x0 + t * dx, py = y0 + t * dy, pz = z0 + t * dz;
    const d = Math.hypot(x - px, (y - py) * 0.5, z - pz);
    const len = Math.sqrt(len2);
    if (d < bestD) { bestD = d; bestS = cum + t * len; }
    cum += len;
  }
  return { s: bestS, latErr: bestD };
}

// 1000 Hz closed-loop Pure-Pursuit rollout from wallride exit straight through the finish gate!
function rolloutPurePursuitFinish(sim, carId, startFrame, targetZ, cutoffF, recordRec = null) {
  let accS = 0, minY = 999, maxY = 0;
  let s = null;
  for (let f = startFrame; f < cutoffF; f++) {
    let c;
    if (!s) {
      c = { up: true, down: false, left: false, right: true, reset: false };
    } else {
      const p = s.position;
      // Aim 28m ahead along -X toward targetZ (inside edge of finish gate is z=-84.5, center -80, outer -75.5)
      const lookX = Math.max(90, p.x - 28);
      const tgtZ = p.x > 235 ? (targetZ - 6) : targetZ;
      const loc = applyInvQuat(lookX - p.x, 15.3 - p.y, tgtZ - p.z, s.quaternion);
      const u = Math.max(-1, Math.min(1, -4.5 * Math.atan2(loc[0], Math.max(0.5, loc[2]))));
      accS += u;
      let left = false, right = false;
      if (accS >= 0.5) { right = true; accS -= 1; }
      else if (accS <= -0.5) { left = true; accS += 1; }
      c = { up: true, down: false, left, right, reset: false };
    }
    s = sim.step(carId, c, 1);
    if (recordRec) recordRec.recordFrame(c);
    if (s.position.y < minY) minY = s.position.y;
    if (s.position.y > maxY) maxY = s.position.y;
    if (s.position.y < 1.0) return { finF: -1 };
    if (s.hasFinished) return { finF: f + 1, finV: s.speedKmh, finZ: s.position.z, minY, maxY };
  }
  return { finF: -1 };
}

function evalSeq(sim, carId, baseSnap, seq, cutoffF, recordRec = null, ppTargetZ = null) {
  sim.restore(baseSnap);
  let accS = 0, minY = 999, maxY = 0, finF = -1, finV = 0, finZ = 0;
  let lastS = null;
  let endF = START_FRAME;
  for (let step = 0; step < seq.length; step++) {
    const a = ACTIONS[seq[step]];
    for (let k = 0; k < CHUNK_MS; k++) {
      const f = START_FRAME + step * CHUNK_MS + k;
      if (f >= cutoffF) break;
      endF = f + 1;
      accS += a.steer;
      let left = false, right = false;
      if (accS >= 0.5) { right = true; accS -= 1; }
      else if (accS <= -0.5) { left = true; accS += 1; }
      const c = { up: true, down: a.down, left, right, reset: false };
      const s = sim.step(carId, c, 1);
      if (recordRec) recordRec.recordFrame(c);
      lastS = s;
      const p = s.position;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      if (p.y < 1.0 || p.y > 46.0) return { dead: true, finF: -1, minY };
      if (s.hasFinished) {
        finF = f + 1; finV = s.speedKmh; finZ = p.z;
        return { dead: false, finF, finV, finZ, minY, maxY, s: 999, spd: finV, x: p.x, y: p.y, z: p.z, fwdZ: 0, ppZ: null };
      }
    }
    if (START_FRAME + (step + 1) * CHUNK_MS >= cutoffF) break;
  }
  if (!lastS) return { dead: true, finF: -1, minY };
  const p = lastS.position;
  // If recording with a specific Pure-Pursuit finish targetZ, finish the rollout now
  if (ppTargetZ !== null) {
    const pp = rolloutPurePursuitFinish(sim, carId, endF, ppTargetZ, cutoffF, recordRec);
    if (pp.finF > 0) return { dead: false, finF: pp.finF, finV: pp.finV, finZ: pp.finZ, minY: Math.min(minY, pp.minY), maxY: Math.max(maxY, pp.maxY), ppZ: ppTargetZ };
    return { dead: true, finF: -1, minY };
  }
  const ap = arcProgress(p.x, p.y, p.z);
  if (ap.latErr > 32 || lastS.speedKmh < 80) return { dead: true, finF: -1, minY };
  const fwd = forwardVectorFromQuat(lastS.quaternion);
  // Once exiting the wallride (z > -165, x < 289, y < 34), test 1000 Hz Pure-Pursuit straight to finish!
  let ppBestFin = -1, ppBestZ = null, ppBestV = 0, ppBestFinZ = 0;
  if (p.z > -165 && p.x < 289 && p.y < 34 && lastS.speedKmh > 170) {
    const exitSnap = sim.snapshot();
    for (const tz of [-83.8, -80.0, -76.2]) {
      sim.restore(exitSnap);
      const pp = rolloutPurePursuitFinish(sim, carId, endF, tz, cutoffF);
      if (pp.finF > 0 && (ppBestFin < 0 || pp.finF < ppBestFin)) {
        ppBestFin = pp.finF; ppBestZ = tz; ppBestV = pp.finV; ppBestFinZ = pp.finZ;
      }
    }
  }
  return {
    dead: false,
    finF: ppBestFin,
    finV: ppBestV,
    finZ: ppBestFinZ,
    ppZ: ppBestZ,
    minY,
    maxY,
    s: ap.s,
    latErr: ap.latErr,
    spd: lastS.speedKmh,
    x: p.x,
    y: p.y,
    z: p.z,
    fwdZ: fwd[2],
  };
}

if (process.env.S2_BEAM_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();
  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map((it) => ({
        idx: it.idx,
        res: evalSeq(sim, carId, baseSnap, it.seq, msg.cutoffF),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, S2_BEAM_WORKER: "1" } }));
  }

  let beam = [{ seq: [] }];
  let bestFin = 15600;
  const maxSteps = Math.ceil((15650 - START_FRAME) / CHUNK_MS);
  const t0 = Date.now();
  console.log(`START Summer 2 S3 Beam Search | from=${START_FRAME} chunk=${CHUNK_MS}ms beamW=${BEAM_W} steps=${maxSteps} procs=${N_PROCS}`);

  const saveFinish = (seq, finF, ppZ = null) => {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      rec.recordFrame(c);
      sim0.step(car0, c, 1);
    }
    const snap = sim0.snapshot();
    const r = evalSeq(sim0, car0, snap, seq, finF + 20, rec, ppZ);
    if (r.finF <= 0 || r.minY < 0.25) return null;
    const str = rec.serialize();
    // Re-verify from frame 0
    const tCheck = ReplayRecorder.deserialize(str);
    sim0.resetCar(car0);
    let vFin = -1, vMinY = 999, vSpd = 0, vZ = 0;
    for (let f = 0; f < r.finF + 30; f++) {
      const s = sim0.step(car0, ReplayRecorder.getControlsAtFrame(tCheck, f), 1);
      if (s.position.y < vMinY) vMinY = s.position.y;
      if (s.hasFinished) { vFin = f + 1; vSpd = s.speedKmh; vZ = s.position.z; break; }
    }
    if (vFin <= 0 || vMinY < 0.25) return null;
    fs.writeFileSync(path.join(OUT_DIR, `s2_beam_${(vFin/1000).toFixed(3)}s.replay`), str + "\n");
    fs.writeFileSync(path.join(OUT_DIR, "latest.replay"), str + "\n");
    return { vFin, vSpd, vZ, maxY: r.maxY };
  };

  for (let step = 0; step < maxSteps; step++) {
    const cands = [];
    for (const item of beam) {
      for (let a = 0; a < ACTIONS.length; a++) {
        // After step 4 (post-landing), skip brake actions most of the time? Keep WSR available on wallride entry too!
        if (step > 18 && ACTIONS[a].down) continue; // no braking on exit straight
        cands.push({ seq: [...item.seq, a] });
      }
    }
    if (cands.length === 0) break;

    const chunks = Array.from({ length: N_PROCS }, () => []);
    for (let i = 0; i < cands.length; i++) chunks[i % N_PROCS].push({ idx: i, seq: cands[i].seq });
    const resArr = new Array(cands.length);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      if (chunks[wi].length === 0) return resolve();
      const onMsg = (msg) => {
        if (msg.type === "res") {
          w.off("message", onMsg);
          for (const it of msg.results) resArr[it.idx] = it.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi], cutoffF: bestFin + 200 });
    })));

    const alive = [];
    let stepFins = 0;
    for (let i = 0; i < cands.length; i++) {
      const r = resArr[i];
      if (!r || r.dead) continue;
      if (r.finF > 0) {
        stepFins++;
        if (r.finF < bestFin) {
          const v = saveFinish(cands[i].seq, r.finF, r.ppZ);
          if (v && v.vFin < bestFin) {
            bestFin = v.vFin;
            console.log(`STEP ${String(step+1).padStart(2)} *** NEW BEAM PB ${(v.vFin/1000).toFixed(3)}s *** | maxY=${v.maxY.toFixed(1)} finZ=${v.vZ.toFixed(1)} spd=${v.vSpd.toFixed(1)} (${((Date.now()-t0)/1000).toFixed(1)}s)`);
          }
        }
        // Keep expanding in beam if it was a Pure-Pursuit lookahead finish (not yet physically finished)
        if (r.ppZ === null) continue;
      }
      // Score: arc progress + speed bonus - lateral error - wallride height penalty (stay low!)
      const yPen = Math.max(0, r.y - 24) * 1.4;
      const turnBonus = r.z < -225 ? r.fwdZ * 18.0 : 0;
      const sc = r.s + r.spd * 0.14 - r.latErr * 0.6 - yPen + turnBonus;
      alive.push({ seq: cands[i].seq, r, sc });
    }

    // Diversity-preserving beam selection: bucket by (x/4, y/4, z/4, speed/12, fwdZ*6)
    alive.sort((a, b) => b.sc - a.sc);
    const buckets = new Map();
    const nextBeam = [];
    for (const item of alive) {
      const key = `${Math.floor(item.r.x / 4)},${Math.floor(item.r.y / 4)},${Math.floor(item.r.z / 4)},${Math.floor(item.r.spd / 12)},${Math.round(item.r.fwdZ * 6)}`;
      const cnt = buckets.get(key) || 0;
      if (cnt < 2) {
        buckets.set(key, cnt + 1);
        nextBeam.push({ seq: item.seq, r: item.r, sc: item.sc });
        if (nextBeam.length >= BEAM_W) break;
      }
    }
    beam = nextBeam;
    const top = beam[0];
    if ((step + 1) % 4 === 0 || stepFins > 0 || step === 0) {
      const tF = START_FRAME + (step + 1) * CHUNK_MS;
      console.log(`step=${String(step+1).padStart(2)}/${maxSteps} t=${(tF/1000).toFixed(2)}s | alive=${alive.length}/${cands.length} beam=${beam.length} fins=${stepFins} | topS=${top ? top.r.s.toFixed(0)+'m@'+top.r.spd.toFixed(0)+'km/h(y='+top.r.y.toFixed(1)+')' : 'none'} | best=${(bestFin/1000).toFixed(3)}s (${((Date.now()-t0)/1000).toFixed(1)}s)`);
    }
  }
  for (const w of workers) w.send({ type: "exit" });
  console.log(`DONE | best=${(bestFin/1000).toFixed(3)}s (${((Date.now()-t0)/1000).toFixed(1)}s)`);
}

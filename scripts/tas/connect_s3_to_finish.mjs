import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const S3_REPLAY = process.argv[2] || path.join(REPO, "runs/s3_climb/best_s3_launch.replay");
const OUT_REPLAY = process.argv[3] || path.join(REPO, "runs/s3_climb/connected_finish.replay");
const MAX_FRAME = 22300;

function aimCtrl(s, tx, tz, db = 0.012, brake = false) {
  const px = s.position.x, pz = s.position.z, q = s.quaternion;
  const fx = 2 * (q.x * q.z + q.w * q.y), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const dx = tx - px, dz = tz - pz;
  const err = Math.atan2(fz * dx - fx * dz, fx * dx + fz * dz);
  return { up: true, right: err < -db, left: err > db, down: brake, reset: false };
}

const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(TRACK_PATH);
const carId = sim.createCar(track);
const toggles = ReplayRecorder.deserialize(fs.readFileSync(S3_REPLAY, "utf8").trim());

// Find CP2 frame and Jump-2 ramp frame (z = -50)
let cp2F = -1, rampF = -1;
for (let f = 0; f < 16500; f++) {
  const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  if (cp2F === -1 && s.nextCheckpointIndex >= 3) cp2F = f + 1;
  if (cp2F > 0 && rampF === -1 && s.position.z >= -52) { rampF = f + 1; break; }
}
if (rampF === -1) {
  console.error("S3 replay never reached Jump-2 ramp (z = -52) after CP2!");
  process.exit(1);
}

// Snapshot at rampF
sim.resetCar(carId);
let baseState = null;
for (let f = 0; f < rampF; f++) {
  baseState = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
}
const baseSnap = sim.snapshot();
console.log(`Loaded ${S3_REPLAY} | CP2=${(cp2F / 1000).toFixed(3)}s | snap at rampF=${rampF}`);

function evalS4ClosedLoop(p, recordRec = null) {
  sim.restore(baseSnap);
  let lastS = baseState;
  let minY = 999, launchF = -1, launchV = 0, finishF = -1, finV = 0, maxZ = -999;

  for (let f = rampF; f < MAX_FRAME; f++) {
    const px = lastS.position.x, py = lastS.position.y, pz = lastS.position.z;
    let c;
    if (pz < p.cutZ) {
      c = aimCtrl(lastS, p.rampX, -20, 0.010, false);
    } else if (pz < -6) {
      c = aimCtrl(lastS, p.jumpAimX, 35, 0.008, false);
    } else if (py > 21.5 && pz < 155) {
      // Mid-air attitude control
      const pitchBrake = f >= launchF + p.airBrakeStart && f < launchF + p.airBrakeEnd;
      c = { up: !pitchBrake, down: pitchBrake, left: p.airSteer < 0, right: p.airSteer > 0, reset: false };
    } else if (pz < 192) {
      c = aimCtrl(lastS, p.apex1X, 198, 0.012, false);
    } else if (pz < 238) {
      c = aimCtrl(lastS, p.apex2X, 246, 0.012, false);
    } else {
      c = aimCtrl(lastS, -308, 276, 0.012, false);
    }
    const s = sim.step(carId, c, 1, MAX_FRAME);
    if (recordRec) recordRec.recordFrame(c);
    lastS = s;

    if (s.position.y < minY) minY = s.position.y;
    if (s.position.y < 0.22) break;
    if (s.position.z > maxZ) maxZ = s.position.z;
    if (launchF === -1 && s.position.z >= -25) { launchF = f + 1; launchV = s.speedKmh; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; break; }
  }
  return { finishF, finV, launchF, launchV, minY, maxZ };
}

let best = { finishF: 99999, maxZ: -999, p: null, res: null };
const rampXs = [-96, -94, -92, -98];
const cutZs = [-38, -32, -26];
const jumpAimXs = [-122, -118, -114, -110, -106, -102, -98];
const apex1Xs = [-146, -152, -158];
const apex2Xs = [-224, -230, -236];

let evals = 0;
for (const rampX of rampXs) {
  for (const cutZ of cutZs) {
    for (const jumpAimX of jumpAimXs) {
      for (const apex1X of apex1Xs) {
        for (const apex2X of apex2Xs) {
          const p = { rampX, cutZ, jumpAimX, apex1X, apex2X, airBrakeStart: 9999, airBrakeEnd: 9999, airSteer: 0 };
          const res = evalS4ClosedLoop(p);
          evals++;
          if (res.finishF > 0 && res.finishF < best.finishF) {
            best = { finishF: res.finishF, maxZ: res.maxZ, p, res };
            console.log(
              `  ★ Finish ${(res.finishF / 1000).toFixed(3)}s @ ${res.finV.toFixed(1)} km/h | launch=${(res.launchF / 1000).toFixed(3)}s@${res.launchV.toFixed(1)} | minY=${res.minY.toFixed(3)} | p=${JSON.stringify({ rampX, cutZ, jumpAimX, apex1X, apex2X })}`
            );
          } else if (best.finishF === 99999 && res.maxZ > best.maxZ) {
            best.maxZ = res.maxZ; best.p = p; best.res = res;
          }
        }
      }
    }
  }
}

if (best.finishF < 99999) {
  const rec = new ReplayRecorder();
  sim.resetCar(carId);
  for (let f = 0; f < rampF; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    sim.step(carId, c, 1);
    rec.recordFrame(c);
  }
  const v = evalS4ClosedLoop(best.p, rec);
  fs.mkdirSync(path.dirname(OUT_REPLAY), { recursive: true });
  fs.writeFileSync(OUT_REPLAY, rec.serialize());
  console.log(`\n✅ Saved verified finish (${(v.finishF / 1000).toFixed(3)}s @ ${v.finV.toFixed(1)} km/h, minY=${v.minY.toFixed(3)}) to ${OUT_REPLAY} (${evals} evals)`);
} else {
  console.log(`\nNo clean finish in grid (${evals} evals, maxZ=${best.maxZ.toFixed(1)}).`);
  process.exit(2);
}

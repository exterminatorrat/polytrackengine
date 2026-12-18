import path from "node:path";
import { PolyTrackSim } from "./engine.mjs";
import { ReplayRecorder } from "./replay.mjs";
import {
  TrackCenterline,
  TrackRaycaster,
  applyInvQuat,
  forwardVectorFromQuat,
} from "./geometry.mjs";

const ASSET_DIR = process.env.POLYTRACK_ASSET_DIR || path.resolve("vendor/polytrack/0.6.3");
const TRACK_PATH =
  process.argv[2] || path.join(ASSET_DIR, "tracks/official/summer1.track");
const MAX_FRAMES = Number(process.argv[3] || 60000);
const WALL_IMPULSE_THRESHOLD =
  process.argv[4] !== undefined && process.argv[4] !== "none"
    ? Number(process.argv[4])
    : null;
const TIME_PENALTY = Number(process.argv[5] ?? process.env.POLYTRACK_TIME_PENALTY ?? 1.0);
const FINISH_TIME_BONUS = Number(
  process.argv[6] ?? process.env.POLYTRACK_FINISH_TIME_BONUS ?? 10.0
);
const SPEED_BONUS = Number(process.argv[7] ?? process.env.POLYTRACK_SPEED_BONUS ?? 0.0);
const FULL_THROTTLE_GROUND = process.env.POLYTRACK_FULL_THROTTLE_GROUND === "1";

// 12 discrete actions covering full PolyTrack driving + brake-tap drifting
const ACTIONS = [
  { up: false, right: false, down: false, left: false, reset: false }, // 0: coast
  { up: true, right: false, down: false, left: false, reset: false }, // 1: gas
  { up: true, right: false, down: false, left: true, reset: false }, // 2: gas + left
  { up: true, right: true, down: false, left: false, reset: false }, // 3: gas + right
  { up: false, right: false, down: false, left: true, reset: false }, // 4: left
  { up: false, right: true, down: false, left: false, reset: false }, // 5: right
  { up: false, right: false, down: true, left: false, reset: false }, // 6: brake
  { up: false, right: false, down: true, left: true, reset: false }, // 7: brake + left
  { up: false, right: true, down: true, left: false, reset: false }, // 8: brake + right
  { up: true, right: false, down: true, left: true, reset: false }, // 9: drift left (gas+brake+left)
  { up: true, right: true, down: true, left: false, reset: false }, // 10: drift right (gas+brake+right)
  { up: true, right: false, down: true, left: false, reset: false }, // 11: gas + brake
];

const LOOKAHEAD_DISTANCES = [5, 10, 18, 28, 40, 55, 75, 100, 130, 165];

// Local-frame ray directions: 9 horizontal + 2 pitch (down/up)
// Car forward is +Z, left is +X, up is +Y
const RAY_DIRS_LOCAL = [];
for (const deg of [-90, -60, -35, -18, 0, 18, 35, 60, 90]) {
  const rad = (deg * Math.PI) / 180;
  RAY_DIRS_LOCAL.push([Math.sin(rad), 0, Math.cos(rad)]);
}
for (const pitchDeg of [-15, 15]) {
  const rad = (pitchDeg * Math.PI) / 180;
  RAY_DIRS_LOCAL.push([0, Math.sin(rad), Math.cos(rad)]);
}

const OBS_DIM = 91; // 68 base + 3 local angular velocity + 20 lookahead road widths
const STEP_RESPONSE_BYTES = OBS_DIM * 4 + 32; // 364 + 32 = 396 bytes
const RESET_RESPONSE_BYTES = OBS_DIM * 4; // 364 bytes

function localAngularVelocity(prevQ, curQ, dtSec) {
  if (dtSec <= 0) return [0, 0, 0];
  // q_delta = inv(prevQ) * curQ in local frame
  const ax = -prevQ.x,
    ay = -prevQ.y,
    az = -prevQ.z,
    aw = prevQ.w;
  const bx = curQ.x,
    by = curQ.y,
    bz = curQ.z,
    bw = curQ.w;
  let dx = aw * bx + ax * bw + ay * bz - az * by;
  let dy = aw * by - ax * bz + ay * bw + az * bx;
  let dz = aw * bz + ax * by - ay * bx + az * bw;
  const dw = aw * bw - ax * bx - ay * by - az * bz;
  if (dw < 0) {
    dx = -dx;
    dy = -dy;
    dz = -dz;
  }
  const scale = 2.0 / dtSec;
  return [dx * scale, dy * scale, dz * scale];
}

function rotateVecByQuat(vx, vy, vz, q) {
  const { x: qx, y: qy, z: qz, w: qw } = q;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(TRACK_PATH);
const raycaster = new TrackRaycaster(track, sim.partMetaById);
const centerline = new TrackCenterline(track, sim.partMetaById);
centerline.precomputeRoadWidths(raycaster);
const minWorldY = track.bounds.min.y * 5 - 30;
const offTrackFloorY = track.bounds.min.y * 5 + 0.22;
const checkpointProgressMeters = [];
{
  let cpStartIdx = 0;
  for (let i = 0; i < track.checkpoints.length; i++) {
    const cp = track.checkpoints[i];
    let bestIdx = cpStartIdx;
    let bestD2 = Infinity;
    for (let j = cpStartIdx; j < centerline.points.length; j++) {
      const pt = centerline.points[j];
      const dx = pt[0] - cp.x;
      const dy = pt[1] - cp.y;
      const dz = pt[2] - cp.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = j;
      }
    }
    checkpointProgressMeters.push(bestIdx * centerline.spacing);
    cpStartIdx = bestIdx;
  }
}

let carId = sim.createCar(track);
let recorder = new ReplayRecorder();
let prevPos = { ...track.startTransform.position };
let prevQuat = { ...track.startTransform.quaternion };
let prevAction = ACTIONS[0];
let centerlineIdx = 0;
let prevProgress = 0;
let maxProgress = 0;
let prevCheckpoint = 0;
let noProgressFrames = 0;
let totalOffTrackFloorFrames = 0;
let lastNonZeroSteer = 0;
let lastNonZeroSteerFrame = -1000;
let isPrefixEpisode = false;
let prevGroundedWheels = 4;

const obsBuf = new Float32Array(OBS_DIM);
const stepRespBuf = Buffer.allocUnsafe(STEP_RESPONSE_BYTES);
const stepRespF32 = new Float32Array(stepRespBuf.buffer, stepRespBuf.byteOffset, OBS_DIM);
const stepRespDV = new DataView(stepRespBuf.buffer, stepRespBuf.byteOffset);
const resetRespBuf = Buffer.allocUnsafe(RESET_RESPONSE_BYTES);
const resetRespF32 = new Float32Array(resetRespBuf.buffer, resetRespBuf.byteOffset, OBS_DIM);

function fillObs(state, proj, dtSec, maxImpulse, out) {
  const pos = state.position;
  const quat = state.quaternion;

  // World-space velocity -> car local frame
  const vx = dtSec > 0 ? (pos.x - prevPos.x) / dtSec : 0;
  const vy = dtSec > 0 ? (pos.y - prevPos.y) / dtSec : 0;
  const vz = dtSec > 0 ? (pos.z - prevPos.z) / dtSec : 0;
  const localVel = applyInvQuat(vx, vy, vz, quat);

  const upVec = rotateVecByQuat(0, 1, 0, quat);
  const fwdVec = forwardVectorFromQuat(quat);
  const headingAlign =
    fwdVec[0] * proj.tangent[0] +
    fwdVec[1] * proj.tangent[1] +
    fwdVec[2] * proj.tangent[2];

  let o = 0;
  // Kinematics (12)
  out[o++] = localVel[0] / 80.0;
  out[o++] = localVel[1] / 80.0;
  out[o++] = localVel[2] / 80.0;
  out[o++] = state.speedKmh / 250.0;
  out[o++] = upVec[0];
  out[o++] = upVec[1];
  out[o++] = upVec[2];
  out[o++] = state.steering;
  out[o++] = headingAlign;
  out[o++] = Math.min(proj.distToCenter / 20.0, 5.0);
  out[o++] = Math.min(maxImpulse / 50.0, 2.0);
  out[o++] = centerline.totalLength > 0 ? proj.progressMeters / centerline.totalLength : 0;

  // Wheel telemetry (12)
  for (let w = 0; w < 4; w++) out[o++] = state.wheelContact[w] ? 1.0 : 0.0;
  for (let w = 0; w < 4; w++) out[o++] = state.wheelSkidInfo[w];
  for (let w = 0; w < 4; w++) out[o++] = state.wheelSuspensionLength[w] * 5.0;

  // Raycasts (11) from roof/hood origin
  const rayOrig = rotateVecByQuat(0, 0.6, 0, quat);
  const rox = pos.x + rayOrig[0];
  const roy = pos.y + rayOrig[1];
  const roz = pos.z + rayOrig[2];
  let minHorizRay = 100.0;
  for (let r = 0; r < RAY_DIRS_LOCAL.length; r++) {
    const ld = RAY_DIRS_LOCAL[r];
    const wd = rotateVecByQuat(ld[0], ld[1], ld[2], quat);
    const dist = raycaster.raycast(rox, roy, roz, wd[0], wd[1], wd[2], 100.0);
    if (r < 9 && dist < minHorizRay) minHorizRay = dist;
    out[o++] = dist / 100.0;
  }

  // Lookahead centerline waypoints in local frame (10 * 3 = 30)
  const look = centerline.getLocalLookahead(pos, quat, proj.index, LOOKAHEAD_DISTANCES);
  for (let k = 0; k < look.length; k++) {
    out[o++] = look[k] / 100.0;
  }

  // Previous action (3)
  out[o++] = (prevAction.up ? 1 : 0) - (prevAction.down ? 1 : 0);
  out[o++] = (prevAction.right ? 1 : 0) - (prevAction.left ? 1 : 0);
  out[o++] = prevAction.up && prevAction.down ? 1 : 0;

  // Local angular velocity (3): pitch, yaw (drift rate), roll
  const angVel = localAngularVelocity(prevQuat, quat, dtSec);
  out[o++] = Math.max(-5.0, Math.min(5.0, angVel[0] / 5.0));
  out[o++] = Math.max(-5.0, Math.min(5.0, angVel[1] / 5.0));
  out[o++] = Math.max(-5.0, Math.min(5.0, angVel[2] / 5.0));

  // Upcoming left/right road widths at lookahead waypoints (10 * 2 = 20)
  const widths = centerline.getLookaheadRoadWidths(proj.index, LOOKAHEAD_DISTANCES);
  for (let k = 0; k < widths.length; k++) {
    out[o++] = widths[k] / 30.0;
  }

  return { minHorizRay, upY: upVec[1], headingAlign, pos, quat, upVec };
}

function hasLowWallNear(pos, quat, upVec, maxDist) {
  const ox = pos.x + upVec[0] * 0.35;
  const oy = pos.y + upVec[1] * 0.35;
  const oz = pos.z + upVec[2] * 0.35;
  for (let r = 0; r < 9; r++) {
    const ld = RAY_DIRS_LOCAL[r];
    const wd = rotateVecByQuat(ld[0], ld[1], ld[2], quat);
    if (raycaster.raycast(ox, oy, oz, wd[0], wd[1], wd[2], maxDist) < maxDist) {
      return true;
    }
  }
  return false;
}

function doReset() {
  sim.resetCar(carId);
  recorder = new ReplayRecorder();
  prevAction = ACTIONS[0];
  prevPos = { ...track.startTransform.position };
  prevQuat = { ...track.startTransform.quaternion };
  centerlineIdx = 0;
  prevProgress = 0;
  maxProgress = 0;
  prevCheckpoint = 0;
  noProgressFrames = 0;
  totalOffTrackFloorFrames = 0;
  lastNonZeroSteer = 0;
  lastNonZeroSteerFrame = -1000;
  isPrefixEpisode = false;
  prevGroundedWheels = 4;

  // Step 1 idle frame so we get valid initial physics state (wheel contacts, etc.)
  const state = sim.step(carId, ACTIONS[0], 1);
  recorder.recordFrame(ACTIONS[0]);
  const proj = centerline.project(state.position.x, state.position.y, state.position.z, 0);
  centerlineIdx = proj.index;
  prevProgress = proj.progressMeters;
  maxProgress = proj.progressMeters;
  prevPos = { ...state.position };
  prevQuat = { ...state.quaternion };

  fillObs(state, proj, 0, 0, resetRespF32);
  process.stdout.write(resetRespBuf);
}

function doResetPrefix(substeps, actionIds) {
  sim.resetCar(carId);
  recorder = new ReplayRecorder();
  prevAction = ACTIONS[0];
  prevPos = { ...track.startTransform.position };
  prevQuat = { ...track.startTransform.quaternion };
  centerlineIdx = 0;
  prevProgress = 0;
  maxProgress = 0;
  prevCheckpoint = 0;
  noProgressFrames = 0;
  totalOffTrackFloorFrames = 0;
  lastNonZeroSteer = 0;
  lastNonZeroSteerFrame = -1000;
  isPrefixEpisode = true;
  prevGroundedWheels = 4;

  let state = sim.step(carId, ACTIONS[0], 1);
  recorder.recordFrame(ACTIONS[0]);
  let proj = centerline.project(state.position.x, state.position.y, state.position.z, 0);
  centerlineIdx = proj.index;
  prevProgress = proj.progressMeters;
  maxProgress = proj.progressMeters;
  prevPos = { ...state.position };
  prevQuat = { ...state.quaternion };

  let dtSec = 0;
  let lastMaxImpulse = 0;
  for (let i = 0; i < actionIds.length; i++) {
    const ctrl = ACTIONS[actionIds[i]] || ACTIONS[0];
    prevPos = { ...state.position };
    prevQuat = { ...state.quaternion };
    state = sim.step(carId, ctrl, substeps, MAX_FRAMES);
    const actualTicks = state.actualTicks;
    lastMaxImpulse = state.maxImpulse;
    dtSec = actualTicks / 1000.0;
    for (let s = 0; s < actualTicks; s++) {
      recorder.recordFrame(ctrl);
    }

    proj = centerline.project(
      state.position.x,
      state.position.y,
      state.position.z,
      centerlineIdx
    );
    centerlineIdx = proj.index;
    if (proj.progressMeters > maxProgress + 0.5) {
      maxProgress = proj.progressMeters;
      noProgressFrames = 0;
    } else {
      noProgressFrames += actualTicks;
    }
    prevCheckpoint = state.nextCheckpointIndex;
    prevAction = ctrl;
    prevProgress = proj.progressMeters;

    if (state.hasFinished || state.frames >= MAX_FRAMES) {
      break;
    }
  }

  fillObs(state, proj, dtSec, lastMaxImpulse, resetRespF32);
  prevGroundedWheels = state.wheelContact.filter((w) => w != null).length;
  prevPos = { ...state.position };
  prevQuat = { ...state.quaternion };
  process.stdout.write(resetRespBuf);
}

function doStep(actionId, substeps) {
  let ctrl = ACTIONS[actionId] || ACTIONS[0];
  if (FULL_THROTTLE_GROUND && prevGroundedWheels > 0 && !ctrl.up) {
    ctrl = { ...ctrl, up: true };
  }
  const state = sim.step(carId, ctrl, substeps, MAX_FRAMES);
  const actualTicks = state.actualTicks;
  const maxImpulse = state.maxImpulse;
  for (let s = 0; s < actualTicks; s++) {
    recorder.recordFrame(ctrl);
  }

  const dtSec = actualTicks / 1000.0;
  const proj = centerline.project(
    state.position.x,
    state.position.y,
    state.position.z,
    centerlineIdx
  );
  centerlineIdx = proj.index;

  const deltaProgress = proj.progressMeters - prevProgress;
  let deltaMaxProgress = 0;
  if (proj.progressMeters > maxProgress + 0.5) {
    deltaMaxProgress = proj.progressMeters - maxProgress;
    maxProgress = proj.progressMeters;
    noProgressFrames = 0;
  } else {
    noProgressFrames += actualTicks;
  }

  const cpDelta = Math.max(0, state.nextCheckpointIndex - prevCheckpoint);
  prevCheckpoint = state.nextCheckpointIndex;

  // Dense racing reward
  let reward = 0.0;
  reward += 1.0 * deltaProgress;
  reward += 0.5 * deltaMaxProgress;
  reward += 25.0 * cpDelta;
  reward -= TIME_PENALTY * dtSec; // time penalty incentivizes faster lines
  let groundedWheels = 0;
  for (let w = 0; w < 4; w++) {
    if (state.wheelContact[w] != null) groundedWheels++;
  }
  prevGroundedWheels = groundedWheels;
  if (SPEED_BONUS > 0.0 && deltaProgress > 0.0) {
    reward += SPEED_BONUS * (state.speedKmh / 100.0) * dtSec;
    reward += 0.4 * (groundedWheels / 4.0) * (state.speedKmh / 100.0) * dtSec;
  }
  const wallKillEnabled =
    WALL_IMPULSE_THRESHOLD !== null &&
    Number.isFinite(WALL_IMPULSE_THRESHOLD) &&
    WALL_IMPULSE_THRESHOLD > 0;
  if (maxImpulse > 2.0) {
    const impulseWeight = wallKillEnabled ? 0.05 : 0.005;
    reward -= impulseWeight * Math.min(maxImpulse, 20.0);
  }

  const prevSteer = (prevAction.right ? 1 : 0) - (prevAction.left ? 1 : 0);
  const curSteer = (ctrl.right ? 1 : 0) - (ctrl.left ? 1 : 0);
  const prevDown = !!prevAction.down;
  const curDown = !!ctrl.down;
  prevAction = ctrl;
  const { minHorizRay, upY, headingAlign, pos, quat, upVec } = fillObs(
    state,
    proj,
    dtSec,
    maxImpulse,
    stepRespF32
  );
  const rapidSteerReversal =
    curSteer !== 0 &&
    lastNonZeroSteer !== 0 &&
    curSteer !== lastNonZeroSteer &&
    state.frames - lastNonZeroSteerFrame <= 200;
  if (curSteer !== 0) {
    lastNonZeroSteer = curSteer;
    lastNonZeroSteerFrame = state.frames;
  }
  if (SPEED_BONUS > 0.0 && groundedWheels > 0 && state.speedKmh > 40.0) {
    // Grounded-only WR full-throttle & smoothness (never penalize mid-air S / air-brake!)
    if (!ctrl.up && state.speedKmh > 60.0) {
      reward -= 12.0 * dtSec; // force true full-throttle W+D+S drifting instead of W-off coasting!
    } else if (!ctrl.up && !ctrl.down && headingAlign > 0.90 && minHorizRay > 2.5) {
      reward -= 4.0 * dtSec;
    }
    if (rapidSteerReversal) {
      reward -= 0.15; // gentle grounded anti-snaking without restricting exploration
    } else if (headingAlign > 0.96 && curSteer !== prevSteer) {
      reward -= 0.02;
    }
  } else if (groundedWheels > 0 && ((prevSteer * curSteer < 0) || (headingAlign > 0.96 && curSteer !== prevSteer))) {
    reward -= 0.015;
  }
  prevPos = { ...state.position };
  prevQuat = { ...state.quaternion };
  prevProgress = proj.progressMeters;

  let terminated = false;
  let truncated = false;
  const impulseExceeded =
    WALL_IMPULSE_THRESHOLD !== null &&
    Number.isFinite(WALL_IMPULSE_THRESHOLD) &&
    WALL_IMPULSE_THRESHOLD > 0 &&
    state.frames > 200 &&
    maxImpulse >= WALL_IMPULSE_THRESHOLD;
  const nearWallOrFlipped =
    minHorizRay < 1.6 ||
    upY < 0.5 ||
    (impulseExceeded && hasLowWallNear(pos, quat, upVec, 2.2));
  const wallHit = impulseExceeded && nearWallOrFlipped;

  if (state.position.y < offTrackFloorY) {
    totalOffTrackFloorFrames += actualTicks;
    reward -= 15.0 * dtSec;
  }

  const missedCheckpoint =
    state.nextCheckpointIndex < checkpointProgressMeters.length &&
    proj.progressMeters > checkpointProgressMeters[state.nextCheckpointIndex] + 45.0;

  if (state.hasFinished) {
    terminated = true;
    const finishSec = (state.finishFrames ?? state.frames) / 1000.0;
    const maxSec = MAX_FRAMES / 1000.0;
    reward += 200.0 + Math.max(0.0, (maxSec - finishSec) * FINISH_TIME_BONUS);
    if (totalOffTrackFloorFrames < 100) {
      reward += 1500.0; // clean on-track finish bonus (never landed on green ground plane)
    }
  } else if (
    missedCheckpoint ||
    wallHit ||
    state.frames >= MAX_FRAMES ||
    noProgressFrames >= 4000 ||
    proj.distToCenter > 85.0 ||
    state.position.y < minWorldY
  ) {
    truncated = true;
    if (missedCheckpoint) {
      reward -= 20.0; // skipped mandatory checkpoint
    } else if (wallHit) {
      reward -= 15.0; // border/wall crash
    } else if (state.frames < MAX_FRAMES) {
      reward -= 10.0; // stuck or flew off track
    }
  }

  const metaOff = OBS_DIM * 4;
  stepRespDV.setFloat32(metaOff + 0, reward, true);
  stepRespDV.setInt32(metaOff + 4, state.frames, true);
  stepRespDV.setInt32(metaOff + 8, state.finishFrames ?? -1, true);
  stepRespDV.setFloat32(metaOff + 12, state.speedKmh, true);
  stepRespDV.setFloat32(metaOff + 16, proj.progressMeters, true);
  stepRespDV.setFloat32(metaOff + 20, maxProgress, true);
  stepRespDV.setInt32(metaOff + 24, state.nextCheckpointIndex, true);
  const flags =
    (terminated ? 1 : 0) |
    (truncated ? 2 : 0) |
    (state.hasFinished ? 4 : 0) |
    (isPrefixEpisode ? 8 : 0);
  stepRespDV.setUint32(metaOff + 28, flags, true);

  process.stdout.write(stepRespBuf);
}

let cachedTogglePrefix = null;

function doResetToggles(toggles, untilFrame) {
  const target = Math.max(1, Math.min(untilFrame, MAX_FRAMES));
  const cacheKey = `${target}:${JSON.stringify(toggles)}`;
  if (cachedTogglePrefix && cachedTogglePrefix.key === cacheKey) {
    sim.restore(cachedTogglePrefix.snap);
    recorder = cachedTogglePrefix.recorder.clone();
    prevAction = { ...cachedTogglePrefix.prevAction };
    prevPos = { ...cachedTogglePrefix.prevPos };
    prevQuat = { ...cachedTogglePrefix.prevQuat };
    centerlineIdx = cachedTogglePrefix.centerlineIdx;
    prevProgress = cachedTogglePrefix.prevProgress;
    maxProgress = cachedTogglePrefix.maxProgress;
    prevCheckpoint = cachedTogglePrefix.prevCheckpoint;
    noProgressFrames = cachedTogglePrefix.noProgressFrames;
    totalOffTrackFloorFrames = cachedTogglePrefix.totalOffTrackFloorFrames;
    lastNonZeroSteer = cachedTogglePrefix.lastNonZeroSteer;
    lastNonZeroSteerFrame = cachedTogglePrefix.lastNonZeroSteerFrame;
    isPrefixEpisode = cachedTogglePrefix.isPrefixEpisode;
    prevGroundedWheels = cachedTogglePrefix.prevGroundedWheels;
    process.stdout.write(cachedTogglePrefix.obsBuf);
    return;
  }

  sim.resetCar(carId);
  recorder = new ReplayRecorder();
  prevAction = ACTIONS[0];
  prevPos = { ...track.startTransform.position };
  prevQuat = { ...track.startTransform.quaternion };
  centerlineIdx = 0;
  prevProgress = 0;
  maxProgress = 0;
  prevCheckpoint = 0;
  noProgressFrames = 0;
  totalOffTrackFloorFrames = 0;
  lastNonZeroSteer = 0;
  lastNonZeroSteerFrame = -1000;
  isPrefixEpisode = false;
  prevGroundedWheels = 4;

  let state = null;
  let proj = null;
  let lastMaxImpulse = 0;
  let lastDtSec = 0.001;
  let f = 0;

  while (f < target) {
    const ctrl = ReplayRecorder.getControlsAtFrame(toggles, f);
    let run = 1;
    while (f + run < target && run < 200) {
      const next = ReplayRecorder.getControlsAtFrame(toggles, f + run);
      if (
        next.up !== ctrl.up ||
        next.right !== ctrl.right ||
        next.down !== ctrl.down ||
        next.left !== ctrl.left ||
        next.reset !== ctrl.reset
      ) {
        break;
      }
      run++;
    }
    prevPos = state ? { ...state.position } : { ...track.startTransform.position };
    prevQuat = state ? { ...state.quaternion } : { ...track.startTransform.quaternion };
    state = sim.step(carId, ctrl, run, MAX_FRAMES);
    const actualTicks = state.actualTicks;
    lastMaxImpulse = state.maxImpulse;
    lastDtSec = actualTicks / 1000.0;
    for (let s = 0; s < actualTicks; s++) {
      recorder.recordFrame(ctrl);
    }
    f += actualTicks;

    proj = centerline.project(
      state.position.x,
      state.position.y,
      state.position.z,
      centerlineIdx
    );
    centerlineIdx = proj.index;
    if (proj.progressMeters > maxProgress + 0.5) {
      maxProgress = proj.progressMeters;
      noProgressFrames = 0;
    } else {
      noProgressFrames += actualTicks;
    }
    if (state.position.y < offTrackFloorY) {
      totalOffTrackFloorFrames += actualTicks;
    }
    prevCheckpoint = state.nextCheckpointIndex;
    prevAction = ctrl;
    prevProgress = proj.progressMeters;
    prevGroundedWheels = state.wheelContact.filter(Boolean).length;
    if (state.hasFinished || state.frames >= MAX_FRAMES) break;
  }

  fillObs(state, proj, lastDtSec, lastMaxImpulse, resetRespF32);
  prevPos = { ...state.position };
  prevQuat = { ...state.quaternion };

  cachedTogglePrefix = {
    key: cacheKey,
    snap: sim.snapshot(),
    obsBuf: Buffer.from(resetRespBuf),
    recorder: recorder.clone(),
    prevAction: { ...prevAction },
    prevPos: { ...prevPos },
    prevQuat: { ...prevQuat },
    centerlineIdx,
    prevProgress,
    maxProgress,
    prevCheckpoint,
    noProgressFrames,
    totalOffTrackFloorFrames,
    lastNonZeroSteer,
    lastNonZeroSteerFrame,
    isPrefixEpisode,
    prevGroundedWheels,
  };

  process.stdout.write(resetRespBuf);
}

function doExportReplay() {
  const str = recorder.serialize();
  const payload = Buffer.from(str, "utf8");
  const header = Buffer.allocUnsafe(4);
  header.writeUInt32LE(payload.length, 0);
  process.stdout.write(Buffer.concat([header, payload]));
}

// Binary command loop: 4-byte fixed requests on stdin (CMD_RESET_PREFIX has variable payload)
let pending = Buffer.alloc(0);
process.stdin.on("data", (chunk) => {
  pending = pending.length === 0 ? chunk : Buffer.concat([pending, chunk]);
  while (pending.length >= 4) {
    const cmd = pending[0];
    const arg = pending[1];
    const val16 = pending.readUInt16LE(2);

    if (cmd === 5) {
      const needed = 4 + 2 + val16;
      if (pending.length < needed) break;
      const substeps = pending.readUInt16LE(4);
      const actions = pending.subarray(6, needed);
      pending = pending.subarray(needed);
      doResetPrefix(substeps || 50, actions);
      continue;
    }

    if (cmd === 6) {
      if (pending.length < 8) break;
      const jsonLen = pending.readUInt32LE(4);
      const needed = 8 + jsonLen;
      if (pending.length < needed) break;
      const payloadStr = pending.subarray(8, needed).toString("utf8");
      pending = pending.subarray(needed);
      const parsed = JSON.parse(payloadStr);
      doResetToggles(parsed.toggles, Number(parsed.untilFrame || 1));
      continue;
    }

    pending = pending.subarray(4);
    if (cmd === 1) {
      doReset();
    } else if (cmd === 2) {
      doStep(arg, val16 || 50);
    } else if (cmd === 3) {
      doExportReplay();
    } else if (cmd === 4) {
      sim.dispose();
      process.exit(0);
    }
  }
});

process.stdin.on("end", () => {
  sim.dispose();
  process.exit(0);
});

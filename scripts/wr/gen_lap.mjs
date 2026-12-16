// Bootstrap a finishing lap on any track from its route plan, using a closed-loop
// pure-pursuit driver at PolyTrack's native 1000 Hz with sigma-delta PWM steering.
//
//   node scripts/wr/gen_lap.mjs <track> [--params '{"latAccel":22}'] [--plan plan.json]
//                                  [--out runs/<track>/bootstrap.replay] [--max-sec 60]
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { applyInvQuat } from "../../sim/geometry.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

export const DEFAULT_PARAMS = {
  latAccel: 24,      // m/s^2 cornering limit used by the speed profile
  accel: 14,         // m/s^2 forward pass limit
  decel: 32,         // m/s^2 braking pass limit
  vTop: 92,          // m/s hard cap (~331 km/h)
  lookBase: 10,      // m pure-pursuit lookahead at rest
  lookGain: 0.30,    // s of lookahead per m/s
  steerGain: 2.0,
  pwmQ: 4,           // sigma-delta quantum in ms
  brakeMargin: 1.06, // brake above this fraction of the profile
  stick: 0,          // constant lateral offset in m (+ = left)
};

export function buildSpeedProfile(plan, p) {
  const pts = plan.points;
  const n = pts.length;
  const kappa = plan.curvature;
  const vmax = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const k = Math.max(kappa[i], 1e-4);
    vmax[i] = Math.min(p.vTop, Math.sqrt(p.latAccel / k));
  }
  for (let i = n - 2; i >= 0; i--) {
    const v2 = Math.sqrt(vmax[i + 1] ** 2 + 2 * p.decel * plan.spacing);
    if (vmax[i] > v2) vmax[i] = v2;
  }
  for (let i = 1; i < n; i++) {
    const v2 = Math.sqrt(vmax[i - 1] ** 2 + 2 * p.accel * plan.spacing);
    if (vmax[i] > v2) vmax[i] = v2;
  }
  return vmax;
}

/** Nearest plan index in a local window; the car only ever moves forward along the plan. */
function projectIndex(plan, pos, hint, speedMs = 0) {
  const pts = plan.points;
  const n = pts.length;
  const lo = Math.max(0, hint - 4);
  const hi = Math.min(n - 1, hint + Math.max(2, Math.ceil((speedMs * 0.35) / plan.spacing) + 2));
  let best = hint, bd = Infinity;
  for (let i = lo; i <= hi; i++) {
    const dx = pts[i][0] - pos.x, dz = pts[i][2] - pos.z, dy = pts[i][1] - pos.y;
    const d = dx * dx + dz * dz + 0.25 * dy * dy;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

const hasFinished = (s) => !!(s && s.hasFinished);

export async function driveLap(sim, track, plan, params = {}, opts = {}) {
  const p = { ...DEFAULT_PARAMS, ...params };
  const pts = plan.points;
  const n = pts.length;
  const vmax = opts.profile || buildSpeedProfile(plan, p);
  const rec = new ReplayRecorder();
  const maxFrames = Math.round((opts.maxSec ?? 60) * 1000);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const carId = opts.carId ?? sim.createCar(track);
  sim.resetCar(carId);

  let hint = 0, s = null, err = 0, dir = 0;
  let fin = -1, finV = 0, minY = Infinity, maxIdx = 0;
  const splits = {};
  const trace = [];
  let airborne = 0;
  let stuckFor = 0, recoverUntil = 0, recoverPhase = 0;

  for (let f = 0; f < maxFrames; f++) {
    const x = s ? s.position.x : track.startTransform.position.x;
    const y = s ? s.position.y : track.startTransform.position.y;
    const z = s ? s.position.z : track.startTransform.position.z;
    const quat = s ? s.quaternion : track.startTransform.quaternion;
    const v = s ? s.speedKmh / 3.6 : 0;

    hint = projectIndex(plan, { x, y, z }, hint, v);
    if (hint > maxIdx) maxIdx = hint;

    const look = p.lookBase + p.lookGain * v;
    const ti = Math.min(n - 1, hint + Math.max(1, Math.round(look / plan.spacing)));
    const tgt = pts[ti];
    // lateral stick: offset the aim point along the local left normal
    const i0 = Math.max(0, ti - 1), i1 = Math.min(n - 1, ti + 1);
    const tx = pts[i1][0] - pts[i0][0], tz = pts[i1][2] - pts[i0][2];
    const tm = Math.hypot(tx, tz) || 1;
    const ax = tgt[0] - (tz / tm) * p.stick;
    const az = tgt[2] + (tx / tm) * p.stick;

    const loc = applyInvQuat(ax - x, tgt[1] - y, az - z, quat);
    const headingErr = Math.atan2(loc[0], loc[2]);
    const u = Math.max(-1, Math.min(1, p.steerGain * headingErr));

    if (f % p.pwmQ === 0) {
      err += u;
      if (err >= 0.5) { dir = 1; err -= 1; } else if (err <= -0.5) { dir = -1; err += 1; } else dir = 0;
    }

    // Generic unstick: a step or a tight hairpin can pin the car, so reverse briefly and
    // re-approach with a wiggle instead of grinding into the obstacle forever.
    if (opts.recovery !== false) {
      if (v < 1.2 && f > 300) stuckFor++;
      else stuckFor = 0;
      if (stuckFor > 350 && recoverUntil <= f) {
        recoverPhase++;
        recoverUntil = f + (recoverPhase % 2 === 1 ? 450 : 700);
        stuckFor = 0;
      }
      if (recoverUntil > f) {
        const reversing = recoverPhase % 2 === 1;
        const wiggle = Math.floor((recoverUntil - f) / 120) % 2 === 0;
        const c = reversing
          ? { up: false, down: true, left: wiggle, right: !wiggle, reset: false }
          : { up: true, down: false, left: wiggle, right: !wiggle, reset: false };
        rec.recordFrame(c);
        s = sim.step(carId, c, 1);
        if (s.position.y < minY) minY = s.position.y;
        if (hasFinished(s)) { fin = f + 1; finV = s.speedKmh; break; }
        if (f % 200 === 0) trace.push([f, Math.round(hint * plan.spacing), Math.round(s.speedKmh), +s.position.x.toFixed(1), +s.position.y.toFixed(1), +s.position.z.toFixed(1)]);
        continue;
      }
    }
    const wheels = s ? s.wheelContact.filter(Boolean).length : 4;
    airborne = wheels === 0 ? airborne + 1 : 0;
    const vTarget = vmax[Math.min(n - 1, hint + Math.round(Math.max(0, v) * 0.25 / plan.spacing))] * (p.vTargetScale ?? 1);
    const brake = airborne === 0 && v > vTarget * p.brakeMargin;
    const c = { up: !brake, down: brake, left: dir > 0, right: dir < 0, reset: false };
    rec.recordFrame(c);
    s = sim.step(carId, c, 1);

    if (s.position.y < minY) minY = s.position.y;
    for (const g of plan.gateIndex) {
      const key = `g${g}`;
      if (splits[key] === undefined && hint >= g) splits[key] = f + 1;
    }
    if (f % 200 === 0) trace.push([f, Math.round(hint * plan.spacing), Math.round(s.speedKmh), +s.position.x.toFixed(1), +s.position.y.toFixed(1), +s.position.z.toFixed(1)]);
    if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
    if (f > 400 && s.position.y < floorY - 4) break;
  }

  return {
    fin, finV, minY, splits, frames: fin > 0 ? fin : maxFrames, trace,
    progress: { index: maxIdx, meters: Math.round(maxIdx * plan.spacing), of: Math.round(plan.totalLength) },
    recorder: rec, carId,
  };
}

/** Re-simulate a replay from frame 0 and report verified splits. */
export function verifyReplay(sim, track, toggles, { maxSec = 60, floorTolerance = 4 } = {}) {
  const carId = sim.createCar(track);
  sim.resetCar(carId);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const splits = {};
  let minY = Infinity, maxIdx = 0;
  const cpCount = track.checkpoints.length + (track.finishes.length ? 1 : 0);
  const gates = [];
  for (let f = 0; f < maxSec * 1000; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (s.position.y < minY) minY = s.position.y;
    if (gates.length < cpCount) {
      if (gates.length < track.checkpoints.length && s.nextCheckpointIndex >= gates.length + 1) gates.push(f + 1);
      else if (gates.length >= track.checkpoints.length && s.hasFinished) gates.push(f + 1);
    }
    if (s.hasFinished) {
      return { fin: f + 1, finV: s.speedKmh, gates, minY, onTrack: minY >= floorY - floorTolerance, finished: true };
    }
    if (f > 400 && s.position.y < floorY - floorTolerance) break;
  }
  return { fin: -1, gates, minY, onTrack: false, finished: false };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2];
  if (!trackName) {
    console.error("usage: node scripts/wr/gen_lap.mjs <track> [--params json] [--plan plan.json] [--out replay]");
    process.exit(1);
  }
  const params = JSON.parse(argOf("params", "{}"));
  const planPath = argOf("plan", path.join(REPO, `runs/${trackName}/plan.json`));
  const outPath = argOf("out", path.join(REPO, `runs/${trackName}/bootstrap.replay`));
  const maxSec = Number(argOf("max-sec", 60));
  const plan = JSON.parse(fs.readFileSync(planPath, "utf8"));

  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  const t0 = performance.now();
  const r = await driveLap(sim, track, plan, params, { maxSec });
  const ms = Math.round(performance.now() - t0);

  const summary = {
    track: trackName,
    finished: r.fin > 0,
    timeS: r.fin > 0 ? +(r.fin / 1000).toFixed(3) : null,
    finSpeedKmh: Math.round(r.finV),
    splits: r.splits,
    progress: r.progress,
    minY: +r.minY.toFixed(2),
    simMs: ms,
  };
  console.log(JSON.stringify(summary));
  if (r.fin > 0) {
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, r.recorder.serialize());
    const ver = verifyReplay(sim, track, ReplayRecorder.deserialize(fs.readFileSync(outPath, "utf8").trim()), { maxSec });
    console.log(JSON.stringify({ verified: ver }));
  } else {
    console.log(JSON.stringify({ trace: r.trace.slice(0, 60) }));
  }
}

// Route-free exploration driver: follows the widest free corridor using only the engine's
// raycasts, records the best run, and exports the first lap that reaches the finish.
// Useful on tracks where no reliable centreline exists yet - it produces the seed replay
// that the TAS optimisers then attack.
//
//   node scripts/wr/explore_drive.mjs <track> [--params json] [--out replay] [--max-sec 90]
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { TrackRaycaster } from "../../sim/geometry.mjs";
import { applyInvQuat } from "../../sim/geometry.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

export const DEFAULT_PARAMS = {
  rays: [0, 18, 35, 60, 90, -18, -35, -60, -90],
  maxRange: 45,
  steerGain: 0.055,   // radians of desired heading -> steering units
  lookAhead: 22,      // m of free space we try to keep beside the car
  brakeClear: 0.42,   // brake when forward clearance < brakeClear * speed (s)
  pwmQ: 4,
  biasStraight: 0.35, // pull back toward the current heading
  keepSpeed: 1.0,
};

const hasFinished = (s) => !!(s && s.hasFinished);

export async function exploreLap(sim, track, raycaster, params = {}, opts = {}) {
  const p = { ...DEFAULT_PARAMS, ...params };
  const carId = opts.carId ?? sim.createCar(track);
  sim.resetCar(carId);
  const rec = new ReplayRecorder();
  const maxFrames = Math.round((opts.maxSec ?? 90) * 1000);
  const floorY = track.bounds.min.y * 5 + 0.22;
  let s = null, err = 0, dir = 0, prevDir = 0;
  let fin = -1, finV = 0, minY = Infinity, travelled = 0, cp = 0;
  let px = track.startTransform.position.x, py = track.startTransform.position.y, pz = track.startTransform.position.z;
  const trace = [];

  for (let f = 0; f < maxFrames; f++) {
    const quat = s ? s.quaternion : track.startTransform.quaternion;
    const v = s ? s.speedKmh / 3.6 : 0;
    const x = s ? s.position.x : px, y = s ? s.position.y : py, z = s ? s.position.z : pz;

    // sample the corridor in the car's own frame
    let bestAngle = 0, bestScore = -Infinity, front = Infinity;
    for (const deg of p.rays) {
      const rad = (deg * Math.PI) / 180;
      // ray direction in world space from the car's local axes: forward is +Z local
      const fwd = [0, 0, 1];
      const left = [1, 0, 0];
      const c = Math.cos(rad), sn = Math.sin(rad);
      const local = [left[0] * sn + fwd[0] * c, 0, left[2] * sn + fwd[2] * c];
      const wl = applyInvQuat(local[0], 0, local[2], { x: -quat.x, y: -quat.y, z: -quat.z, w: quat.w });
      const len = Math.hypot(wl[0], wl[2]) || 1;
      const dx = wl[0] / len, dz = wl[2] / len;
      const d = raycaster.raycast(x, y + 0.7, z, dx, 0, dz, p.maxRange);
      const dist = d < 0 ? p.maxRange : d;
      if (deg === 0) front = dist;
      const straight = Math.cos(rad);
      const score = dist * (1 - p.biasStraight + p.biasStraight * Math.max(0, straight)) - Math.abs(deg) * 0.06;
      if (score > bestScore) { bestScore = score; bestAngle = rad; }
    }

    const u = Math.max(-1, Math.min(1, p.steerGain * bestAngle * 8));
    if (f % p.pwmQ === 0) {
      err += u;
      if (err >= 0.5) { dir = 1; err -= 1; } else if (err <= -0.5) { dir = -1; err += 1; } else dir = 0;
    }
    const brake = front < Math.max(6, v * p.brakeClear);
    const c = { up: !brake, down: brake, left: dir > 0, right: dir < 0, reset: false };
    rec.recordFrame(c);
    const prev = { x, y, z };
    s = sim.step(carId, c, 1);
    travelled += Math.hypot(s.position.x - prev.x, s.position.y - prev.y, s.position.z - prev.z);
    if (s.position.y < minY) minY = s.position.y;
    if (s.nextCheckpointIndex > cp) cp = s.nextCheckpointIndex;
    if (f % 500 === 0) trace.push([f, Math.round(travelled), Math.round(s.speedKmh), cp, +s.position.x.toFixed(0), +s.position.y.toFixed(1), +s.position.z.toFixed(0)]);
    if (hasFinished(s)) { fin = f + 1; finV = s.speedKmh; break; }
    if (f > 500 && s.position.y < floorY - 4) break;
  }

  return { fin, finV, minY, travelled, cp, trace, recorder: rec, frames: fin > 0 ? fin : maxFrames };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2];
  if (!trackName) {
    console.error("usage: node scripts/wr/explore_drive.mjs <track> [--params json] [--out replay] [--max-sec 90]");
    process.exit(1);
  }
  const params = JSON.parse(argOf("params", "{}"));
  const outPath = argOf("out", path.join(REPO, `runs/${trackName}/explore.replay`));
  const maxSec = Number(argOf("max-sec", 90));
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  const raycaster = new TrackRaycaster(track, sim.partMetaById);
  const r = await exploreLap(sim, track, raycaster, params, { maxSec });
  console.log(JSON.stringify({
    track: trackName, finished: r.fin > 0, timeS: r.fin > 0 ? +(r.fin / 1000).toFixed(3) : null,
    finSpeedKmh: Math.round(r.finV), travelledM: Math.round(r.travelled), checkpoints: r.cp,
    minY: +r.minY.toFixed(2),
  }));
  console.log(JSON.stringify({ trace: r.trace.slice(0, 40) }));
  if (r.fin > 0) {
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, r.recorder.serialize());
  }
}

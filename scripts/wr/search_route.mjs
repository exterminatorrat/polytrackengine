// Track-agnostic route discovery by snapshot shooting.
//
// From a frontier of physics states it fires short randomised control bursts, keeps the
// states that get closest to the next gate, and repeats. It needs no centreline, no map and
// no learned policy: the physics plus the checkpoint order define the route, so it works on
// any track and finds jumps/drops that a surface planner cannot reason about.
//
//   node scripts/wr/search_route.mjs <track> [--beam 8] [--samples 24] [--horizon 700]
//                                     [--max-sec 40] [--out runs/<track>/route.replay]
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder, } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const KEY = (c) => (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
const CTRL = (mask) => ({ up: !!(mask & 1), right: !!(mask & 2), down: !!(mask & 4), left: !!(mask & 8), reset: false });

/**
 * One randomised burst: a gas/brake pattern plus steering PWM driven by a slowly wandering
 * set-point, which is expressive enough to discover braking points and turns.
 */
function makePolicy(rand, horizon) {
  const steerTargets = [];
  let cur = (rand() - 0.5) * 2;
  for (let t = 0; t < horizon; t += 40) {
    if (rand() < 0.55) cur = Math.max(-1, Math.min(1, cur + (rand() - 0.5) * 1.6));
    steerTargets.push(cur);
  }
  const brakeBias = rand() * 0.45;
  const brakeWindows = [];
  for (let k = 0; k < 3; k++) {
    if (rand() < 0.6) brakeWindows.push([Math.floor(rand() * horizon), 60 + Math.floor(rand() * 260)]);
  }
  const quantum = 2 + Math.floor(rand() * 6);
  const gasFloor = 0.75 + rand() * 0.25;
  return (f) => {
    const idx = Math.min(steerTargets.length - 1, Math.floor(f / 40));
    let brake = rand() < brakeBias * 0.08;
    for (const [start, len] of brakeWindows) if (f >= start && f < start + len) brake = true;
    const gas = !brake && rand() < gasFloor;
    return { target: steerTargets[idx], brake, gas, quantum };
  };
}

export async function searchRoute(sim, track, opts = {}) {
  const beam = opts.beam ?? 8;
  const samples = opts.samples ?? 24;
  const horizon = opts.horizon ?? 700;
  const maxSec = opts.maxSec ?? 40;
  const seed = opts.seed ?? 1;
  const rand = mulberry32(seed);
  const floorY = track.bounds.min.y * 5 + 0.22;

  const gates = [
    ...track.checkpoints.map((c) => ({ x: c.x, y: c.y, z: c.z })),
    ...track.finishes.map((f) => ({ x: f.x, y: f.y, z: f.z })),
  ];
  const carId = sim.createCar(track);
  sim.resetCar(carId);
  const st0 = sim.step(carId, CTRL(0), 1);
  let frontier = [{
    snap: sim.snapshot(),
    actions: [],
    frames: 1,
    gate: 0,
    pos: { ...st0.position },
    speed: 0,
    score: 0,
    minY: st0.position.y,
  }];

  let finished = null;
  const deadline = Date.now() + maxSec * 1000;

  while (Date.now() < deadline && frontier.length) {
    const next = [];
    for (const node of frontier) {
      for (let k = 0; k < samples; k++) {
        sim.restore(node.snap);
        const plan = makePolicy(rand, horizon);
        const actions = [];
        let dir = 0, err = 0;
        let gate = node.gate;
        let best = Infinity;
        let fin = false;
        let pos = node.pos;
        let minY = node.minY;
        for (let f = 0; f < horizon; f++) {
          const pol = plan(f);
          if (f % pol.quantum === 0) {
            err += pol.target;
            if (err >= 0.5) { dir = 1; err -= 1; } else if (err <= -0.5) { dir = -1; err += 1; } else dir = 0;
          }
          const c = { up: pol.gas, down: pol.brake, left: dir > 0, right: dir < 0, reset: false };
          actions.push(KEY(c));
          const s = sim.step(carId, c, 1);
          pos = s.position;
          if (pos.y < minY) minY = pos.y;
          if (pos.y < floorY - 4 && f > 100) { minY = -1e9; break; }
          const nextGate = Math.min(gates.length - 1, s.nextCheckpointIndex);
          if (nextGate > gate) gate = nextGate;
          const g = gates[Math.min(gate, gates.length - 1)];
          const d = Math.hypot(pos.x - g.x, pos.y - g.y, pos.z - g.z);
          if (d < best) best = d;
          if (s.hasFinished) {
            fin = true;
            actions.push(...[]);
            finished = {
              actions: node.actions.concat(actions),
              frames: node.frames + f + 1,
              fin: node.frames + f + 1,
            };
            break;
          }
        }
        if (fin) break;
        if (minY < floorY - 4) continue;
        next.push({
          snap: sim.snapshot(),
          actions: node.actions.concat(actions),
          frames: node.frames + horizon,
          gate,
          pos: { ...pos },
          speed: 0,
          score: gate * 1000 - best,
          minY,
        });
      }
      if (finished) break;
    }
    if (finished) break;
    next.sort((a, b) => b.score - a.score);
    // keep the frontier diverse: distinct gates first, then score
    const kept = [];
    const seen = new Set();
    for (const n of next) {
      const key = `${n.gate}:${Math.round(n.pos.x / 12)}:${Math.round(n.pos.z / 12)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      kept.push(n);
      if (kept.length >= beam) break;
    }
    frontier = kept;
    if (frontier.length) {
      const b = frontier[0];
      process.stderr.write(`[route] t=${(b.frames / 1000).toFixed(1)}s gate=${b.gate} pos=${b.pos.x.toFixed(0)},${b.pos.y.toFixed(0)},${b.pos.z.toFixed(0)}\n`);
    }
  }

  return finished;
}

export function actionsToReplay(actions, frames) {
  const rec = new ReplayRecorder();
  for (let f = 0; f < frames; f++) {
    rec.recordFrame(CTRL(actions[f] ?? 0));
  }
  return rec;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2];
  if (!trackName) {
    console.error("usage: node scripts/wr/search_route.mjs <track> [--beam 8] [--samples 24] [--horizon 700] [--max-sec 40] [--out replay]");
    process.exit(1);
  }
  const outPath = argOf("out", path.join(REPO, `runs/${trackName}/route.replay`));
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  const t0 = performance.now();
  const res = await searchRoute(sim, track, {
    beam: Number(argOf("beam", 8)),
    samples: Number(argOf("samples", 24)),
    horizon: Number(argOf("horizon", 700)),
    maxSec: Number(argOf("max-sec", 40)),
    seed: Number(argOf("seed", 1)),
  });
  const ms = Math.round(performance.now() - t0);
  if (!res) {
    console.log(JSON.stringify({ track: trackName, finished: false, ms }));
    process.exit(2);
  }
  const rec = actionsToReplay(res.actions, res.frames);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, rec.serialize());
  console.log(JSON.stringify({ track: trackName, finished: true, timeS: +(res.fin / 1000).toFixed(3), out: path.relative(REPO, outPath), ms }));
}

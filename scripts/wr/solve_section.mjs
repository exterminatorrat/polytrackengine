// Section solver: get from one gate to the next with snapshot beam search over
// pure-pursuit control variants. This is the piece that cracks switchbacks, banked ramps
// and jumps, where a single fixed controller line fails.
//
//   node scripts/wr/solve_section.mjs <track> --gate 0 [--prefix-frames N] [--beam 12]
//                                     [--variants 24] [--horizon 300] [--max-sec 60]
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { applyInvQuat } from "../../sim/geometry.mjs";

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
const CTRL = (m) => ({ up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false });

const hasFinished = (s) => !!(s && s.hasFinished);

/**
 * Solve one gate-to-gate section. `prefix` is the recorded mask list from the start of the
 * lap; the solver restores the state at the end of the prefix and only searches forward.
 */
export function solveSection(sim, track, opts = {}) {
  const gateIdx = opts.gate ?? 0;
  const gates = [...track.checkpoints, ...track.finishes];
  const target = gates[Math.min(gateIdx, gates.length - 1)];
  const beam = opts.beam ?? 12;
  const variants = opts.variants ?? 24;
  const horizon = opts.horizon ?? 300;
  const maxSec = opts.maxSec ?? 60;
  const rand = mulberry32(opts.seed ?? 1);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const carId = opts.carId ?? sim.createCar(track);
  sim.resetCar(carId);

  const prefix = opts.prefix ?? [];
  let s = null, minYAll = Infinity;
  for (const mask of prefix) {
    s = sim.step(carId, CTRL(mask), 1);
    if (s.position.y < minYAll) minYAll = s.position.y;
  }
  const startFrames = prefix.length;
  const dist = (p) => Math.hypot(p.x - target.x, p.y - target.y, p.z - target.z);

  let frontier = [{
    snap: sim.snapshot(),
    pos: s ? { ...s.position } : { ...track.startTransform.position },
    quat: s ? { ...s.quaternion } : { ...track.startTransform.quaternion },
    speed: s ? s.speedKmh : 0,
    cpi: s ? s.nextCheckpointIndex : 0,
    actions: [],
    frames: startFrames,
    score: -dist(s ? s.position : track.startTransform.position),
    minY: minYAll,
  }];

  const deadline = Date.now() + maxSec * 1000;
  let solved = null;

  while (Date.now() < deadline && frontier.length && !solved) {
    const next = [];
    for (const node of frontier) {
      for (let v = 0; v < variants; v++) {
        sim.restore(node.snap);
        const look = 8 + rand() * 30;           // m
        const gain = 0.9 + rand() * 2.4;
        const quantum = 2 + Math.floor(rand() * 7);
        const stick = (rand() - 0.5) * 12;      // lateral offset in m
        const brakeAt = 0.9 + rand() * 0.9;     // brake factor around ramp/curve
        const actions = [];
        let dir = 0, err = 0;
        let pos = node.pos, quat = node.quat;
        let best = dist(node.pos);
        let cpi = node.cpi, minY = node.minY, fin = false;
        let brakeLeft = 0;
        for (let f = 0; f < horizon; f++) {
          const v0 = (node.speed + f * 0.02) / 3.6;
          const dx = target.x - pos.x, dy = target.y - pos.y, dz = target.z - pos.z;
          const d = Math.hypot(dx, dz) || 1;
          // aim slightly off the gate to bank through curves
          const aimX = pos.x + (dx / d) * Math.min(d, look) - (dz / d) * stick * 0.08;
          const aimZ = pos.z + (dz / d) * Math.min(d, look) + (dx / d) * stick * 0.08;
          const loc = applyInvQuat(aimX - pos.x, dy, aimZ - pos.z, quat);
          const heading = Math.atan2(loc[0], loc[2]);
          const u = Math.max(-1, Math.min(1, gain * heading));
          if (f % quantum === 0) {
            err += u;
            if (err >= 0.5) { dir = 1; err -= 1; } else if (err <= -0.5) { dir = -1; err += 1; } else dir = 0;
          }
          // brake when closing on the target faster than we can turn
          if (brakeLeft > 0) brakeLeft--;
          else if (Math.abs(heading) > 0.55 && v0 > 12 * brakeAt) brakeLeft = 60 + Math.floor(rand() * 80);
          const c = { up: brakeLeft === 0, down: brakeLeft > 0, left: dir > 0, right: dir < 0, reset: false };
          actions.push(KEY(c));
          s = sim.step(carId, c, 1);
          pos = s.position;
          quat = s.quaternion;
          if (pos.y < minY) minY = pos.y;
          if (s.nextCheckpointIndex > cpi) cpi = s.nextCheckpointIndex;
          const dd = dist(pos);
          if (dd < best) best = dd;
          if (s.hasFinished || cpi > node.cpi) { solved = { actions, frames: node.frames + f + 1, dist: dd }; fin = true; break; }
          if (pos.y < floorY - 4 && f > 60) { minY = -1e9; break; }
        }
        if (fin) break;
        if (minY < floorY - 4) continue;
        next.push({
          snap: sim.snapshot(),
          pos: { ...pos },
          quat: { ...quat },
          speed: s.speedKmh,
          cpi,
          actions: node.actions.concat(actions),
          frames: node.frames + horizon,
          score: -best,
          minY,
        });
      }
      if (solved) break;
    }
    if (solved) break;
    next.sort((a, b) => b.score - a.score);
    const kept = [];
    const seen = new Set();
    for (const n of next) {
      const key = `${Math.round(n.pos.x / 6)}:${Math.round(n.pos.z / 6)}:${Math.round(n.pos.y / 4)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      kept.push(n);
      if (kept.length >= beam) break;
    }
    frontier = kept;
    if (frontier.length) {
      process.stderr.write(`[section ${gateIdx}] t=${(frontier[0].frames / 1000).toFixed(2)}s best=${(-frontier[0].score).toFixed(1)}m of ${dist(frontier[0].pos).toFixed(1)}m pos=${frontier[0].pos.x.toFixed(0)},${frontier[0].pos.y.toFixed(0)},${frontier[0].pos.z.toFixed(0)}\n`);
    }
  }

  return solved ? { ...solved, actions: prefix.concat(solved.actions) } : null;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2];
  const gate = Number(argOf("gate", 0));
  const prefixPath = argOf("prefix", null);
  const prefix = prefixPath && fs.existsSync(prefixPath)
    ? JSON.parse(fs.readFileSync(prefixPath, "utf8")).actions
    : [];
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  const t0 = performance.now();
  const res = solveSection(sim, track, {
    gate,
    prefix,
    beam: Number(argOf("beam", 12)),
    variants: Number(argOf("variants", 24)),
    horizon: Number(argOf("horizon", 300)),
    maxSec: Number(argOf("max-sec", 60)),
    seed: Number(argOf("seed", 1)),
  });
  const ms = Math.round(performance.now() - t0);
  if (!res) {
    console.log(JSON.stringify({ track: trackName, gate, solved: false, ms }));
    process.exit(2);
  }
  const out = argOf("out", path.join(REPO, `runs/${trackName}/section_${gate}.json`));
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(res));
  console.log(JSON.stringify({ track: trackName, gate, solved: true, timeS: +(res.frames / 1000).toFixed(3), out: path.relative(REPO, out), ms }));
}

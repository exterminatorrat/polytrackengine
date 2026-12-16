// Structured pedal sweep: the moves a driver actually makes, applied to a real lap.
//
// Random mutation has almost no acceptance rate on a 17 s lap, but drivers improve laps with a
// small vocabulary: brake later, release the brake earlier, delete a light brake, and get on the
// gas through coasting. Each of those is a contiguous edit anchored to an existing pedal block,
// so the candidate stays recognisable and usually still completes the lap. Every candidate is a
// full lap from frame 0 and only verified improvements are kept.
//
//   node scripts/wr/brakesweep.mjs --track summer2 --seed replays/summer2_wr_17.704s.replay \
//        --procs 8 --rounds 60 --out runs/summer2/pedals/a
import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { verifyReplay } from "./gen_lap.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

const TRACK = argOf("track", "summer2");
const TRACK_PATH = path.join(ASSET_DIR, `tracks/official/${TRACK}.track`);
const SEED_PATH = argOf("seed", path.join(REPO, `replays/${TRACK}_wr_latest.replay`));
const N_PROCS = Number(argOf("procs", 8));
const ROUNDS = Number(argOf("rounds", 60));
const MAX_CANDIDATES = Number(argOf("max-candidates", 480));
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/pedals/${Date.now()}`));

const UP = 1, RIGHT = 2, DOWN = 4, LEFT = 8;
const ctrl = (m) => ({ up: !!(m & UP), right: !!(m & RIGHT), down: !!(m & DOWN), left: !!(m & LEFT), reset: false });

const masksFromToggles = (toggles, frames) => {
  const out = new Uint8Array(frames);
  for (let f = 0; f < frames; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    out[f] = (c.up ? UP : 0) | (c.right ? RIGHT : 0) | (c.down ? DOWN : 0) | (c.left ? LEFT : 0);
  }
  return out;
};

function blocksOf(masks) {
  const out = [];
  for (let f = 0; f < masks.length; f++) {
    let g = f;
    while (g + 1 < masks.length && masks[g + 1] === masks[f]) g++;
    out.push({ a: f, b: g, mask: masks[f] });
    f = g;
  }
  return out;
}

/** Structured candidate moves anchored on existing pedal blocks. */
function candidates(masks) {
  const n = masks.length;
  const out = [];
  const prevMask = (i) => (i > 0 ? masks[i - 1] : 0);
  const setRange = (arr, a, b, m) => {
    for (let f = Math.max(0, a); f < Math.min(n, b); f++) arr[f] = m;
  };

  for (const blk of blocksOf(masks)) {
    const len = blk.b - blk.a + 1;
    if (blk.mask & DOWN) {
      // brake later: hold the previous input a bit longer, then brake
      for (const d of [8, 16, 30, 50, 80, 120]) {
        const c = masks.slice();
        setRange(c, blk.a, blk.a + d, prevMask(blk.a));
        setRange(c, blk.b + 1, blk.b + 1 + d, blk.mask);
        out.push(c);
      }
      // brake earlier (helps when the entry is tight)
      for (const d of [10, 25, 50]) {
        const c = masks.slice();
        setRange(c, blk.a - d, blk.a, blk.mask);
        setRange(c, blk.b - d + 1, blk.b + 1, prevMask(blk.a));
        out.push(c);
      }
      // release the brake earlier, back on the gas sooner
      for (const d of [10, 20, 40, 70]) {
        const c = masks.slice();
        setRange(c, blk.b - d + 1, blk.b + 1, blk.mask & ~DOWN | UP);
        out.push(c);
      }
      // delete a light brake outright
      if (len <= 140) {
        const c = masks.slice();
        setRange(c, blk.a, blk.b + 1, prevMask(blk.a));
        out.push(c);
      }
    } else if (blk.mask === 0 && len >= 25) {
      // coasting costs nothing to remove
      for (const d of [1, 0.5]) {
        const c = masks.slice();
        const keep = Math.floor(len * d);
        setRange(c, blk.a, blk.b + 1 - keep, UP);
        out.push(c);
      }
    } else if ((blk.mask === UP || blk.mask === (UP | RIGHT) || blk.mask === (UP | LEFT)) && len <= 80) {
      // hold the throttle a little longer into the next input
      for (const d of [10, 25, 50]) {
        const c = masks.slice();
        setRange(c, blk.b + 1, blk.b + 1 + d, UP);
        out.push(c);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- worker
if (process.env.WR_PEDAL_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const floorY = track.bounds.min.y * 5 + 0.22;

  const evaluate = (masks) => {
    sim.resetCar(carId);
    let minY = Infinity, fin = -1, finV = 0;
    for (let f = 0; f < masks.length; f++) {
      const s = sim.step(carId, ctrl(masks[f]), 1);
      if (s.position.y < minY) minY = s.position.y;
      if (minY < floorY - 4 && f > 100) break;
      if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
    }
    return { fin, finV, minY };
  };

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      process.send({ type: "res", results: msg.batch.map((b) => ({ idx: b.idx, res: evaluate(b.masks) })) });
    } else if (msg.type === "exit") process.exit(0);
  });
} else {
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const seedVer = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedVer.finished) {
    console.error("seed does not finish");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });
  let masks = masksFromToggles(seedT, seedVer.fin);
  let bestFrames = seedVer.fin;

  console.log(JSON.stringify({
    event: "start", track: TRACK, seed: path.basename(SEED_PATH), seedFin: bestFrames,
    blocks: blocksOf(masks).length, procs: N_PROCS, rounds: ROUNDS, out: path.relative(REPO, OUT_DIR),
  }));

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_PEDAL_WORKER: "1" } }));

  const evalBatch = (cands) => new Promise((resolve) => {
    const out = new Array(cands.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    cands.forEach((m, idx) => chunks[idx % N_PROCS].push({ idx, masks: m }));
    workers.forEach((w, wi) => {
      const onMsg = (m) => {
        if (m.type !== "res") return;
        w.off("message", onMsg);
        for (const it of m.results) out[it.idx] = it.res;
        if (++done === workers.length) resolve(out);
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi] });
    });
  });

  const save = (arr, ver) => {
    const rec = new ReplayRecorder();
    for (let f = 0; f < arr.length; f++) rec.recordFrame(ctrl(arr[f]));
    const timeS = ver.fin / 1000;
    fs.writeFileSync(path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY }));
    return timeS;
  };

  const verify = (arr) => {
    const rec = new ReplayRecorder();
    for (let f = 0; f < arr.length; f++) rec.recordFrame(ctrl(arr[f]));
    const toggles = ReplayRecorder.deserialize(rec.serialize());
    return verifyReplay(sim0, track0, toggles, { maxSec: 120 });
  };

  let staleRounds = 0;
  for (let round = 1; round <= ROUNDS; round++) {
    const cands = candidates(masks).slice(0, MAX_CANDIDATES);
    if (!cands.length) break;
    const results = await evalBatch(cands);
    const finishers = results.filter((r) => r.fin > 0);
    const fastest = finishers.length ? Math.min(...finishers.map((r) => r.fin)) : -1;
    console.log(JSON.stringify({ event: "round", round, candidates: cands.length, finishers: finishers.length, fastest }));
    let bestIdx = -1, bestMs = bestFrames;
    for (let i = 0; i < results.length; i++) {
      if (results[i].fin > 0 && results[i].fin < bestMs) { bestMs = results[i].fin; bestIdx = i; }
    }
    if (bestIdx >= 0) {
      const cand = cands[bestIdx];
      const ver = verify(cand);
      if (ver.finished && ver.fin < bestFrames) {
        masks = cand;
        bestFrames = ver.fin;
        const t = save(masks, ver);
        console.log(JSON.stringify({ event: "improve", round, timeS: t, gainMs: bestFrames - ver.fin === 0 ? 0 : undefined, gates: ver.gates, minY: +ver.minY.toFixed(2), candidates: cands.length }));
        staleRounds = 0;
      } else {
        staleRounds++;
      }
    } else {
      staleRounds++;
    }
    if (staleRounds >= 6) {
      // nothing left at this move scale: widen by re-sampling from the best lap
      console.log(JSON.stringify({ event: "plateau", round, bestFrames }));
      break;
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(JSON.stringify({ event: "done", track: TRACK, seedFin: seedVer.fin, bestFrames, out: path.relative(REPO, OUT_DIR) }));
}

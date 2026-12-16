// Track-agnostic toggle hill-climber.
//
// A human lap leaves a lot on the table in the pedal work, and one full-lap roll costs only
// a few tens of milliseconds in this engine, so direct mutation beats gradient-free search in
// high dimension: mutate one contiguous input segment at a time (release a brake, shift a
// brake, add a brake, flip a steering pulse) and keep whatever finishes faster.
//
//   node scripts/wr/hillclimb.mjs --track summer2 --seed replays/summer2_wr_17.786s.replay \
//        --procs 8 --seconds 600 --out runs/summer2/hc/a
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
const SECONDS = Number(argOf("seconds", 600));
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/hc/${Date.now()}`));
const MAX_FRAMES = Number(argOf("max-frames", 60000));
// Mutating anywhere in a 18 s lap almost always breaks it, so restrict the search to a
// window of the lap (fractions of the seed lap, or absolute frames).
const FROM_FRAC = Number(argOf("from-frac", 0));
const TO_FRAC = Number(argOf("to-frac", 1));

const masksFromToggles = (toggles, frames) => {
  const out = new Uint8Array(frames);
  for (let f = 0; f < frames; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    out[f] = (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
  }
  return out;
};

const togglesFromMasks = (masks) => {
  const rec = new ReplayRecorder();
  for (let f = 0; f < masks.length; f++) {
    const m = masks[f];
    rec.recordFrame({ up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false });
  }
  return rec;
};

// ---------------------------------------------------------------- worker
if (process.env.WR_HC_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const finish = track.finishes[0];
  const carId = sim.createCar(track);

  const evaluate = (masks) => {
    sim.resetCar(carId);
    let minY = Infinity, bestDist = Infinity, fin = -1, finV = 0;
    for (let f = 0; f < masks.length && f < MAX_FRAMES; f++) {
      const m = masks[f];
      const s = sim.step(carId, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
      if (s.position.y < minY) minY = s.position.y;
      if (minY < floorY - 4) break;
      const d = Math.hypot(s.position.x - finish.x, s.position.y - finish.y, s.position.z - finish.z);
      if (d < bestDist) bestDist = d;
      if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
    }
    const fitness = fin > 0 ? fin - (finV - 300) * 0.02 : 120000 + bestDist * 10;
    return { fitness, fin, finV, minY, bestDist };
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
  const frames = seedVer.fin;
  const baseMasks = masksFromToggles(seedT, frames);
  fs.mkdirSync(OUT_DIR, { recursive: true });

  // Candidate moves are expressed as contiguous segments; only segments of real toggles are
  // interesting, so pre-compute the toggle runs once.
  const runs = [];
  for (let f = 0; f < frames; f++) {
    let g = f;
    while (g + 1 < frames && baseMasks[g + 1] === baseMasks[f]) g++;
    runs.push({ a: f, b: g, mask: baseMasks[f] });
    f = g;
  }

  console.log(JSON.stringify({ event: "start", track: TRACK, seedFin: frames, runs: runs.length, procs: N_PROCS, seconds: SECONDS, out: path.relative(REPO, OUT_DIR) }));

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_HC_WORKER: "1" } }));

  const evalBatch = (cands) => new Promise((resolve) => {
    const out = new Array(cands.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    cands.forEach((masks, idx) => chunks[idx % N_PROCS].push({ idx, masks }));
    workers.forEach((w, wi) => {
      const onMsg = (m) => {
        w.off("message", onMsg);
        for (const it of m.results) out[it.idx] = it.res;
        if (++done === workers.length) resolve(out);
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: chunks[wi] });
    });
  });

  const rand = (n) => Math.floor(Math.random() * n);
  const mutFrom = Math.floor(frames * FROM_FRAC);
  const mutTo = Math.floor(frames * TO_FRAC);
  const windowRuns = runs.filter((r) => r.b >= mutFrom && r.a <= mutTo);
  const pickRun = () => (windowRuns.length ? windowRuns[rand(windowRuns.length)] : runs[rand(runs.length)]);
  const randInWindow = (len) => {
    const hi = Math.max(mutFrom + 1, mutTo - len);
    return mutFrom + rand(Math.max(1, hi - mutFrom));
  };

  const mutate = (masks) => {
    const out = masks.slice();
    const kind = Math.random();
    const run = pickRun();
    if (kind < 0.34) {
      // release a segment (drop to coast), or to a plain gas if it was braking
      const from = Math.max(mutFrom, run.a - 200), to = Math.min(mutTo, run.b + 200);
      const a = from + rand(Math.max(1, to - from));
      const len = 10 + rand(260);
      const repl = rand(2) === 0 ? 1 : 0;
      for (let f = a; f < Math.min(frames, a + len); f++) out[f] = repl;
    } else if (kind < 0.62) {
      // shift this segment in time
      const len = run.b - run.a + 1;
      const shift = (Math.random() < 0.5 ? -1 : 1) * (5 + rand(120));
      const a = run.a, b = run.b;
      const seg = masks.slice(a, b + 1);
      for (let f = a; f <= b; f++) out[f] = masks[Math.max(0, Math.min(frames - 1, f - shift))];
      const na = Math.max(0, a + shift), nb = Math.min(frames - 1, na + seg.length - 1);
      for (let i = 0; i < seg.length && na + i < frames; i++) out[na + i] = seg[i];
    } else if (kind < 0.86) {
      // add a brake tap
      const len = 20 + rand(200);
      const a = randInWindow(len);
      for (let f = a; f < Math.min(frames, a + len); f++) out[f] = (out[f] & ~5) | 4;
    } else {
      // flip a steering window to a constant side
      const len = 30 + rand(300);
      const a = randInWindow(len);
      const side = Math.random() < 0.5 ? 2 : 8;
      for (let f = a; f < Math.min(frames, a + len); f++) out[f] = (out[f] & ~10) | side;
    }
    return out;
  };

  const saveCandidate = (masks, res) => {
    const rec = togglesFromMasks(masks.slice(0, res.fin));
    const toggles = ReplayRecorder.deserialize(rec.serialize());
    const ver = verifyReplay(sim0, track0, toggles, { maxSec: 120 });
    if (!ver.finished || ver.fin >= frames) return null;
    const timeS = ver.fin / 1000;
    const file = path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`);
    fs.writeFileSync(file, rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY }));
    return { timeS, ver };
  };

  let bestMasks = baseMasks;
  let bestFitness = seedVer.fin;
  let bestTime = frames;
  const batchSize = N_PROCS * 4;
  const deadline = Date.now() + SECONDS * 1000;
  let gen = 0;

  while (Date.now() < deadline) {
    gen++;
    const cands = [];
    for (let i = 0; i < batchSize; i++) cands.push(mutate(bestMasks));
    const results = await evalBatch(cands);
    let improved = false;
    for (let i = 0; i < results.length; i++) {
      if (results[i].fitness < bestFitness) {
        bestFitness = results[i].fitness;
        bestMasks = cands[i];
        improved = true;
      }
    }
    if (improved && results.some((r) => r.fin > 0)) {
      const bestIdx = results.reduce((bi, r, i) => (r.fitness < results[bi].fitness ? i : bi), 0);
      if (results[bestIdx].fin > 0) {
        const saved = saveCandidate(bestMasks, results[bestIdx]);
        if (saved) {
          bestTime = saved.ver.fin;
          console.log(JSON.stringify({ event: "improve", gen, timeS: saved.timeS, gates: saved.ver.gates, minY: +saved.ver.minY.toFixed(2) }));
        }
      }
    }
    if (gen % 10 === 0) console.log(JSON.stringify({ event: "gen", gen, bestFitness: +Number(bestFitness).toFixed(0), bestTime, rate: Math.round((gen * batchSize) / ((Date.now() - (deadline - SECONDS * 1000)) / 1000)) }));
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(JSON.stringify({ event: "done", track: TRACK, seedFin: frames, bestTime, out: path.relative(REPO, OUT_DIR) }));
}

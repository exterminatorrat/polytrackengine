// Shortcut search: keep a human lap exactly up to a frame, then let the search deviate.
//
// The human recording already solves the hard part of this track (the ramp and the tunnel), so
// there is no reason to re-learn it. This takes the recording up to a chosen frame, then searches
// the next stretch with a *gate* objective - reach the next checkpoint as fast as possible, from
// wherever the car actually is - so a line that cuts inside a corner the human drove around is
// scored as the win it is. The winner is then spliced back into the lap and re-verified whole.
//
//   node scripts/wr/shortcut.mjs --track summer2 --seed replays/summer2_wr_17.704s.replay \
//        --from 7200 --gate 0 --knots 24 --gens 300 --procs 8 --out runs/summer2/cut/a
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
const FROM = Number(argOf("from", 7200));
const GATE = Number(argOf("gate", 0));
const WINDOW = Number(argOf("window", 2600));
const N_PROCS = Number(argOf("procs", 8));
const GENS = Number(argOf("gens", 300));
const KNOTS = Number(argOf("knots", 24));
const QUANTUM = Number(argOf("quantum", 4));
const SIGMA0 = Number(argOf("sigma", 0.09));
const OUT_DIR = argOf("out", path.join(REPO, `runs/${TRACK}/cut/${Date.now()}`));
const DIMS = KNOTS * 2;

const ctrlOf = (steer, throttle) => ({
  up: throttle > 0, down: throttle < 0, left: steer < 0, right: steer > 0, reset: false,
});

/** Knots -> binary inputs across a window, sigma-delta modulated. */
function renderFrames(vec, frames, out) {
  const steer = vec.slice(0, KNOTS), thr = vec.slice(KNOTS);
  let sErr = 0, tErr = 0, dir = 0, t = 0;
  for (let f = 0; f < frames; f++) {
    if (f % QUANTUM === 0) {
      const at = Math.min(1, f / Math.max(1, frames - 1)) * (KNOTS - 1);
      const i0 = Math.floor(at), i1 = Math.min(KNOTS - 1, i0 + 1), fr = at - i0;
      const sv = Math.max(-1, Math.min(1, steer[i0] * (1 - fr) + steer[i1] * fr));
      sErr += sv;
      if (sErr >= 0.5) { dir = 1; sErr -= 1; } else if (sErr <= -0.5) { dir = -1; sErr += 1; } else dir = 0;
      const tv = Math.max(-1, Math.min(1, thr[i0] * (1 - fr) + thr[i1] * fr));
      tErr += tv;
      if (tErr >= 0.5) { t = 1; tErr -= 1; } else if (tErr <= -0.5) { t = -1; tErr += 1; } else t = 0;
    }
    out[f] = (t > 0 ? 1 : 0) | (dir > 0 ? 2 : 0) | (t < 0 ? 4 : 0) | (dir < 0 ? 8 : 0);
  }
}

function extract(vecLen, masks, a, b) {
  const steer = new Array(KNOTS).fill(0), thr = new Array(KNOTS).fill(0);
  const n = b - a;
  for (let k = 0; k < KNOTS; k++) {
    const s0 = Math.floor((k * n) / KNOTS), s1 = Math.floor(((k + 1) * n) / KNOTS);
    let s = 0, t = 0, c = 0;
    for (let f = s0; f < s1; f++) {
      const m = masks[a + f];
      s += (m & 2 ? 1 : 0) - (m & 8 ? 1 : 0);
      t += (m & 1 ? 1 : 0) - (m & 4 ? 1 : 0);
      c++;
    }
    steer[k] = c ? s / c : 0;
    thr[k] = c ? t / c : 0;
  }
  return [...steer, ...thr];
}

// ---------------------------------------------------------------- worker
if (process.env.WR_CUT_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const floorY = track.bounds.min.y * 5 + 0.22;
  const gates = [...track.checkpoints, ...track.finishes];
  const target = gates[Math.min(GATE, gates.length - 1)];
  const targetCp = Math.min(GATE, gates.length - 1) + 1;   // nextCheckpointIndex that means "passed"
  const isFinishGate = targetCp > track.checkpoints.length;
  let snap = null, windowFrames = WINDOW;

  const evaluate = (vec) => {
    sim.restore(snap);
    const masks = new Uint8Array(windowFrames);
    renderFrames(vec, windowFrames, masks);
    let minY = Infinity, bestDist = Infinity, gateF = -1, speed = 0;
    for (let f = 0; f < windowFrames; f++) {
      const m = masks[f];
      const s = sim.step(carId, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
      if (s.position.y < minY) minY = s.position.y;
      if (minY < floorY - 4) break;
      const d = Math.hypot(s.position.x - target.x, s.position.y - target.y, s.position.z - target.z);
      if (d < bestDist) bestDist = d;
      if (isFinishGate ? s.hasFinished : s.nextCheckpointIndex >= targetCp) { gateF = f + 1; speed = s.speedKmh; break; }
    }
    return { gateF, speed, minY, bestDist };
  };

  process.on("message", (msg) => {
    if (msg.type === "state") {
      sim.resetCar(carId);
      for (let f = 0; f < msg.prefix.length; f++) {
        const m = msg.prefix[f];
        sim.step(carId, { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }, 1);
      }
      snap = sim.snapshot();
      windowFrames = msg.windowFrames;
      process.send({ type: "ready" });
    } else if (msg.type === "eval") {
      process.send({ type: "res", results: msg.batch.map((b) => ({ idx: b.idx, res: evaluate(b.vec) })) });
    } else if (msg.type === "exit") process.exit(0);
  });
} else if (import.meta.url === `file://${process.argv[1]}`) {
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const seedVer = verifyReplay(sim0, track0, seedT, { maxSec: 120 });
  if (!seedVer.finished) {
    console.error("seed does not finish");
    process.exit(1);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const frames = seedVer.fin;
  const masks = new Uint8Array(frames);
  for (let f = 0; f < frames; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    masks[f] = (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0);
  }
  const windowFrames = Math.min(WINDOW, frames - FROM);

  // reference: how fast the human reaches the gate from this point
  const carRef = sim0.createCar(track0);
  sim0.resetCar(carRef);
  const gates = [...track0.checkpoints, ...track0.finishes];
  const targetCp = Math.min(GATE, gates.length - 1) + 1;
  const isFinishGate = targetCp > track0.checkpoints.length;
  let refGateF = -1;
  for (let f = 0; f < frames; f++) {
    const s = sim0.step(carRef, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    if (f >= FROM && (isFinishGate ? s.hasFinished : s.nextCheckpointIndex >= targetCp)) { refGateF = f + 1 - FROM; break; }
  }

  console.log(JSON.stringify({
    event: "start", track: TRACK, seed: path.basename(SEED_PATH), seedFin: frames,
    from: FROM, window: windowFrames, gate: GATE, referenceFramesToGate: refGateF,
    knots: KNOTS, gens: GENS, procs: N_PROCS, out: path.relative(REPO, OUT_DIR),
  }));

  const workers = [];
  for (let i = 0; i < N_PROCS; i++) workers.push(fork(__filename, process.argv.slice(2), { env: { ...process.env, WR_CUT_WORKER: "1" } }));

  await Promise.all(workers.map((w) => new Promise((resolve) => {
    const onMsg = (m) => { if (m.type === "ready") { w.off("message", onMsg); resolve(); } };
    w.on("message", onMsg);
    w.send({ type: "state", prefix: Array.from(masks.slice(0, FROM)), windowFrames });
  })));

  const evalBatch = (vecs) => new Promise((resolve) => {
    const out = new Array(vecs.length);
    let done = 0;
    const chunks = Array.from({ length: N_PROCS }, () => []);
    vecs.forEach((vec, idx) => chunks[idx % N_PROCS].push({ idx, vec }));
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

  const randn = () => {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  // A gate reached is a win; among those, fewer frames (and more speed) is better. A gate not
  // reached is scored by how close the car got, which is a usable gradient for cutting corners.
  const score = (res) => (res.gateF > 0
    ? res.gateF - (res.speed - 300) * 0.02
    : 1e6 + res.bestDist * 10);

  let mean = extract(DIMS, masks, FROM, FROM + windowFrames);
  let sigma = SIGMA0;
  let bestScore = Infinity;
  let bestVec = mean.slice();
  let bestRes = null;

  const seedRes = await evalBatch([mean]);
  console.log(JSON.stringify({ event: "baseline", score: +score(seedRes[0]).toFixed(1), gateF: seedRes[0].gateF, bestDist: +seedRes[0].bestDist.toFixed(1) }));

  for (let gen = 1; gen <= GENS; gen++) {
    const cands = [bestVec];
    for (let k = 1; k < N_PROCS * 4; k++) cands.push(bestVec.map((v) => Math.max(-1, Math.min(1, v + sigma * randn()))));
    const results = await evalBatch(cands);
    const scored = results.map((r, i) => ({ i, r, s: score(r) })).sort((a, b) => a.s - b.s);
    if (scored[0].s < bestScore) {
      bestScore = scored[0].s;
      bestVec = cands[scored[0].i];
      bestRes = scored[0].r;
      sigma = Math.max(0.004, sigma * 0.94);
      if (gen % 5 === 0 || (bestRes.gateF > 0 && (refGateF <= 0 || bestRes.gateF < refGateF))) {
        console.log(JSON.stringify({ event: "best", gen, gateF: bestRes.gateF, speed: Math.round(bestRes.speed), bestDist: +bestRes.bestDist.toFixed(1), sigma: +sigma.toFixed(4) }));
      }
    } else {
      sigma = Math.min(0.5, sigma * 1.2);
    }
  }

  for (const w of workers) w.send({ type: "exit" });

  if (!bestRes || bestRes.gateF <= 0) {
    console.log(JSON.stringify({ event: "done", track: TRACK, spliced: false, reason: "search never reached the gate" }));
    process.exit(0);
  }

  // splice the winning stretch into the lap and verify the whole thing from frame 0
  const rendered = new Uint8Array(windowFrames);
  renderFrames(bestVec, windowFrames, rendered);
  const spliced = masks.slice();
  for (let i = 0; i < windowFrames; i++) spliced[FROM + i] = rendered[i];
  const rec = new ReplayRecorder();
  for (let f = 0; f < spliced.length; f++) {
    const m = spliced[f];
    rec.recordFrame({ up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false });
  }
  const toggles = ReplayRecorder.deserialize(rec.serialize());
  const ver = verifyReplay(sim0, track0, toggles, { maxSec: 120 });
  const out = { event: "spliced", finished: ver.finished, fin: ver.fin, gates: ver.gates, minY: +(+ver.minY).toFixed(2), seedFin: frames };
  if (ver.finished && ver.fin < frames) {
    const timeS = ver.fin / 1000;
    fs.writeFileSync(path.join(OUT_DIR, `${TRACK}_${timeS.toFixed(3)}s.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.replay"), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best.json"), JSON.stringify({ timeMs: ver.fin, gates: ver.gates, minY: ver.minY, vec: bestVec, from: FROM }));
    out.saved = timeS;
  }
  console.log(JSON.stringify(out));
}

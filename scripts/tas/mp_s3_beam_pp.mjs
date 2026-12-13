import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(__filename), "../..");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/mp_s3_beam_pp.mjs <seedReplay> <nProcs> <beamWidth> <tag>
// Global Receding-Horizon Beam Search over the Banked U-Turn (f=9150 -> 12850, 150ms chunks)
// with 1000Hz PWM actions (W, W+35%D, W+65%D, WD, WA, SD, S+50%D) ->
// followed by Closed-Loop Pure-Pursuit + Jump-2 Ramp WD-aim sweep on ALL beam survivors!
// Zero local minima: discovers brand-new U-turn topologies (including no-mid-brake wide-sweep)!
const SEED_PATH = path.resolve(process.argv[2] || "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const BEAM_W = Number(process.argv[4] || 80);
const TAG = process.argv[5] || "beam_pp_r1";
const OUT_DIR = path.join(REPO, "runs/beam_s3_pp", TAG);

const START_FRAME = 9250;
const CHUNK_MS = 150;
const N_STEPS = 22; // 10050 -> 13350 (roll out Pure-Pursuit at steps 18, 20, 22 right at A=(-205.8,-144.6)!)
const ENTRY_END = 10050;

const ENTRY_PREFIXES = [];
for (const bs of [9280, 9340, 9382]) {
  for (const be of [9850, 9910, 9969, 10030, 10100]) {
    ENTRY_PREFIXES.push({ bs, be });
  }
}

// Clean 1000Hz PWM macro-actions: [steerDuty, downBool]
const ACTIONS = [
  { name: "W",    steer:  0.00, down: false }, // 0
  { name: "WD08", steer:  0.08, down: false }, // 1 (~1.1° R)
  { name: "WD18", steer:  0.18, down: false }, // 2 (~2.1° R)
  { name: "WD40", steer:  0.40, down: false }, // 3
  { name: "WD70", steer:  0.70, down: false }, // 4
  { name: "WD",   steer:  1.00, down: false }, // 5
  { name: "WA50", steer: -0.50, down: false }, // 6
  { name: "WA",   steer: -1.00, down: false }, // 7
  { name: "SD",   steer:  1.00, down: true  }, // 8
  { name: "SD50", steer:  0.50, down: true  }, // 9
];

// Exact road centerline sampled from verified S3 trajectories (CP1 -> Bank -> Exit -> B -> CP2 -> Lip)
const ARC_PTS = [
  [-177.8, -2.6], [-216.3, -12.5], [-235.1, -31.0], [-245.3, -54.8],
  [-243.1, -81.9], [-231.3, -108.7], [-213.9, -126.5], [-195.0, -141.0],
  [-156.5, -140.0], [-126.6, -122.7], [-108.9, -97.6], [-100.5, -82.0], [-100.5, -25.0]
];

function arcProgress(x, z) {
  let bestDist = 1e9, bestS = 0, cum = 0;
  for (let i = 0; i < ARC_PTS.length - 1; i++) {
    const [x0, z0] = ARC_PTS[i], [x1, z1] = ARC_PTS[i + 1];
    const dx = x1 - x0, dz = z1 - z0;
    const len2 = dx * dx + dz * dz;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (z - z0) * dz) / len2));
    const px = x0 + t * dx, pz = z0 + t * dz;
    const d = Math.hypot(x - px, z - pz);
    const len = Math.sqrt(len2);
    if (d < bestDist) { bestDist = d; bestS = cum + t * len; }
    cum += len;
  }
  return { s: bestS, latErr: bestDist };
}

function replayActions(sim, carId, baseSnap, toggles, item, rec = null) {
  sim.restore(baseSnap);
  const { pIdx, seq } = item;
  const { bs, be } = ENTRY_PREFIXES[pIdx];
  let accS = 0, minY = 999, prevX = -152, prevZ = -2.6;
  let lastState = null, cp1F = -1;

  // Replay exact seed up to bs, then SD brake bs..be, then WD up to ENTRY_END (10050)
  for (let f = START_FRAME; f < ENTRY_END; f++) {
    let c;
    if (f < bs) c = ReplayRecorder.getControlsAtFrame(toggles, f);
    else if (f < be) c = { up: false, down: true, left: false, right: true };
    else c = { up: true, down: false, left: false, right: true };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);
    if (s.position.y < minY) minY = s.position.y;
    if (cp1F < 0 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    prevX = s.position.x; prevZ = s.position.z;
    lastState = s;
  }

  for (let step = 0; step < seq.length; step++) {
    const a = ACTIONS[seq[step]];
    for (let k = 0; k < CHUNK_MS; k++) {
      const f = ENTRY_END + step * CHUNK_MS + k;
      accS += a.steer;
      let left = false, right = false;
      if (accS >= 0.5) { right = true; accS -= 1; }
      else if (accS <= -0.5) { left = true; accS += 1; }
      const c = { up: !a.down, down: a.down, left, right };
      const s = sim.step(carId, c, 1);
      if (rec) rec.recordFrame(c);
      if (s.position.y < minY) minY = s.position.y;
      if (cp1F < 0 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
      prevX = s.position.x; prevZ = s.position.z;
      lastState = s;
    }
  }
  return { lastState, minY, cp1F, prevX, prevZ, accS };
}

function rolloutPurePursuit(sim, carId, startFrame, startPos, kp, zSw, rec = null) {
  let px = startPos.x, pz = startPos.z, accS = 0, ppSteer = 0.5;
  let cp2F = -1, cp2V = 0, launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minY = 999, minZLeft = 999;

  for (let f = startFrame; f < 15850; f++) {
    accS += ppSteer;
    let left = false, right = false;
    if (accS >= 0.5) { right = true; accS -= 1; }
    else if (accS <= -0.5) { left = true; accS += 1; }
    const c = { up: true, down: false, left, right };
    const s = sim.step(carId, c, 1);
    if (rec) rec.recordFrame(c);

    const p = s.position;
    const vx = (p.x - px) * 1000, vz = (p.z - pz) * 1000;
    px = p.x; pz = p.z;
    if (p.y < minY) minY = p.y;
    if (p.x < -150 && p.z < minZLeft) minZLeft = p.z;

    if (cp2F < 0 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
    if (cp2F > 0 && launchF < 0 && p.z >= -25.0 && p.y >= 15.0) {
      launchF = f + 1; launchV = s.speedKmh; launchX = p.x; launchVx = vx;
      break;
    }
    if (p.y < 0.1 || s.speedKmh < 40) break;

    if (s.nextCheckpointIndex >= 3 && p.z > zSw) {
      ppSteer = 1.0;
    } else {
      let tx = -109.0, tz = -97.5;
      if (s.nextCheckpointIndex >= 3) { tx = -101.0; tz = -15.0; }
      else if (p.x > -119 && p.z > -113.5) { tx = -101.0; tz = -76.0; }
      const dx = tx - p.x, dz = tz - p.z;
      const err = Math.atan2(vx * dz - vz * dx, vx * dx + vz * dz);
      ppSteer = Math.max(-1, Math.min(1, kp * err));
    }
  }

  let effCP2 = 99999, projX = 0;
  if (launchF > 0 && minY >= 0.22 && launchV >= 245.0) {
    projX = launchX + 3.5 * launchVx;
    const aimPen = Math.max(0, projX - (-155.5)) * 11.5 + Math.max(0, (-161.5) - projX) * 6.0;
    effCP2 = (launchF - 821) + (266.5 - launchV) * 11.5 + aimPen;
  }
  return { effCP2, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY };
}

if (process.env.MP_WORKER === "1") {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim.resetCar(carId);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  process.on("message", (msg) => {
    if (msg.type === "expand") {
      const out = [];
      for (const item of msg.seqs) {
        const { lastState, minY, cp1F } = replayActions(sim, carId, baseSnap, toggles, item);
        if (!lastState || minY < 0.22 || lastState.speedKmh < 140) continue;
        const p = lastState.position;
        const fEnd = ENTRY_END + item.seq.length * CHUNK_MS;
        if (fEnd >= 10200 && p.y < 9.5) continue;
        if (p.x < -253 || p.z < -149) continue;
        const { s, latErr } = arcProgress(p.x, p.z);
        if (latErr > 26) continue;
        // Favor shortest-arc progress + moderate speed
        const score = s + lastState.speedKmh * 0.14 - latErr * 0.25;
        out.push({ item, score, s, v: lastState.speedKmh, x: p.x, z: p.z, y: p.y, cp1F });
      }
      process.send({ type: "expanded", out });
    } else if (msg.type === "rollout") {
      const out = [];
      for (const item of msg.seqs) {
        const { lastState, minY, cp1F } = replayActions(sim, carId, baseSnap, toggles, item);
        if (!lastState || minY < 0.22) continue;
        const snapEnd = sim.snapshot();
        const startF = ENTRY_END + item.seq.length * CHUNK_MS;
        let best = null;
        for (const kp of [2.2, 2.8, 3.6]) {
          for (const zSw of [-85, -72, -60]) {
            sim.restore(snapEnd);
            const r = rolloutPurePursuit(sim, carId, startF, lastState.position, kp, zSw);
            if (r.launchF > 0 && (!best || r.effCP2 < best.effCP2)) {
              best = { ...r, kp, zSw, item, cp1F, exitV: lastState.speedKmh, exitZ: lastState.position.z };
            }
          }
        }
        if (best) out.push(best);
      }
      process.send({ type: "rolled", out });
    } else if (msg.type === "stop") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const car0 = sim0.createCar(sim0.loadTrackFile(TRACK_PATH));
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim0.snapshot();

  const workers = [];
  await Promise.all(Array.from({ length: N_PROCS }, () => new Promise((resolve) => {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, MP_WORKER: "1" } });
    w.once("message", (m) => { if (m.type === "ready") resolve(); });
    workers.push(w);
  })));

  console.log(`=== S3 GLOBAL BEAM SEARCH (12 entry prefixes, K=${BEAM_W}, ${N_STEPS}x${CHUNK_MS}ms) + PURE-PURSUIT ROLLOUT (${N_PROCS} procs) ===`);
  const t0 = Date.now();
  let beam = ENTRY_PREFIXES.map((_, pIdx) => ({ pIdx, seq: [] }));
  const rolloutPool = [];

  for (let step = 0; step < N_STEPS; step++) {
    const fNow = ENTRY_END + step * CHUNK_MS;
    const allowedActs = fNow < 12600 ? [0, 3, 4, 5, 6, 8] : [0, 1, 2, 3, 4, 5, 6];
    const cands = [];
    for (const item of beam) {
      for (const a of allowedActs) cands.push({ pIdx: item.pIdx, seq: [...item.seq, a] });
    }

    const batches = Array.from({ length: N_PROCS }, () => []);
    cands.forEach((c, i) => batches[i % N_PROCS].push(c));

    const results = [];
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      if (batches[wi].length === 0) return resolve();
      w.once("message", (m) => { results.push(...m.out); resolve(); });
      w.send({ type: "expand", seqs: batches[wi] });
    })));

    results.sort((a, b) => b.score - a.score);
    const nextBeam = [];
    const seen = new Set();
    for (const r of results) {
      const key = `${Math.round(r.x / 3)}_${Math.round(r.z / 3)}_${Math.round(r.v / 18)}`;
      if (!seen.has(key)) {
        seen.add(key);
        nextBeam.push(r.item);
        if (nextBeam.length >= BEAM_W) break;
      }
    }
    beam = nextBeam;
    if (step === 17 || step === 19 || step === 21) rolloutPool.push(...beam);
    const top = results[0];
    if (step % 4 === 3 || step === N_STEPS - 1) {
      console.log(`[step ${step + 1}/${N_STEPS} f=${fNow + CHUNK_MS} | ${((Date.now()-t0)/1000).toFixed(1)}s] cands=${cands.length} valid=${results.length} kept=${beam.length} | top: s=${top?.s.toFixed(1)} v=${top?.v.toFixed(1)} pos=(${top?.x.toFixed(1)},${top?.z.toFixed(1)})`);
    }
    if (beam.length === 0) break;
  }

  console.log(`\n=== ROLLING OUT PURE-PURSUIT + JUMP-2 AIM ON ${rolloutPool.length} EXIT-A SURVIVORS ===`);
  const rBatches = Array.from({ length: N_PROCS }, () => []);
  rolloutPool.forEach((s, i) => rBatches[i % N_PROCS].push(s));
  const rolled = [];
  await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
    if (rBatches[wi].length === 0) return resolve();
    w.once("message", (m) => { rolled.push(...m.out); resolve(); });
    w.send({ type: "rollout", seqs: rBatches[wi] });
  })));

  rolled.sort((a, b) => a.effCP2 - b.effCP2);
  console.log(`TOTAL VALID JUMP-2 LAUNCHES: ${rolled.length}/${beam.length} (in ${((Date.now()-t0)/1000).toFixed(1)}s)`);

  for (let i = 0; i < Math.min(8, rolled.length); i++) {
    const r = rolled[i];
    const p = ENTRY_PREFIXES[r.item.pIdx];
    console.log(`  #${i+1}: effCP2=${r.effCP2.toFixed(1)} | brk=${p.bs}..${p.be} CP1=${(r.cp1F/1000).toFixed(3)}s CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} exitV=${r.exitV.toFixed(1)} kp=${r.kp} zSw=${r.zSw}`);
    if (i < 3) {
      const rec = new ReplayRecorder();
      sim0.resetCar(car0);
      for (let f = 0; f < START_FRAME; f++) {
        const c = ReplayRecorder.getControlsAtFrame(toggles, f);
        sim0.step(car0, c, 1); rec.recordFrame(c);
      }
      const { lastState } = replayActions(sim0, car0, baseSnap, toggles, r.item, rec);
      rolloutPurePursuit(sim0, car0, ENTRY_END + r.item.seq.length * CHUNK_MS, lastState.position, r.kp, r.zSw, rec);
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `beam_top${i+1}_eff${Math.round(r.effCP2)}_cp2_${(r.cp2F/1000).toFixed(3)}s.replay`), str);
      if (i === 0) fs.writeFileSync(path.join(OUT_DIR, "best_beam_pp.replay"), str);
    }
  }

  for (const w of workers) w.send({ type: "stop" });
}

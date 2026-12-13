import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/mp_s3_uturn_target.mjs <seedReplay> <startF> <nProcs> <seconds> [outTag]
// Stage A of Divide-and-Conquer Sector 3:
// Optimizes ONLY the banked U-turn (f=startF -> crossing x=-205.8 on U-turn exit)
// to arrive parallel to the left wall (z ~ -144.7) at >= 221 km/h with zero wall slam,
// ready for Stage B (1000Hz zero-brake Sigma-Delta PWM sweep straight through CP2 -> Jump-2!).
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/mp_s3_effcp2/mini_9436_wall_aim/best_effcp2.replay");
const OPENER_PATH = process.env.OPENER_PATH || SEED_PATH;
const START_FRAME = Number(process.argv[3] || 8400);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 120);
const OUT_TAG = process.argv[6] || "uturn_target";
const OUT_DIR = path.join(REPO, "runs/s3_uturn_target", OUT_TAG);
const MAX_F = 14300;
const TARGET_X = -175.0;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8, 4, 6];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractUturnSegs(sim, carId, seedT, openerT, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedT, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.nextCheckpointIndex >= 2 && s.position.z < -120 && s.position.x >= TARGET_X) {
      if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
      break;
    }
  }
  const lastArc = segs.length > 0 ? segs[segs.length - 1].dEnd : arc;
  segs.push({ dEnd: lastArc + 120, mask: 3 });

  sim.resetCar(carId);
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  return { segs, startPos: { x: px, y: py, z: pz }, baseSnap: sim.snapshot() };
}

function evalUturn(sim, carId, baseSnap, startPos, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, crossF = -1, crossV = 0, crossZ = 0, crossVz = 0, crossVx = 0, minY = 999, minZLeft = 0;

  for (let f = startF; f < MAX_F; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_F);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    const vx = (x - px) * 1000, vz = (z - pz) * 1000;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp1F > 0 && x >= -215 && x <= -175 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp1F > 0 && z < -120 && y < 12.2 && x >= TARGET_X && vx > 35) {
      crossF = f + 1;
      crossV = s.speedKmh;
      crossZ = z;
      crossVx = vx;
      crossVz = vz;
      break;
    }
  }

  let score = 99999;
  if (crossF > 0 && minY >= 0.22 && crossV >= 205.0 && crossVz >= 2.0 && crossVz <= 22.0) {
    // Constrained Stage A: sweet-spot speed 222-232 km/h (penalize >234 so it can make the 90-deg right turn into CP2!),
    // hugged left wall (minZLeft <= -143.5), and ALREADY curving right (crossVz in [+2..+22] m/s)!
    const vCap = Math.min(232.0, crossV);
    const overVPen = Math.max(0, crossV - 234.0) * 35.0;
    const wallPen = Math.max(0, minZLeft - (-143.8)) * 30.0;
    const vzPen = Math.max(0, 6.0 - crossVz) * 12.0;
    score = crossF - (vCap - 220.0) * 18.0 + overVPen + wallPen + vzPen;
  }
  return { cp1F, crossF, crossV, crossZ, crossVx, crossVz, minZLeft, minY, score };
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function crossover(a, b, rng) {
  const dSplit = 30 + rng() * 240;
  const out = [];
  for (const s of a) {
    if (s.dEnd < dSplit) out.push({ ...s });
    else { out.push({ dEnd: dSplit, mask: s.mask }); break; }
  }
  for (const s of b) if (s.dEnd > dSplit + 0.2) out.push({ ...s });
  if (out.length < 2) return a.map(s => ({ ...s }));
  const clean = [];
  for (const s of out) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

function mutate(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.34 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 8.0 : 0.75);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 420.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.54 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 6.0 : 0.65);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        for (let k = idx; k < segs.length - 1; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.70 && segs.length < 60) {
      const longIdxs = [];
      for (let i = 0; i < segs.length - 1; i++) {
        const prevD = i === 0 ? 0 : segs[i - 1].dEnd;
        if (segs[i].dEnd - prevD > 5.0) longIdxs.push(i);
      }
      if (longIdxs.length > 0) {
        const idx = longIdxs[Math.floor(rng() * longIdxs.length)];
        const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
        const len = segs[idx].dEnd - prevD;
        const tapLen = Math.min(len * 0.4, 0.5 + rng() * 4.0);
        const tapStart = prevD + rng() * (len - tapLen - 0.4) + 0.2;
        const origMask = segs[idx].mask;
        const tapMask = origMask === 1 ? (rng() < 0.7 ? 3 : 9) : 1;
        segs.splice(idx, 1,
          { dEnd: tapStart, mask: origMask },
          { dEnd: tapStart + tapLen, mask: tapMask },
          { dEnd: segs[idx].dEnd, mask: origMask }
        );
      }
    } else if (r < 0.84) {
      const slowIdxs = [];
      for (let i = 0; i < segs.length - 1; i++) if ((segs[i].mask & 4) || !(segs[i].mask & 1)) slowIdxs.push(i);
      if (slowIdxs.length > 0) {
        const idx = slowIdxs[Math.floor(rng() * slowIdxs.length)];
        if (rng() < 0.55) segs[idx].mask = (segs[idx].mask & ~4) | 1;
        else {
          const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
          const shrink = Math.min((segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), 5.0);
          if (shrink > 0.1) for (let k = idx; k < segs.length - 1; k++) segs[k].dEnd -= shrink;
        }
      } else {
        const idx = Math.floor(rng() * (segs.length - 1));
        segs[idx].mask = [1, 3, 9, 5][Math.floor(rng() * 4)];
      }
    } else if (r < 0.94) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 120, 420);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (process.env.UT_WORKER === "1") {
  process.on("error", () => {});
  const wid = Number(process.env.UT_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractUturnSegs(sim, carId, seedT, openerT, START_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [seedSegs];
  let bestScore = 99999;
  let running = true;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
    else if (msg.type === "stop") { running = false; process.exit(0); }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (running && Date.now() < endTime) {
    let cand;
    if (pool.length >= 2 && rng() < 0.22) {
      cand = mutate(crossover(pool[Math.floor(rng() * pool.length)], pool[Math.floor(rng() * pool.length)], rng), "micro", rng);
    } else {
      cand = mutate(pool[Math.floor(rng() * pool.length)], rng() < 0.5 ? "macro" : "micro", rng);
    }
    const res = evalUturn(sim, carId, baseSnap, startPos, START_FRAME, cand);
    evals++;
    if (res.crossF > 0 && res.minY >= 0.22) {
      hits++;
      if (res.score < bestScore + 60 || res.crossV > 222.0) {
        try { process.send({ type: "hit", segs: cand, res }); } catch {}
      }
    }
    if (evals % 50 === 0) {
      try { process.send({ type: "hb", evals: 50, hits }); } catch {}
      hits = 0;
      await new Promise(r => setImmediate(r));
    }
  }
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const car0 = sim0.createCar(sim0.loadTrackFile(TRACK_PATH));
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractUturnSegs(sim0, car0, seedT, openerT, START_FRAME);
  const baseRes = evalUturn(sim0, car0, baseSnap, startPos, START_FRAME, seedSegs);

  console.log(`=== Stage-A U-Turn Wall-Hug Exit Optimizer (${N_PROCS} procs) | f=${START_FRAME} -> x=${TARGET_X} | ${DURATION_SEC}s ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | Base: CP1=${(baseRes.cp1F/1000).toFixed(3)}s cross=${(baseRes.crossF/1000).toFixed(3)}s@${baseRes.crossV.toFixed(1)} z=${baseRes.crossZ.toFixed(1)} vz=${baseRes.crossVz.toFixed(1)} score=${baseRes.score.toFixed(1)}`);

  let bestScore = baseRes.score;
  let poolEntries = [{ segs: seedSegs, res: baseRes }];

  function saveReplay(segs, fname) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalUturn(sim0, car0, baseSnap, startPos, START_FRAME, segs, rec);
    // Append 3500ms of smooth 40% WD micro-steering so Stage B starts already curving toward CP2!
    for (let f = 0; f < 3500; f++) rec.recordFrame({ up: true, down: false, left: false, right: (f % 5) < 2, reset: false });
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, "best_uturn.replay"), str);
  }

  function rebuildPool() {
    const valid = poolEntries.filter(e => e.res.crossF > 0);
    if (!valid.length) return;
    const byScore = [...valid].sort((a, b) => a.res.score - b.res.score).slice(0, 10);
    const byV = [...valid].sort((a, b) => b.res.crossV - a.res.crossV).slice(0, 5);
    const byT = [...valid].sort((a, b) => a.res.crossF - b.res.crossF).slice(0, 5);
    const seen = new Set();
    const next = [];
    for (const e of [...byScore, ...byV, ...byT]) {
      const key = `${Math.round(e.res.score)}_${Math.round(e.res.crossV*10)}_${Math.round(e.res.crossZ*10)}`;
      if (!seen.has(key)) { seen.add(key); next.push(e); }
    }
    poolEntries = next.slice(0, 20);
  }

  const workers = [];
  let totalEvals = 0, totalHits = 0;
  const t0 = Date.now();
  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, UT_WORKER: "1", UT_WID: String(i + 1) } });
    w.on("error", () => {});
    w.on("message", (msg) => {
      if (msg.type === "hb") { totalEvals += msg.evals; totalHits += msg.hits; }
      else if (msg.type === "hit") {
        poolEntries.push({ segs: msg.segs, res: msg.res });
        if (msg.res.score < bestScore - 1.0) {
          bestScore = msg.res.score;
          const dt = ((Date.now() - t0) / 1000).toFixed(1);
          const r = msg.res;
          console.log(`🔥🎯 [${dt}s | ${totalEvals} evals] NEW U-TURN score=${bestScore.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s | cross=${(r.crossF/1000).toFixed(3)}s@${r.crossV.toFixed(1)} km/h | z=${r.crossZ.toFixed(2)} vz=${r.crossVz.toFixed(1)} | segs=${msg.segs.length}`);
          saveReplay(msg.segs, `ut_${Math.round(bestScore)}_${(r.crossF/1000).toFixed(3)}s_v${r.crossV.toFixed(1)}.replay`);
        }
        if (poolEntries.length > 60) rebuildPool();
      }
    });
    workers.push(w);
  }

  const timer = setInterval(() => {
    rebuildPool();
    const pool = poolEntries.map(e => e.segs);
    for (const w of workers) { try { w.send({ type: "sync", pool, bestScore }); } catch {} }
    const dt = (Date.now() - t0) / 1000;
    const maxV = Math.max(...poolEntries.map(e => e.res.crossV));
    const minT = Math.min(...poolEntries.map(e => e.res.crossF > 0 ? e.res.crossF : 99999));
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals/Math.max(1,dt)).toFixed(0)}/s] evals=${totalEvals} hits=${totalHits} (${(100*totalHits/Math.max(1,totalEvals)).toFixed(1)}%) | bestScore=${bestScore.toFixed(1)} | maxV=${maxV.toFixed(1)} | minT=${(minT/1000).toFixed(3)}s`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`STAGE-A U-TURN DONE in ${dt.toFixed(1)}s | bestScore=${bestScore.toFixed(1)}`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

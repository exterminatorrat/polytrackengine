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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const START_FRAME = Number(process.argv[3] || 0);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 240);
const OUT_DIR = path.join(REPO, "runs/mp_s1s2_local");

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function extractS1S2Segs(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  if (startF === 0) {
    const s0 = sim.step(carId, { up: false, right: false, down: false, left: false, reset: false }, 1);
    px = s0.position.x; py = s0.position.y; pz = s0.position.z;
    sim.restore(baseSnap);
  }
  const startPos = { x: px, y: py, z: pz };
  let arc = 0, curM = -1;
  const segs = [];
  for (let f = startF; f < 9700; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curM) { if (curM !== -1) segs.push({ dEnd: arc, mask: curM }); curM = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.nextCheckpointIndex >= 2) { segs.push({ dEnd: arc + 100, mask: curM }); break; }
  }
  return { segs, startPos, baseSnap };
}

function evalS1S2(sim, carId, baseSnap, startPos, startF, segs, cutoffF = 9550, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp0F = -1, cp0V = 0, cp1F = -1, cp1V = 0, minY = 999, v5500 = 0;
  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 62.0) break;
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }
  // Effective CP1 score: lower is better (1 km/h at CP1 ~= 1.2 ms)
  const effCp1 = cp1F > 0 ? cp1F - (cp1V - 345.0) * 1.2 : 99999;
  return { cp0F, cp0V, cp1F, cp1V, minY, v5500, effCp1 };
}

function mutateS1S2(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.42 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 4.5 : 0.6);
      const lo = idx === 0 ? 0.2 : segs[idx - 1].dEnd + 0.05;
      const hi = idx === segs.length - 2 ? 700.0 : segs[idx + 1].dEnd - 0.05;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.66 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 3.5 : 0.45);
      const lo = idx === 0 ? 0.2 : segs[idx - 1].dEnd + 0.05;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.4 ? segs.length - 1 : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 5));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.80) {
      // Smooth chatter: delete a short segment or merge it into neighbor
      const idx = Math.floor(rng() * (segs.length - 1));
      if (segs.length > 8 && rng() < 0.55) {
        segs.splice(idx, 1);
      } else {
        segs[idx].mask = [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)];
      }
    } else if (r < 0.92 && segs.length < 130) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 0.6) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9][Math.floor(rng() * 3)] });
      }
    } else if (segs.length > 8) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.1;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.05) segs[i].dEnd = prev + 0.05;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 700);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (process.env.MP_S1S2_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS1S2Segs(sim, carId, toggles, START_FRAME);
  const initRes = evalS1S2(sim, carId, baseSnap, startPos, START_FRAME, seedSegs, 9600);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [seedSegs];
  let bestCp1 = initRes.cp1F > 0 ? initRes.cp1F : 9550;
  let bestEff = initRes.effCp1;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestCp1 = msg.bestCp1; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateS1S2(parent, rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalS1S2(sim, carId, baseSnap, startPos, START_FRAME, cand, bestCp1 + 60);
    evals++;
    if (res.cp1F > 0 && res.minY >= 0.22) {
      hits++;
      if (res.cp1F < bestCp1 || res.effCp1 < bestEff + 12 || res.v5500 > 180) {
        process.send({ type: "hit", segs: cand, res });
      }
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, hits });
      hits = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS1S2Segs(sim0, car0, toggles, START_FRAME);
  const initRes = evalS1S2(sim0, car0, baseSnap, startPos, START_FRAME, seedSegs, 9600);

  console.log(`MP S1+S2 Local Shredder (${N_PROCS} OS processes) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${seedSegs.length} segs`);
  console.log(`  Baseline: CP1=${(initRes.cp1F/1000).toFixed(3)}s @ ${initRes.cp1V.toFixed(1)} | CP0=${(initRes.cp0F/1000).toFixed(3)}s @ ${initRes.cp0V.toFixed(1)} | v5500=${initRes.v5500.toFixed(1)}`);

  let bestCp1 = initRes.cp1F, bestEff = initRes.effCp1, bestV5500 = initRes.v5500;
  let pool = [{ segs: seedSegs, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();

  function saveBest(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalS1S2(sim0, car0, baseSnap, startPos, START_FRAME, segs, 9600, rec);
    if (v.cp1F > 0 && v.minY >= 0.22) {
      const w = { up: true, right: false, down: false, left: false, reset: false };
      for (let f = 0; f < 300; f++) { sim0.step(car0, w, 1); rec.recordFrame(w); }
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `cp1_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_cp1.replay"), str);
    }
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestCp1, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_S1S2_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) | bestCP1=${(bestCp1/1000).toFixed(3)}s | maxV5500=${bestV5500.toFixed(1)}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.v5500 > bestV5500) bestV5500 = r.v5500;
        if (r.cp1F < bestCp1) {
          bestCp1 = r.cp1F; improved = true;
          console.log(`🏆🏆🏆 NEW CP1 PB: ${(r.cp1F/1000).toFixed(3)}s @ ${r.cp1V.toFixed(1)} | CP0=${(r.cp0F/1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | v5500=${r.v5500.toFixed(1)} | segs=${msg.segs.length}`);
          saveBest(msg.segs, `${(r.cp1F/1000).toFixed(3)}s`);
        }
        if (r.effCp1 < bestEff) {
          bestEff = r.effCp1; improved = true;
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => a.res.effCp1 - b.res.effCp1);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalHits % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestCP1=${(bestCp1/1000).toFixed(3)}s | maxV5500=${bestV5500.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = path.join(REPO, "runs/m4_early_drop/drop_cp1_9.461s.replay");
const START_FRAME = 4200; // right over the crest -> full 1ms arc-length freedom on early ramp-drop AND wall-kissing chicane!
const MAX_FRAME = 9600;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractArcSegs(sim, carId, toggles) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < START_FRAME; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = START_FRAME; f < MAX_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 2) { segs.push({ dEnd: arc + 100, mask: curMask }); break; }
  }
  return { segs, startPos, baseSnap };
}

function evalS12(sim, carId, baseSnap, startPos, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, cp1V = 0, cp1Z = 0, minY = 999, landF = 9999, v5500 = 0;
  for (let f = START_FRAME; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    const wc = s.wheelContact ? s.wheelContact.filter(Boolean).length : 0;
    if (x < 142 && wc === 4 && landF === 9999) landF = f + 1;
    if (f === 5500) v5500 = s.speedKmh;
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; cp1Z = z; break; }
  }
  return { cp1F, cp1V, cp1Z, minY, landF, v5500 };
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

function mutateSegs(inSegs, rng, mode) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  const maxDd = mode === "macro" ? 7.0 : 1.0;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.48 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 500.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.65 && segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.72 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (segs.length < 130) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.2) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)] });
      }
    }
  }
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, seedToggles, initSegs, startPos, baseCp1, durationSec } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(0x9400 ^ (wid * 104729));

  let pool = [{ segs: initSegs, cp1F: baseCp1 }];
  let bestCp1 = baseCp1;
  parentPort.on("message", (msg) => { if (msg.type === "sync") { pool = msg.pool; bestCp1 = msg.bestCp1; } });

  const tEnd = performance.now() + durationSec * 1000;
  let evals = 0, hits = 0;
  while (performance.now() < tEnd) {
    const p = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.60 ? "macro" : "fine";
    const cand = mutateSegs(p.segs, rng, mode);
    const res = evalS12(sim, carId, baseSnap, startPos, cand, bestCp1 + 60);
    evals++;
    if (res.cp1F > 0) {
      hits++;
      if (res.cp1F < bestCp1) {
        bestCp1 = res.cp1F;
        parentPort.postMessage({ type: "pb", segs: cand, res });
      } else if (res.cp1F <= bestCp1 + 30 && (res.landF < 5440 || res.v5500 > 177)) {
        parentPort.postMessage({ type: "diverse", segs: cand, res });
      }
    }
    if (evals % 250 === 0) { parentPort.postMessage({ type: "stats", evals: 250, hits }); hits = 0; }
  }
  parentPort.postMessage({ type: "done" });
} else {
  const N_WORKERS = Number(process.argv[2] || 6);
  const DURATION_SEC = Number(process.argv[3] || 300);
  const OUT_DIR = path.join(REPO, "runs/tas_s12_sub940");
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const { segs: initSegs, startPos, baseSnap } = extractArcSegs(sim0, car0, seedToggles);
  const chk = evalS12(sim0, car0, baseSnap, startPos, initSegs, MAX_FRAME);
  console.log(`TAS S12 Sub-9.40s Shredder from f=${START_FRAME} (${initSegs.length} segs). Baseline: CP1=${(chk.cp1F/1000).toFixed(3)}s@${chk.cp1V.toFixed(1)} (land=${chk.landF}ms, v5500=${chk.v5500.toFixed(1)})`);

  let bestCp1 = chk.cp1F, pool = [{ segs: initSegs, cp1F: bestCp1 }];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();
  const workers = [];

  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { wid: i + 1, seedToggles, initSegs, startPos, baseCp1: bestCp1, durationSec: DURATION_SEC } });
    w.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 1500 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) bestCP1=${(bestCp1/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.cp1F < bestCp1) {
          bestCp1 = msg.res.cp1F;
          pool.unshift({ segs: msg.segs, cp1F: msg.res.cp1F });
          pool.sort((a, b) => a.cp1F - b.cp1F);
          if (pool.length > 10) pool.pop();
          for (const ow of workers) ow.postMessage({ type: "sync", pool, bestCp1 });
          const r = msg.res;
          console.log(`★★★ NEW TAS CP1: ${(r.cp1F/1000).toFixed(3)}s @ ${r.cp1V.toFixed(1)} km/h | land=${r.landF}ms | v5500=${r.v5500.toFixed(1)} | segs=${msg.segs.length}`);
          const rec = new ReplayRecorder();
          for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
          const vr = evalS12(sim0, car0, baseSnap, startPos, msg.segs, MAX_FRAME, rec);
          if (vr.cp1F > 0) {
            const name = `tas_cp1_${(vr.cp1F/1000).toFixed(3)}s.replay`;
            fs.writeFileSync(path.join(OUT_DIR, name), rec.serialize() + "\n");
            console.log(`  💾 Saved runs/tas_s12_sub940/${name}`);
          }
        }
      } else if (msg.type === "diverse") {
        pool.push({ segs: msg.segs, cp1F: msg.res.cp1F });
        if (pool.length > 12) pool.splice(5, 1);
        for (const ow of workers) ow.postMessage({ type: "sync", pool, bestCp1 });
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_WORKERS) { console.log(`Done! bestCP1=${(bestCp1/1000).toFixed(3)}s`); process.exit(0); }
      }
    });
    workers.push(w);
  }
}

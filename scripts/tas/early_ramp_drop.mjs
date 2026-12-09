import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = path.join(REPO, "runs/m4_laser_polish/laser_cp1_9.649s.replay");
const START_FRAME = 4200; // x=175.9, y=56.1, z=-5.6, v=184.7 km/h (matches TAS!)
const AUTO_X = 85.0;      // full freedom across x=176 -> 85 (crest + early 4-wheel ramp landing!), then closed-loop chicane!
const MAX_FRAME = 9750;

const MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8]; // W, WD, WA, WS, WSD, WSA, NONE, D, A
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }
function aimCtrl(s, tx, tz, db = 0.015) {
  const px = s.position.x, pz = s.position.z, q = s.quaternion;
  const fx = 2 * (q.x * q.z + q.w * q.y), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const dx = tx - px, dz = tz - pz;
  const err = Math.atan2(fz * dx - fx * dz, fx * dx + fz * dz);
  return { up: true, right: err < -db, left: err > db, down: false, reset: false };
}
function closedLoopChicane(s) {
  const px = s.position.x;
  const [tx, tz] = px > 26 ? [18, -2.5] : (px > -35 ? [-65, -20] : [-190, 2]);
  return aimCtrl(s, tx, tz, 0.02);
}

function evalDrop(sim, carId, baseSnap, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, lastX = 175.9, lastS = null;
  let cp1F = -1, cp1V = 0, v5500 = 0, wc5500 = 0, tAt100 = 9999, vAt100 = 0, landF = 9999;

  for (let f = START_FRAME; f < cutoffF; f++) {
    let c;
    if (lastX > AUTO_X) {
      while (si < segs.length - 1 && lastX <= segs[si].xEnd) si++;
      c = maskToCtrl(segs[si].mask);
    } else {
      c = closedLoopChicane(lastS);
    }
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    lastS = s;
    const x = s.position.x, y = s.position.y, z = s.position.z;
    lastX = x;
    if (y < 0.25 || Math.abs(z) > 85) break;
    if (x < 175 && x > 35 && (z < -10.5 || z > 8.5)) break;
    const wc = s.wheelContact ? s.wheelContact.filter(Boolean).length : 0;
    if (x < 142 && wc === 4 && landF === 9999) landF = f + 1;
    if (f === 5500) { v5500 = s.speedKmh; wc5500 = wc; }
    if (x <= 100 && tAt100 === 9999) { tAt100 = f + 1; vAt100 = s.speedKmh; }
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }
  let score = 0;
  if (cp1F > 0) score = 500000 + (10500 - cp1F) * 80 + v5500 * 5;
  else {
    score = (176 - lastX) * 20;
    if (landF < 5600) score += (5600 - landF) * 40;
    if (v5500 > 175) score += (v5500 - 175) * 300;
    if (tAt100 < 6500) score += (6500 - tAt100) * 50 + vAt100 * 30;
  }
  return { score, cp1F, cp1V, v5500, wc5500, landF, tAt100, vAt100 };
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

function randomDropSegs(rng) {
  const xs = [
    160 + rng() * 14,
    146 + rng() * 14,
    132 + rng() * 14,
    116 + rng() * 16,
    98 + rng() * 18,
  ];
  for (let i = 1; i < xs.length; i++) if (xs[i] >= xs[i - 1] - 1.5) xs[i] = xs[i - 1] - 1.5;
  return [
    { xEnd: xs[0], mask: MASKS[Math.floor(rng() * MASKS.length)] },
    { xEnd: xs[1], mask: MASKS[Math.floor(rng() * MASKS.length)] },
    { xEnd: xs[2], mask: MASKS[Math.floor(rng() * MASKS.length)] },
    { xEnd: xs[3], mask: MASKS[Math.floor(rng() * 6)] },
    { xEnd: xs[4], mask: [1, 3, 9, 5][Math.floor(rng() * 4)] },
    { xEnd: AUTO_X - 5, mask: 1 },
  ];
}

function mutateSegs(inSegs, rng, sigma) {
  const out = inSegs.map(s => ({ ...s }));
  const nOps = 1 + Math.floor(rng() * 2);
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.55) {
      const idx = Math.floor(rng() * (out.length - 1));
      out[idx].xEnd += (rng() * 2 - 1) * sigma;
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (out.length - 1));
      out[idx].mask = MASKS[Math.floor(rng() * MASKS.length)];
    } else if (out.length < 14) {
      const idx = Math.floor(rng() * (out.length - 1));
      const prevX = idx === 0 ? 175.5 : out[idx - 1].xEnd;
      if (prevX - out[idx].xEnd > 2.0) {
        out.splice(idx, 0, { xEnd: (prevX + out[idx].xEnd) / 2, mask: MASKS[Math.floor(rng() * MASKS.length)] });
      }
    }
  }
  for (let i = 0; i < out.length - 1; i++) {
    const hi = i === 0 ? 175.5 : out[i - 1].xEnd - 0.3;
    const lo = AUTO_X + (out.length - 1 - i) * 0.3;
    out[i].xEnd = Math.max(lo, Math.min(hi, out[i].xEnd));
  }
  out[out.length - 1].xEnd = AUTO_X - 5;
  return out;
}

if (!isMainThread) {
  const { wid, seedToggles } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(0xD70B95 ^ (wid * 7919));

  parentPort.on("message", (msg) => {
    if (msg.type === "p1") {
      const top = []; let bestCp1 = null;
      for (let i = 0; i < msg.count; i++) {
        const segs = randomDropSegs(rng);
        const res = evalDrop(sim, carId, baseSnap, segs, MAX_FRAME);
        if (res.cp1F > 0 && (!bestCp1 || res.cp1F < bestCp1.res.cp1F)) bestCp1 = { segs, res };
        if (top.length < 6 || res.score > top[top.length - 1].res.score) {
          top.push({ segs, res }); top.sort((a, b) => b.res.score - a.res.score); if (top.length > 6) top.pop();
        }
      }
      parentPort.postMessage({ top, bestCp1 });
    } else if (msg.type === "p2") {
      const { parents, count, sigma, cutoffF } = msg;
      let best = null, bestCp1 = null;
      for (let i = 0; i < count; i++) {
        const p = parents[Math.floor(rng() * parents.length)];
        const segs = mutateSegs(p.segs, rng, sigma);
        const res = evalDrop(sim, carId, baseSnap, segs, cutoffF);
        if (!best || res.score > best.res.score) best = { segs, res };
        if (res.cp1F > 0 && (!bestCp1 || res.cp1F < bestCp1.res.cp1F)) bestCp1 = { segs, res };
      }
      parentPort.postMessage({ best, bestCp1 });
    }
  });
  parentPort.postMessage({ ready: true });
} else {
  const N_WORKERS = Number(process.argv[2] || 10);
  const OUT_DIR = path.join(REPO, "runs/m4_early_drop");
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap0 = sim0.snapshot();

  console.log(`Starting 10-core Early 4-Wheel Ramp-Drop Discovery from f=${START_FRAME} of laser_cp1_9.649s...`);
  const workers = [];
  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { wid: i + 1, seedToggles } });
    await new Promise(r => w.once("message", r));
    workers.push(w);
  }

  const t0 = Date.now();
  const p1 = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "p1", count: 500 }); })));
  let pool = [], globalBest = null;
  for (const r of p1) {
    pool.push(...r.top);
    if (r.bestCp1 && (!globalBest || r.bestCp1.res.cp1F < globalBest.res.cp1F)) globalBest = r.bestCp1;
  }
  pool.sort((a, b) => b.res.score - a.res.score);
  pool = pool.slice(0, 14);
  console.log(`[Phase 1 done ${((Date.now()-t0)/1000).toFixed(1)}s] bestCP1=${globalBest ? (globalBest.res.cp1F/1000).toFixed(3)+"s" : "none"} | top: v5500=${pool[0].res.v5500.toFixed(1)} landF=${pool[0].res.landF} t100=${pool[0].res.tAt100}`);

  function saveBest(item) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
    const vr = evalDrop(sim0, car0, baseSnap0, item.segs, MAX_FRAME, rec);
    if (vr.cp1F > 0) {
      const name = `drop_cp1_${(vr.cp1F/1000).toFixed(3)}s.replay`;
      fs.writeFileSync(path.join(OUT_DIR, name), rec.serialize() + "\n");
      console.log(`  💾 Saved runs/m4_early_drop/${name} (verified cp1=${vr.cp1F}ms@${vr.cp1V.toFixed(1)}, land=${vr.landF}ms, v5500=${vr.v5500.toFixed(1)})`);
    }
  }
  if (globalBest && globalBest.res.cp1F < 9649) saveBest(globalBest);

  for (let round = 1; round <= 30; round++) {
    const sigma = round < 10 ? 5.0 : (round < 20 ? 2.0 : 0.6);
    const cutoffF = globalBest ? Math.min(MAX_FRAME, globalBest.res.cp1F + 100) : MAX_FRAME;
    const br = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "p2", parents: pool, count: 160, sigma, cutoffF }); })));
    let improved = false;
    for (const r of br) {
      if (r.best) pool.push(r.best);
      if (r.bestCp1) {
        pool.push(r.bestCp1);
        if (!globalBest || r.bestCp1.res.cp1F < globalBest.res.cp1F) { globalBest = r.bestCp1; improved = true; }
      }
    }
    pool.sort((a, b) => b.res.score - a.res.score);
    pool = pool.slice(0, 14);
    if (improved) {
      const g = globalBest.res;
      console.log(`[Round ${round}/30 | ${((Date.now()-t0)/1000).toFixed(1)}s] ★★★ NEW EARLY-DROP CP1: ${(g.cp1F/1000).toFixed(3)}s @ ${g.cp1V.toFixed(1)} km/h | land=${g.landF}ms | v5500=${g.v5500.toFixed(1)} (wc=${g.wc5500}) | t100=${g.tAt100}`);
      saveBest(globalBest);
    } else if (round % 5 === 0) {
      console.log(`[Round ${round}/30 | ${((Date.now()-t0)/1000).toFixed(1)}s] bestCP1=${globalBest ? (globalBest.res.cp1F/1000).toFixed(3)+"s" : "none"} | land=${pool[0].res.landF}ms v5500=${pool[0].res.v5500.toFixed(1)}`);
    }
  }
  for (const w of workers) await w.terminate();
  console.log("Done!");
}

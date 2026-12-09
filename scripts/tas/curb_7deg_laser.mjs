import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = path.join(REPO, "runs/m4_pb_22.334s.replay");
const START_FRAME = 1700; // x ~ 292, z ~ 16 -> closed-loop guide smoothly exits S-bend onto 7-deg laser line into right curb!
const AUTO_X = 112.0; // engage closed-loop ramp-center + chicane guide as soon as car drops onto the downhill ramp!
const MAX_FRAME = 9900;

const W = 1, WD = 3, WA = 9, D = 2, A = 8, NONE = 0, WS = 5;

function maskToCtrl(m) {
  return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false };
}

function aimCtrl(s, tx, tz, db = 0.015) {
  const px = s.position.x, pz = s.position.z, q = s.quaternion;
  const fx = 2 * (q.x * q.z + q.w * q.y);
  const fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const dx = tx - px, dz = tz - pz;
  const err = Math.atan2(fz * dx - fx * dz, fx * dx + fz * dz);
  return { up: true, right: err < -db, left: err > db, down: false, reset: false };
}

function closedLoopChicane(s) {
  const px = s.position.x;
  const [tx, tz] = px > 26 ? [18, -2.5] : (px > -35 ? [-65, -20] : [-190, 2]);
  return aimCtrl(s, tx, tz, 0.02);
}

// Closed-loop 7-deg laser guide from f=1700 -> (xImpact, zImpact) at 218+ km/h, then 6 spatial-X crest/ramp segments!
function evalLaserPlan(sim, carId, baseSnap, plan, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  const { zMid, xImpact, zImpact, segs } = plan;
  let si = 0, lastX = 292, lastS = null;
  let cp0Ms = null, cp0V = 0, cp1Ms = null, cp1V = 0;
  let rampW = 0, yAt138 = 99, vAt138 = 0, yAt110 = 99, tAt80 = null, minX = 999, fellOff = false;
  let lastY = 55.3, lastZ = 0, lastV = 0, stopReason = "timeout";

  for (let f = START_FRAME; f < cutoffF; f++) {
    let c;
    if (lastX > xImpact) {
      if (!lastS) c = { up: true, right: false, left: false, down: false, reset: false };
      else if (lastX > 246) c = aimCtrl(lastS, 246, zMid, 0.012);
      else c = aimCtrl(lastS, xImpact, zImpact, 0.010);
    } else if (lastX > AUTO_X) {
      while (si < segs.length - 1 && lastX <= segs[si].xEnd) si++;
      c = maskToCtrl(segs[si].mask);
    } else {
      c = closedLoopChicane(lastS);
    }
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    lastS = s;
    const x = s.position.x, y = s.position.y, z = s.position.z;
    lastX = x; lastY = y; lastZ = z; lastV = s.speedKmh;
    if (x < minX) minX = x;

    if (y < 0.25 || Math.abs(z) > 85) { fellOff = true; stopReason = "lowY"; break; }
    if (x < 240 && x > 35 && (z < -10.5 || z > 8.5)) { fellOff = true; stopReason = "zOut"; break; }
    if (x <= 138 && yAt138 === 99) { yAt138 = y; vAt138 = s.speedKmh; }
    if (x <= 110 && yAt110 === 99) yAt110 = y;
    if (x <= 80 && tAt80 === null) tAt80 = f + 1;
    if (x <= 155 && x >= 35 && s.wheelContact && s.wheelContact.filter(Boolean).length >= 2 && y < 53.5) rampW++;

    if (cp0Ms === null && s.nextCheckpointIndex >= 1) { cp0Ms = f + 1; cp0V = s.speedKmh; }
    if (cp1Ms === null && s.nextCheckpointIndex >= 2) { cp1Ms = f + 1; cp1V = s.speedKmh; stopReason = "CP1"; break; }
    if (f > 4250 && cp0Ms === null) { stopReason = "slowCP0"; break; }
    if (f > 4500 && s.speedKmh < 140) { stopReason = "slowV"; break; }
  }

  let score = 0;
  if (cp1Ms !== null && cp1Ms < 9820) {
    score = 500000 + (12000 - cp1Ms) * 60 + cp1V * 3;
  } else if (cp1Ms !== null) {
    score = 200000 + (12000 - cp1Ms) * 30 + Math.min(rampW, 1200) * 15;
  } else if (cp0Ms !== null && cp0Ms <= 4200 && cp0V >= 178) {
    score = 30000 + (4250 - cp0Ms) * 15 + cp0V * 50;
    if (yAt138 < 51.5) {
      score += (51.5 - yAt138) * 6000 + vAt138 * 80;
      if (tAt80 !== null) score += (8500 - tAt80) * 35;
    }
    if (yAt110 < 42.0) score += (42.0 - yAt110) * 4000;
    score += Math.min(rampW, 900) * 10;
    if (fellOff) score -= 5000;
  } else {
    score = (292 - minX) * 5;
    if (cp0Ms !== null) score += 2000 + cp0V * 15;
    if (fellOff) score -= 2000;
  }
  return { score, cp0Ms, cp0V, cp1Ms, cp1V, rampW, yAt138, vAt138, yAt110, tAt80, lastX, lastY, lastZ, lastV, stopReason };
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

function randomLaserPlan(rng) {
  const zMid = -1.0 + rng() * 3.5;         // z at x=246 (TAS is +1.05!)
  const xImpact = 191 + rng() * 16;        // right curb kiss x (TAS is ~196.7!)
  const zImpact = -6.2 + rng() * 1.5;      // right curb bevel/rail z (TAS is -5.11!)
  const xs = [
    xImpact - (4 + rng() * 16),
    168 + rng() * 14,
    150 + rng() * 16,
    130 + rng() * 18,
    90 + rng() * 36,
  ];
  for (let i = 1; i < xs.length; i++) if (xs[i] >= xs[i - 1] - 1.5) xs[i] = xs[i - 1] - 1.5;
  const pool = [W, WA, WD, A, D, NONE];
  return {
    zMid, xImpact, zImpact,
    segs: [
      { xEnd: xs[0], mask: pool[Math.floor(rng() * pool.length)] },
      { xEnd: xs[1], mask: pool[Math.floor(rng() * pool.length)] },
      { xEnd: xs[2], mask: pool[Math.floor(rng() * 5)] },
      { xEnd: xs[3], mask: [W, WA, WD][Math.floor(rng() * 3)] },
      { xEnd: xs[4], mask: [W, WA, WD][Math.floor(rng() * 3)] },
      { xEnd: AUTO_X - 5, mask: W },
    ]
  };
}

function mutateLaserPlan(p, rng, sigma) {
  const out = {
    zMid: Math.max(-2.5, Math.min(4.0, p.zMid + (rng() < 0.45 ? (rng() * 2 - 1) * sigma * 0.25 : 0))),
    xImpact: Math.max(185, Math.min(214, p.xImpact + (rng() < 0.45 ? (rng() * 2 - 1) * sigma : 0))),
    zImpact: Math.max(-6.8, Math.min(-4.2, p.zImpact + (rng() < 0.45 ? (rng() * 2 - 1) * sigma * 0.15 : 0))),
    segs: p.segs.map(s => ({ ...s })),
  };
  const nOps = 1 + Math.floor(rng() * 2);
  const pool = [W, WA, WD, A, D, NONE, WS];
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.55) {
      const idx = Math.floor(rng() * (out.segs.length - 1));
      out.segs[idx].xEnd += (rng() * 2 - 1) * sigma;
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (out.segs.length - 1));
      out.segs[idx].mask = rng() < 0.7 ? [W, WA, WD][Math.floor(rng() * 3)] : pool[Math.floor(rng() * pool.length)];
    } else if (out.segs.length < 16) {
      const idx = Math.floor(rng() * (out.segs.length - 1));
      const prevX = idx === 0 ? out.xImpact : out.segs[idx - 1].xEnd;
      if (prevX - out.segs[idx].xEnd > 2.5) {
        out.segs.splice(idx, 0, { xEnd: (prevX + out.segs[idx].xEnd) / 2, mask: pool[Math.floor(rng() * 6)] });
      }
    }
  }
  for (let i = 0; i < out.segs.length - 1; i++) {
    const hi = i === 0 ? out.xImpact - 0.5 : out.segs[i - 1].xEnd - 0.5;
    const lo = AUTO_X + (out.segs.length - 1 - i) * 0.5;
    out.segs[i].xEnd = Math.max(lo, Math.min(hi, out.segs[i].xEnd));
  }
  out.segs[out.segs.length - 1].xEnd = AUTO_X - 5;
  return out;
}

if (!isMainThread) {
  const { wid, seedToggles } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(0x7DE61A5 ^ (wid * 7919));

  parentPort.on("message", (msg) => {
    if (msg.type === "phase1") {
      const top = [];
      let bestCp1 = null;
      for (let i = 0; i < msg.count; i++) {
        const plan = randomLaserPlan(rng);
        const res = evalLaserPlan(sim, carId, baseSnap, plan, MAX_FRAME);
        if (res.cp1Ms !== null && res.cp1Ms < 9820 && (!bestCp1 || res.cp1Ms < bestCp1.res.cp1Ms)) bestCp1 = { plan, res };
        if (top.length < 6 || res.score > top[top.length - 1].res.score) {
          top.push({ plan, res }); top.sort((a, b) => b.res.score - a.res.score); if (top.length > 6) top.pop();
        }
      }
      parentPort.postMessage({ type: "phase1_done", top, bestCp1 });
    } else if (msg.type === "phase2") {
      const { parents, count, sigma, cutoffF } = msg;
      let best = null, bestCp1 = null;
      for (let i = 0; i < count; i++) {
        const p = parents[Math.floor(rng() * parents.length)];
        const plan = mutateLaserPlan(p.plan, rng, sigma);
        const res = evalLaserPlan(sim, carId, baseSnap, plan, cutoffF);
        if (!best || res.score > best.res.score) best = { plan, res };
        if (res.cp1Ms !== null && res.cp1Ms < 9820 && (!bestCp1 || res.cp1Ms < bestCp1.res.cp1Ms)) bestCp1 = { plan, res };
      }
      parentPort.postMessage({ type: "phase2_done", best, bestCp1 });
    } else if (msg.type === "record") {
      const rec = new ReplayRecorder();
      for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
      const res = evalLaserPlan(sim, carId, baseSnap, msg.plan, MAX_FRAME, rec);
      parentPort.postMessage({ type: "record_done", res, replay: rec.serialize() });
    }
  });
  parentPort.postMessage({ type: "ready" });
} else {
  const N_WORKERS = Number(process.argv[2] || 10);
  const P1_COUNT = Number(process.argv[3] || 500);
  const P2_ROUNDS = Number(process.argv[4] || 40);
  const P2_BATCH = Number(process.argv[5] || 140);
  const OUT_DIR = path.join(REPO, "runs/m4_laser_7deg");
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  console.log(`Starting 10-core 7-deg Laser-Guided 190km/h Bicycle-Grind Discovery (${N_WORKERS} workers)...`);
  const workers = [];
  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { wid: i + 1, seedToggles } });
    await new Promise(r => w.once("message", r));
    workers.push(w);
  }
  const t0 = Date.now();
  const p1 = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "phase1", count: P1_COUNT }); })));

  let pool = [], globalBestCp1 = null;
  for (const r of p1) {
    pool.push(...r.top);
    if (r.bestCp1 && (!globalBestCp1 || r.bestCp1.res.cp1Ms < globalBestCp1.res.cp1Ms)) globalBestCp1 = r.bestCp1;
  }
  pool.sort((a, b) => b.res.score - a.res.score);
  pool = pool.slice(0, 14);
  const p0 = pool[0].res;
  console.log(`[Phase 1 done ${((Date.now()-t0)/1000).toFixed(1)}s] Top: score=${p0.score.toFixed(0)} cp0=${p0.cp0Ms}@${p0.cp0V.toFixed(0)} y138=${p0.yAt138.toFixed(2)}@${p0.vAt138.toFixed(0)} t80=${p0.tAt80} rampW=${p0.rampW} cp1=${p0.cp1Ms}`);

  async function saveReplay(item, name) {
    const r = await new Promise(res => { workers[0].once("message", res); workers[0].postMessage({ type: "record", plan: item.plan }); });
    fs.writeFileSync(path.join(OUT_DIR, name), r.replay + "\n");
    fs.writeFileSync(path.join(OUT_DIR, name + ".json"), JSON.stringify({ plan: item.plan, res: r.res }, null, 2));
    console.log(`  💾 Saved ${name} (verified cp1=${r.res.cp1Ms}ms @ ${r.res.cp1V.toFixed(1)} km/h, CP0=${r.res.cp0Ms}@${r.res.cp0V.toFixed(0)})`);
  }
  if (globalBestCp1) await saveReplay(globalBestCp1, `laser_cp1_${(globalBestCp1.res.cp1Ms/1000).toFixed(3)}s.replay`);

  for (let round = 1; round <= P2_ROUNDS; round++) {
    const frac = round / P2_ROUNDS;
    const sigma = frac < 0.35 ? 6.0 : (frac < 0.7 ? 2.5 : 0.8);
    const cutoffF = globalBestCp1 ? Math.min(MAX_FRAME, globalBestCp1.res.cp1Ms + 150) : MAX_FRAME;
    const br = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "phase2", parents: pool, count: P2_BATCH, sigma, cutoffF }); })));
    let improved = false;
    for (const r of br) {
      if (r.best) pool.push(r.best);
      if (r.bestCp1) {
        pool.push(r.bestCp1);
        if (!globalBestCp1 || r.bestCp1.res.cp1Ms < globalBestCp1.res.cp1Ms) { globalBestCp1 = r.bestCp1; improved = true; }
      }
    }
    pool.sort((a, b) => b.res.score - a.res.score);
    pool = pool.slice(0, 14);
    if (improved) {
      const g = globalBestCp1.res;
      console.log(`[Round ${round}/${P2_ROUNDS} | ${((Date.now()-t0)/1000).toFixed(1)}s] ★★★ NEW LASER CP1: ${(g.cp1Ms/1000).toFixed(3)}s @ ${g.cp1V.toFixed(1)} km/h (CP0=${g.cp0Ms}@${g.cp0V.toFixed(0)}, y138=${g.yAt138.toFixed(2)}@${g.vAt138.toFixed(0)}, rampW=${g.rampW})`);
      await saveReplay(globalBestCp1, `laser_cp1_${(g.cp1Ms/1000).toFixed(3)}s.replay`);
    } else if (round % 5 === 0) {
      const top = pool[0].res;
      console.log(`[Round ${round}/${P2_ROUNDS} | ${((Date.now()-t0)/1000).toFixed(1)}s] bestCP1=${globalBestCp1 ? (globalBestCp1.res.cp1Ms/1000).toFixed(3)+"s" : "none"} | topScore=${top.score.toFixed(0)} cp0=${top.cp0Ms}@${top.cp0V.toFixed(0)} y138=${top.yAt138.toFixed(2)}@${top.vAt138.toFixed(0)} t80=${top.tAt80} stop=${top.stopReason}@(${top.lastX.toFixed(1)},${top.lastY.toFixed(1)},${top.lastZ.toFixed(1)},v=${top.lastV.toFixed(0)})`);
    }
  }
  for (const w of workers) await w.terminate();
  console.log("Done!");
}

import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_CP1 = path.join(REPO, "runs/tas_s12_sub940/tas_cp1_9.457s.replay");
const START_FRAME = 9150; // x ~ -148, v ~ 343.5 km/h
const MAX_FRAME = 22250;

const W = 1, WD = 3, WA = 9, WS = 5, WSD = 7, WSA = 13, S = 4, SD = 6, D = 2, A = 8, NONE = 0;
const BANK_MASKS = [W, WD, WA, WS, WSD, WSA, S, SD, D, A, NONE];
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function aimCtrl(s, tx, tz, db = 0.015) {
  const px = s.position.x, pz = s.position.z, q = s.quaternion;
  const fx = 2 * (q.x * q.z + q.w * q.y), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const dx = tx - px, dz = tz - pz;
  const err = Math.atan2(fz * dx - fx * dz, fx * dx + fz * dz);
  return { up: true, right: err < -db, left: err > db, down: false, reset: false };
}

// Closed-loop: Left Wall (-144.8) -> Right Corner CP2 (-103.5, -93) -> Jump-2 15-deg diagonal lip cut -> Final Deck Inner Curb -> Finish!
function drivePlateauToFinish(s, leftZTarget, cp2XTarget, jumpAimX) {
  const px = s.position.x, py = s.position.y, pz = s.position.z;
  if (s.nextCheckpointIndex < 3) {
    if (px < -182) return aimCtrl(s, -162, leftZTarget, 0.012);     // Hug LEFT wall coming out of U-turn!
    if (px < -126) return aimCtrl(s, cp2XTarget, -96, 0.012);       // Diagonal plateau sweep to RIGHT corner!
    return aimCtrl(s, cp2XTarget, -68, 0.012);                      // Almost touch right border through CP2!
  } else {
    if (pz < -44) return aimCtrl(s, -95.0, -25, 0.012);             // Climb Jump-2 ramp cleanly on-track
    if (pz < -10) return aimCtrl(s, jumpAimX, 35, 0.010);           // 15-deg diagonal left cut at Jump-2 lip!
    if (py > 22.5 && pz < 165) return { up: true, down: false, left: false, right: false, reset: false };
    if (pz < 190) return aimCtrl(s, -149, 198, 0.015);              // Final Deck inner curb apex
    if (pz < 235) return aimCtrl(s, -228, 246, 0.015);              // Hug inner red-and-white curb
    return aimCtrl(s, -305, 276, 0.015);                            // Sprint to Finish
  }
}

function evalBankPlan(sim, carId, baseSnap, startPos, plan, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  const { bankEndArc, leftZTarget, cp2XTarget, jumpAimX, segs } = plan;
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z, lastS = null;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, finishF = -1, minZLeft = 0, minBankV = 999, platExitV = 0, maxZ = -999, minY = 999;
  let inPlateau = false, fellOff = false;

  for (let f = START_FRAME; f < cutoffF; f++) {
    let c;
    if (!inPlateau) {
      while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
      c = maskToCtrl(segs[si].mask);
    } else {
      c = drivePlateauToFinish(lastS, leftZTarget, cp2XTarget, jumpAimX);
    }
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    lastS = s;
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -330 || z < -165) { fellOff = true; break; }
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh;
      // HARD GATE: forbid slow pre-CP1 braking (< 295 km/h)! TAS enters CP1 at 308 km/h!
      if (cp1V < 295) { fellOff = true; break; }
    }
    if (cp1F > 0 && !inPlateau && x < -210 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (!inPlateau && cp1F > 0 && arc >= bankEndArc && y < 12.5 && z < -118 && x > -220) {
      inPlateau = true;
      platExitV = s.speedKmh;
    }
    if (x >= -210 && x <= -165 && y < 12.0 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (cp2F > 0 && z > maxZ) maxZ = z;
    if (cp2F > 0 && launchF === -1 && z >= -25.0 && x >= -106 && x <= -86 && y >= 12.0) {
      launchF = f + 1; launchV = s.speedKmh;
    }
    if (s.hasFinished) { finishF = f + 1; break; }
    if (f > START_FRAME + 900 && s.speedKmh < 155) break;
  }

  let score = 0;
  if (finishF > 0) {
    score = 5000000 + (23000 - finishF) * 300;
  } else if (launchF > 0) {
    // Heavily reward EARLY launch (< 15.5s!) + HIGH launchV + reaching further across Final Deck!
    score = 1000000 + (16500 - launchF) * 60 + launchV * 250 + Math.max(0, maxZ) * 450;
  } else {
    score = arc * 8;
    if (cp1F > 0) score += 3000 + (9600 - cp1F) * 10 + Math.min(cp1V, 330) * 5;
    if (inPlateau) score += 25000 + platExitV * 130 + (minBankV < 900 ? minBankV * 90 : 0);
    if (minZLeft < -130) score += (-130 - minZLeft) * 200;
    if (cp2F > 0) score += 140000 + (15800 - cp2F) * 60 + cp2V * 100 + Math.max(0, maxZ + 90) * 150;
    if (fellOff) score -= 5000;
  }
  return { score, cp1F, cp1V, cp2F, cp2V, cp2X, launchF, launchV, finishF, minZLeft, minBankV, platExitV, maxZ, minY };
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

function randomBankPlan(rng) {
  const d1 = 6 + rng() * 24;
  const d2 = d1 + 4 + rng() * 22;
  const d3 = d2 + 20 + rng() * 55;
  const d4 = d3 + 25 + rng() * 65;
  const d5 = d4 + 25 + rng() * 65;
  const d6 = d5 + 20 + rng() * 55;
  const prePool = [W, WD, WS, WSD, NONE];
  const driftPool = [W, WA, WD, WSD, D, A, WS];
  return {
    bankEndArc: 165 + rng() * 85,
    leftZTarget: -145.5 + rng() * 4.5,
    cp2XTarget: -104.8 + rng() * 5.0,
    jumpAimX: -126 + rng() * 20, // 15-deg diagonal left cut at lip!
    segs: [
      { dEnd: d1, mask: rng() < 0.75 ? W : prePool[Math.floor(rng() * prePool.length)] },
      { dEnd: d2, mask: prePool[Math.floor(rng() * prePool.length)] },
      { dEnd: d3, mask: rng() < 0.65 ? WD : driftPool[Math.floor(rng() * driftPool.length)] },
      { dEnd: d4, mask: driftPool[Math.floor(rng() * driftPool.length)] },
      { dEnd: d5, mask: driftPool[Math.floor(rng() * driftPool.length)] },
      { dEnd: d6, mask: driftPool[Math.floor(rng() * driftPool.length)] },
      { dEnd: 400, mask: [W, WA, WD][Math.floor(rng() * 3)] },
    ]
  };
}

function mutateBankPlan(p, rng, sigma) {
  const out = {
    bankEndArc: Math.max(140, Math.min(280, p.bankEndArc + (rng() < 0.4 ? (rng() * 2 - 1) * sigma : 0))),
    leftZTarget: Math.max(-146.0, Math.min(-136.0, p.leftZTarget + (rng() < 0.4 ? (rng() * 2 - 1) * sigma * 0.15 : 0))),
    cp2XTarget: Math.max(-105.5, Math.min(-96.0, p.cp2XTarget + (rng() < 0.4 ? (rng() * 2 - 1) * sigma * 0.15 : 0))),
    jumpAimX: Math.max(-136, Math.min(-100, p.jumpAimX + (rng() < 0.45 ? (rng() * 2 - 1) * sigma * 0.5 : 0))),
    segs: p.segs.map(s => ({ ...s })),
  };
  const nOps = 1 + Math.floor(rng() * 2);
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.55) {
      const idx = Math.floor(rng() * (out.segs.length - 1));
      out.segs[idx].dEnd += (rng() * 2 - 1) * sigma;
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * out.segs.length);
      out.segs[idx].mask = rng() < 0.68 ? [W, WA, WD, WS, WSD][Math.floor(rng() * 5)] : BANK_MASKS[Math.floor(rng() * BANK_MASKS.length)];
    } else if (out.segs.length < 16) {
      const idx = Math.floor(rng() * (out.segs.length - 1));
      const prevD = idx === 0 ? 0 : out.segs[idx - 1].dEnd;
      if (out.segs[idx].dEnd - prevD > 3.5) {
        out.segs.splice(idx, 0, { dEnd: prevD + (out.segs[idx].dEnd - prevD) * (0.25 + rng() * 0.5), mask: [W, WA, WD, WS, WSD][Math.floor(rng() * 5)] });
      }
    }
  }
  let prev = 1.0;
  for (let i = 0; i < out.segs.length - 1; i++) {
    out.segs[i].dEnd = Math.max(prev + 0.5, Math.min(350, out.segs[i].dEnd));
    prev = out.segs[i].dEnd;
  }
  out.segs[out.segs.length - 1].dEnd = 400;
  return out;
}

if (!isMainThread) {
  const { wid, seedToggles } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  let s0 = null;
  for (let f = 0; f < START_FRAME; f++) s0 = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const startPos = { x: s0.position.x, y: s0.position.y, z: s0.position.z };
  const baseSnap = sim.snapshot();
  const rng = makeRng(0x21824 ^ (wid * 7919));

  parentPort.on("message", (msg) => {
    if (msg.type === "p1") {
      const top = []; let bestHit = null;
      for (let i = 0; i < msg.count; i++) {
        const plan = randomBankPlan(rng);
        const res = evalBankPlan(sim, carId, baseSnap, startPos, plan, MAX_FRAME);
        if ((res.finishF > 0 || res.launchF > 0) && (!bestHit || res.score > bestHit.res.score)) bestHit = { plan, res };
        if (top.length < 6 || res.score > top[top.length - 1].res.score) {
          top.push({ plan, res }); top.sort((a, b) => b.res.score - a.res.score); if (top.length > 6) top.pop();
        }
      }
      parentPort.postMessage({ top, bestHit });
    } else if (msg.type === "p2") {
      const { parents, count, sigma } = msg;
      let best = null, bestHit = null;
      for (let i = 0; i < count; i++) {
        const p = parents[Math.floor(rng() * parents.length)];
        const plan = mutateBankPlan(p.plan, rng, sigma);
        const res = evalBankPlan(sim, carId, baseSnap, startPos, plan, MAX_FRAME);
        if (!best || res.score > best.res.score) best = { plan, res };
        if ((res.finishF > 0 || res.launchF > 0) && (!bestHit || res.score > bestHit.res.score)) bestHit = { plan, res };
      }
      parentPort.postMessage({ best, bestHit });
    }
  });
  parentPort.postMessage({ ready: true });
} else {
  const N_WORKERS = Number(process.argv[2] || 4); // 4 workers = ~75% of 6-core MacBook!
  const OUT_DIR = path.join(REPO, "runs/local_tas_bank_full");
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_CP1, "utf8").trim());

  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  let s0 = null;
  for (let f = 0; f < START_FRAME; f++) s0 = sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const startPos0 = { x: s0.position.x, y: s0.position.y, z: s0.position.z };
  const baseSnap0 = sim0.snapshot();

  console.log(`Starting ${N_WORKERS}-core (~75% MacBook) TAS High-Speed Bank (cp1V>=295) -> Left-Wall -> Right-Corner CP2 -> Jump-2 -> Finish...`);
  const workers = [];
  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { wid: i + 1, seedToggles } });
    await new Promise(r => w.once("message", r));
    workers.push(w);
  }

  const t0 = Date.now();
  const p1 = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "p1", count: 700 }); })));
  let pool = [], globalBest = null;
  for (const r of p1) {
    pool.push(...r.top);
    if (r.bestHit && (!globalBest || r.bestHit.res.score > globalBest.res.score)) globalBest = r.bestHit;
  }
  pool.sort((a, b) => b.res.score - a.res.score);
  pool = pool.slice(0, 14);
  const p0 = pool[0].res;
  console.log(`[Phase 1 done ${((Date.now()-t0)/1000).toFixed(1)}s] Top: score=${p0.score.toFixed(0)} cp1=${p0.cp1F}@${p0.cp1V.toFixed(0)} bankV=${p0.minBankV.toFixed(0)} leftZ=${p0.minZLeft.toFixed(1)} cp2=${p0.cp2F}@${p0.cp2V.toFixed(1)} launch=${p0.launchF}@${p0.launchV.toFixed(1)} maxZ=${p0.maxZ.toFixed(0)} fin=${p0.finishF}`);

  function saveBest(item) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
    const vr = evalBankPlan(sim0, car0, baseSnap0, startPos0, item.plan, MAX_FRAME, rec);
    if (vr.finishF > 0) {
      const repStr = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `tas_full_${(vr.finishF/1000).toFixed(3)}s.replay`), repStr);
      if (vr.finishF < 22115) {
        const allName = `m4_pb_${(vr.finishF/1000).toFixed(3)}s.replay`;
        fs.writeFileSync(path.join(REPO, "runs", allName), repStr);
        console.log(`  🏆🏆🏆 NEW ALL-TIME WR SAVED -> runs/${allName} (verified ${(vr.finishF/1000).toFixed(3)}s, CP1=${(vr.cp1F/1000).toFixed(3)}s@${vr.cp1V.toFixed(0)}, CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)}, minY=${vr.minY.toFixed(3)})!!`);
      } else {
        console.log(`  💾 Saved full lap tas_full_${(vr.finishF/1000).toFixed(3)}s.replay (CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)}, minY=${vr.minY.toFixed(3)})`);
      }
    } else if (vr.launchF > 0) {
      fs.writeFileSync(path.join(OUT_DIR, `tas_s3_${(vr.cp2F/1000).toFixed(3)}s_${vr.launchV.toFixed(0)}kmh.replay`), rec.serialize() + "\n");
      console.log(`  💾 Saved S3 launch (CP1=${(vr.cp1F/1000).toFixed(3)}s@${vr.cp1V.toFixed(0)}, bankV=${vr.minBankV.toFixed(0)}, leftZ=${vr.minZLeft.toFixed(1)}, CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)}, launch=${(vr.launchF/1000).toFixed(3)}s@${vr.launchV.toFixed(1)}, maxZ=${vr.maxZ.toFixed(0)})`);
    }
  }
  if (globalBest) saveBest(globalBest);

  for (let round = 1; round <= 35; round++) {
    const sigma = round < 12 ? 14.0 : (round < 24 ? 5.0 : 1.5);
    const br = await Promise.all(workers.map(w => new Promise(res => { w.once("message", res); w.postMessage({ type: "p2", parents: pool, count: 160, sigma }); })));
    let improved = false;
    for (const r of br) {
      if (r.best) pool.push(r.best);
      if (r.bestHit) {
        pool.push(r.bestHit);
        if (!globalBest || r.bestHit.res.score > globalBest.res.score) { globalBest = r.bestHit; improved = true; }
      }
    }
    pool.sort((a, b) => b.res.score - a.res.score);
    pool = pool.slice(0, 14);
    if (improved) {
      const g = globalBest.res;
      console.log(`[Round ${round}/35 | ${((Date.now()-t0)/1000).toFixed(1)}s] ★★★ NEW TAS BANK: fin=${g.finishF>0?(g.finishF/1000).toFixed(3)+"s":"-"} | CP1=${(g.cp1F/1000).toFixed(3)}s@${g.cp1V.toFixed(0)} | bankV=${g.minBankV.toFixed(0)} | leftZ=${g.minZLeft.toFixed(1)} | CP2=${(g.cp2F/1000).toFixed(3)}s@${g.cp2V.toFixed(1)}(x=${g.cp2X.toFixed(1)}) | launch=${(g.launchF/1000).toFixed(3)}s@${g.launchV.toFixed(1)} | maxZ=${g.maxZ.toFixed(0)}`);
      saveBest(globalBest);
    } else if (round % 5 === 0) {
      const top = pool[0].res;
      console.log(`[Round ${round}/35 | ${((Date.now()-t0)/1000).toFixed(1)}s] bestFin=${globalBest&&globalBest.res.finishF>0?(globalBest.res.finishF/1000).toFixed(3)+"s":"none"} | cp1=${top.cp1F}@${top.cp1V.toFixed(0)} bankV=${top.minBankV.toFixed(0)} leftZ=${top.minZLeft.toFixed(1)} cp2=${top.cp2F}@${top.cp2V.toFixed(1)} maxZ=${top.maxZ.toFixed(0)}`);
    }
  }
  for (const w of workers) await w.terminate();
  console.log("Done!");
}

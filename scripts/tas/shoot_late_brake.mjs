import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const OPENER_PATH = process.argv[5] || path.join(REPO, "replays/summer1_cp1_9.451s.replay");
const PB_PATH = process.argv[6] || path.join(REPO, "replays/summer1_wr_21.957s.replay");
const START_FRAME = Number(process.argv[2] || 8720); // late-brake window (~740ms before 9457ms CP1 -> minimal time loss!)
const N_WORKERS = Number(process.argv[3] || 4);      // 4 cores = ~75% MacBook
const DURATION_SEC = Number(process.argv[4] || 240);
const MAX_FRAME = 22350;

const MASKS = [1, 3, 9, 4, 5, 7, 13, 6, 12, 0, 2, 8];
const VALID_POST = [1, 3, 9, 5, 7, 13, 0, 2, 8];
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

function randomShootSegs(rng) {
  const segs = [];
  let f = START_FRAME;
  for (let i = 0; i < 6; i++) {
    f += 25 + Math.floor(rng() * 120);
    segs.push({ fEnd: f, mask: MASKS[Math.floor(rng() * MASKS.length)] });
  }
  segs.push({ fEnd: 10100, mask: MASKS[Math.floor(rng() * 7)] });
  return segs;
}

function mutateShoot(inSegs, rng, sigma) {
  const out = inSegs.map(s => ({ ...s }));
  const nOps = 1 + Math.floor(rng() * 2);
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.65) {
      const idx = Math.floor(rng() * (out.length - 1));
      out[idx].fEnd = Math.round(out[idx].fEnd + (rng() * 2 - 1) * sigma);
    } else if (r < 0.90) {
      const idx = Math.floor(rng() * out.length);
      out[idx].mask = MASKS[Math.floor(rng() * MASKS.length)];
    } else if (out.length < 12) {
      const idx = Math.floor(rng() * (out.length - 1));
      const prevF = idx === 0 ? START_FRAME : out[idx - 1].fEnd;
      if (out[idx].fEnd - prevF > 10) {
        out.splice(idx, 0, { fEnd: Math.round((prevF + out[idx].fEnd) / 2), mask: MASKS[Math.floor(rng() * MASKS.length)] });
      }
    }
  }
  for (let i = 0; i < out.length - 1; i++) {
    const lo = i === 0 ? START_FRAME + 2 : out[i - 1].fEnd + 2;
    out[i].fEnd = Math.max(lo, Math.min(9900, out[i].fEnd));
  }
  out[out.length - 1].fEnd = 10100;
  return out;
}

function evalShootOnly(sim, carId, baseSnap, segs, target) {
  sim.restore(baseSnap);
  let si = 0;
  for (let f = START_FRAME; f < 9950; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const s = sim.step(carId, maskToCtrl(segs[si].mask), 1);
    if (s.position.y < 0.1) return { err: 1e9, cp1F: -1 };
    if (s.nextCheckpointIndex >= 2) {
      const cp1F = f + 1, cp1Z = s.position.z, cp1V = s.speedKmh, q = s.quaternion;
      const cp1Yaw = Math.atan2(2 * (q.w * q.y + q.x * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)) * 57.3;
      // Strongly reward LATE braking (earliest possible cp1F) while nailing exact (z, yaw, v)!
      const stateErr = Math.abs(cp1Z - target.z) * 16.0 + Math.abs(cp1Yaw - target.yaw) * 7.0 + Math.abs(cp1V - target.v) * 1.8;
      const timeErr = Math.max(0, cp1F - 9495) * 0.55;
      return { err: stateErr + timeErr, stateErr, cp1F, cp1Z, cp1V, cp1Yaw };
    }
  }
  return { err: 1e9, cp1F: -1 };
}

function evalPost(sim, carId, cp1Snap, cp1Pos, cp1F, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(cp1Snap);
  let si = 0, arc = 0, px = cp1Pos.x, py = cp1Pos.y, pz = cp1Pos.z;
  let finishF = -1, cp2F = -1, cp2V = 0, cp2X = 0, minZLeft = 0, minY = 999, maxArc = 0;
  for (let f = cp1F; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (arc > maxArc) maxArc = arc;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (x >= -210 && x <= -165 && y < 12.0 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (s.hasFinished) { finishF = f + 1; break; }
  }
  return { finishF, cp2F, cp2V, cp2X, minZLeft, minY, maxArc };
}

function mutatePost(inSegs, rng, mode) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 2)) : 1;
  const maxDd = mode === "macro" ? 5.5 : 1.0;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.60 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 1200.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.80 && segs.length < 160) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.2) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: VALID_POST[Math.floor(rng() * VALID_POST.length)] });
      }
    } else if (r < 0.92) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = VALID_POST[Math.floor(rng() * VALID_POST.length)];
    } else if (segs.length > 12) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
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
  const { phase, wid, openerToggles, target, shootSegs, initPostSegs, durationSec } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);

  if (phase === "shoot") {
    for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(openerToggles, f), 1);
    const baseSnap = sim.snapshot();
    const rng = makeRng(0x1A7EB7 ^ (wid * 7919));
    let best = { err: 1e9, segs: null, res: null };
    for (let i = 0; i < 2000; i++) {
      const segs = randomShootSegs(rng);
      const res = evalShootOnly(sim, carId, baseSnap, segs, target);
      if (res.err < best.err) best = { err: res.err, segs, res };
    }
    for (let i = 0; i < 3600; i++) {
      const sigma = i < 1200 ? 35 : (i < 2400 ? 10 : 3);
      const segs = mutateShoot(best.segs, rng, sigma);
      const res = evalShootOnly(sim, carId, baseSnap, segs, target);
      if (res.err < best.err) best = { err: res.err, segs, res };
    }
    parentPort.postMessage({ wid, best });
  } else {
    for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(openerToggles, f), 1);
    let si = 0, cp1F = -1, cp1Pos = null;
    for (let f = START_FRAME; f < 9950; f++) {
      while (si < shootSegs.length - 1 && f >= shootSegs[si].fEnd) si++;
      const s = sim.step(carId, maskToCtrl(shootSegs[si].mask), 1);
      if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1Pos = { x: s.position.x, y: s.position.y, z: s.position.z }; break; }
    }
    const cp1Snap = sim.snapshot();
    const rng = makeRng(0x22000 ^ (wid * 104729));
    const baseRes = evalPost(sim, carId, cp1Snap, cp1Pos, cp1F, initPostSegs, MAX_FRAME);
    const baseProg = (baseRes.cp2F > 0 ? 10000 : 0) + baseRes.maxArc;
    if (wid === 1) parentPort.postMessage({ type: "base", cp1F, baseRes });

    let pool = [{ segs: initPostSegs, finishF: baseRes.finishF > 0 ? baseRes.finishF : 99999, progScore: baseProg }];
    let bestFinishF = baseRes.finishF > 0 ? baseRes.finishF : MAX_FRAME;
    let bestProg = baseProg;
    parentPort.on("message", (msg) => { if (msg.type === "sync") { pool = msg.pool; bestFinishF = msg.bestFinishF; } });

    const tEnd = performance.now() + durationSec * 1000;
    let evals = 0, finishes = 0;
    while (performance.now() < tEnd) {
      const p = pool[Math.floor(rng() * pool.length)];
      const mode = rng() < 0.55 ? "macro" : "fine";
      const cand = mutatePost(p.segs, rng, mode);
      const cutoff = bestFinishF < MAX_FRAME ? bestFinishF + 140 : MAX_FRAME;
      const res = evalPost(sim, carId, cp1Snap, cp1Pos, cp1F, cand, cutoff);
      const progScore = (res.cp2F > 0 ? 10000 : 0) + res.maxArc;
      evals++;
      if (res.finishF > 0) {
        finishes++;
        if (res.finishF < bestFinishF) {
          bestFinishF = res.finishF;
          parentPort.postMessage({ type: "pb", segs: cand, res, cp1F, progScore });
        } else if (res.finishF <= bestFinishF + 40 && rng() < 0.15) {
          parentPort.postMessage({ type: "diverse", segs: cand, res, progScore });
        }
      } else if (bestFinishF >= MAX_FRAME && progScore > bestProg + 1.0) {
        bestProg = progScore;
        parentPort.postMessage({ type: "progress", segs: cand, res, progScore });
      }
      if (evals % 200 === 0) { parentPort.postMessage({ type: "stats", evals: 200, finishes }); finishes = 0; }
    }
    parentPort.postMessage({ type: "done" });
  }
} else {
  const openerToggles = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const pbToggles = ReplayRecorder.deserialize(fs.readFileSync(PB_PATH, "utf8").trim());

  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  let target = null, pbCp1F = -1, prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < 10500; f++) {
    const s = sim0.step(car0, ReplayRecorder.getControlsAtFrame(pbToggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 2) {
      pbCp1F = f + 1;
      const q = s.quaternion;
      const yaw = Math.atan2(2 * (q.w * q.y + q.x * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)) * 57.3;
      target = { z: s.position.z, yaw, v: s.speedKmh };
      break;
    }
  }
  const initPostSegs = [];
  let curMask = -1;
  for (let f = pbCp1F; f < 23000; f++) {
    const c = ReplayRecorder.getControlsAtFrame(pbToggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) initPostSegs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim0.step(car0, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.hasFinished) { initPostSegs.push({ dEnd: arc + 250, mask: curMask }); break; }
  }
  console.log(`Late-Brake Shoot & Snap (${N_WORKERS} cores = ~75% MacBook) | f=${START_FRAME} | Target: z=${target.z.toFixed(2)}, yaw=${target.yaw.toFixed(2)}, v=${target.v.toFixed(1)}`);

  const shotCachePath = path.join(REPO, "runs/late_brake_9451_shot.json");
  let bestShot;
  if (fs.existsSync(shotCachePath)) {
    bestShot = JSON.parse(fs.readFileSync(shotCachePath, "utf8"));
    console.log(`★ Loaded cached LATE-BRAKE shot: CP1=${bestShot.res.cp1F}ms (stateErr=${bestShot.res.stateErr.toFixed(2)}, z=${bestShot.res.cp1Z.toFixed(2)}, yaw=${bestShot.res.cp1Yaw.toFixed(2)}, v=${bestShot.res.cp1V.toFixed(1)})`);
  } else {
    const shootRes = await Promise.all(Array.from({ length: N_WORKERS }, (_, i) => new Promise(resolve => {
      const w = new Worker(new URL(import.meta.url), { workerData: { phase: "shoot", wid: i + 1, openerToggles, target } });
      w.once("message", (m) => { w.terminate(); resolve(m); });
    })));
    shootRes.sort((a, b) => a.best.err - b.best.err);
    bestShot = shootRes[0].best;
    fs.writeFileSync(shotCachePath, JSON.stringify(bestShot, null, 2));
    console.log(`★ Best LATE-BRAKE shot: CP1=${bestShot.res.cp1F}ms (stateErr=${bestShot.res.stateErr.toFixed(2)}, z=${bestShot.res.cp1Z.toFixed(2)}, yaw=${bestShot.res.cp1Yaw.toFixed(2)}, v=${bestShot.res.cp1V.toFixed(1)})`);
  }

  let bestFinishF = MAX_FRAME, pool = [{ segs: initPostSegs, finishF: 99999, progScore: 0 }];
  let totalEvals = 0, totalFinishes = 0, doneCount = 0;
  const t0 = Date.now();
  const workers = [];

  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { phase: "shred", wid: i + 1, openerToggles, shootSegs: bestShot.segs, initPostSegs, durationSec: DURATION_SEC }
    });
    w.on("message", (msg) => {
      if (msg.type === "base") {
        console.log(`  Initial splice: cp1=${msg.cp1F}ms cp2=${msg.baseRes.cp2F}ms maxArc=${msg.baseRes.maxArc.toFixed(0)}m fin=${msg.baseRes.finishF}`);
      } else if (msg.type === "stats") {
        totalEvals += msg.evals; totalFinishes += msg.finishes;
        if (totalEvals % 800 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) finishes=${totalFinishes} bestWR=${bestFinishF < MAX_FRAME ? (bestFinishF/1000).toFixed(3)+"s" : "none"} maxProg=${Math.max(...pool.map(p=>p.progScore)).toFixed(0)}`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.finishF < bestFinishF) {
          bestFinishF = msg.res.finishF;
          pool = pool.filter(p => p.finishF < 99999);
          pool.unshift({ segs: msg.segs, finishF: msg.res.finishF, progScore: msg.progScore });
          pool.sort((a, b) => a.finishF - b.finishF);
          if (pool.length > 10) pool.pop();
          for (const ow of workers) ow.postMessage({ type: "sync", pool, bestFinishF });
          const r = msg.res;
          console.log(`🏆🏆🏆 NEW LATE-BRAKE WR: ${(r.finishF/1000).toFixed(3)}s | CP1=${(msg.cp1F/1000).toFixed(3)}s | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)}) | leftZ=${r.minZLeft.toFixed(1)} | minY=${r.minY.toFixed(3)}`);
          const rec = new ReplayRecorder();
          const carR = sim0.createCar(track0);
          for (let f = 0; f < START_FRAME; f++) { const c = ReplayRecorder.getControlsAtFrame(openerToggles, f); rec.recordFrame(c); sim0.step(carR, c, 1); }
          let siR = 0, cp1PosR = null, cp1FR = -1;
          for (let f = START_FRAME; f < 9950; f++) {
            while (siR < bestShot.segs.length - 1 && f >= bestShot.segs[siR].fEnd) siR++;
            const c = maskToCtrl(bestShot.segs[siR].mask); rec.recordFrame(c);
            const s = sim0.step(carR, c, 1);
            if (s.nextCheckpointIndex >= 2) { cp1FR = f + 1; cp1PosR = { x: s.position.x, y: s.position.y, z: s.position.z }; break; }
          }
          const snapR = sim0.snapshot();
          const vRes = evalPost(sim0, carR, snapR, cp1PosR, cp1FR, msg.segs, MAX_FRAME, rec);
          if (vRes.finishF > 0 && vRes.minY >= 0.22) {
            const repStr = rec.serialize() + "\n";
            if (vRes.finishF < 22114) {
              const allName = `m4_pb_${(vRes.finishF/1000).toFixed(3)}s.replay`;
              fs.writeFileSync(path.join(REPO, "runs", allName), repStr);
              if (vr.finishF < 21957) fs.writeFileSync(path.join(REPO, "replays", "summer1_wr_latest.replay"), repStr);
              console.log(`  💾🔥🔥 SAVED NEW ALL-TIME WR -> runs/${allName} (verified ${(vRes.finishF/1000).toFixed(3)}s, minY=${vRes.minY.toFixed(3)})!!`);
            }
          }
        }
      } else if (msg.type === "diverse" || msg.type === "progress") {
        if (bestFinishF < MAX_FRAME && msg.type === "progress") return;
        pool.push({ segs: msg.segs, finishF: msg.res.finishF > 0 ? msg.res.finishF : 99999, progScore: msg.progScore });
        pool.sort((a, b) => a.finishF - b.finishF || b.progScore - a.progScore);
        if (pool.length > 12) pool.pop();
        for (const ow of workers) ow.postMessage({ type: "sync", pool, bestFinishF });
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_WORKERS) { console.log(`Done! bestWR=${bestFinishF < MAX_FRAME ? (bestFinishF/1000).toFixed(3)+"s" : "none"}`); process.exit(0); }
      }
    });
    workers.push(w);
  }
}

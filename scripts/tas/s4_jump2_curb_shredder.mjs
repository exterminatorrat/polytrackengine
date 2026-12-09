import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/m4_pb_22.115s.replay");
const START_FRAME = Number(process.argv[3] || 14750); // right before CP2 (14867ms) -> full freedom on right-corner CP2, Jump-2 lip cut, air pitch, and inner Final Deck curb!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 240);
const MAX_FRAME = 22500;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractS4Segs(sim, carId, toggles, startF) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.hasFinished) { segs.push({ dEnd: arc + 150, mask: curMask }); break; }
  }
  return { segs, startPos, baseSnap };
}

function evalS4(sim, carId, baseSnap, startPos, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, launchV = 0, xAt250 = 0, cp2X = 0;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (cp2X === 0 && s.nextCheckpointIndex >= 3) cp2X = x;
    if (launchV === 0 && z >= -25) launchV = s.speedKmh;
    if (xAt250 === 0 && z >= 250) xAt250 = x;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, minY, launchV, xAt250, cp2X };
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

function mutateS4(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.45 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const maxDd = mode === "macro" ? 8.0 : 1.0;
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 750.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.65 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 4.5 : 0.7);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 10));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.80) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.78 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.92 && segs.length < 110) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.2) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 5][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 6) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 750);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, seedToggles, initSegs, startPos, startF, baseFinF, durationSec } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < startF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(0x54218 ^ (wid * 104729));

  let pool = [{ segs: initSegs, finishF: baseFinF }];
  let bestFinishF = baseFinF;
  parentPort.on("message", (msg) => { if (msg.type === "sync") { pool = msg.pool; bestFinishF = msg.bestFinishF; } });

  const tEnd = performance.now() + durationSec * 1000;
  let evals = 0, finishes = 0;
  while (performance.now() < tEnd) {
    const p = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.62 ? "macro" : "fine";
    const cand = mutateS4(p.segs, mode, rng);
    const res = evalS4(sim, carId, baseSnap, startPos, startF, cand, bestFinishF + 90);
    evals++;
    if (res.finishF > 0) {
      finishes++;
      if (res.finishF < bestFinishF) {
        bestFinishF = res.finishF;
        parentPort.postMessage({ type: "pb", segs: cand, res });
      } else if (res.finishF <= bestFinishF + 35 && (res.xAt250 < -222 || res.finZ < 280.5)) {
        parentPort.postMessage({ type: "diverse", segs: cand, res });
      }
    }
    if (evals % 250 === 0) { parentPort.postMessage({ type: "stats", evals: 250, finishes }); finishes = 0; }
  }
  parentPort.postMessage({ type: "done" });
} else {
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const { segs: initSegs, startPos, baseSnap } = extractS4Segs(sim0, car0, seedToggles, START_FRAME);
  const chk = evalS4(sim0, car0, baseSnap, startPos, START_FRAME, initSegs, MAX_FRAME);
  console.log(`S4 Jump-2 + Inner-Curb Shredder (${N_WORKERS} cores = ~75% MacBook) | ${initSegs.length} segs from f=${START_FRAME}`);
  console.log(`  Baseline: ${(chk.finishF/1000).toFixed(3)}s @ ${chk.finV.toFixed(1)} km/h | launchV=${chk.launchV.toFixed(1)} | x@250=${chk.xAt250.toFixed(1)} | finZ=${chk.finZ.toFixed(1)} | minY=${chk.minY.toFixed(3)}`);
  if (chk.finishF <= 0) { console.error("BASELINE FAILED!"); process.exit(1); }

  let bestFinishF = chk.finishF;
  let speedPool = [{ segs: initSegs, finishF: bestFinishF }];
  let curbPool = [{ segs: initSegs, finishF: bestFinishF, xAt250: chk.xAt250, finZ: chk.finZ }];
  let totalEvals = 0, totalFinishes = 0, doneCount = 0;
  const t0 = Date.now();
  const workers = [];

  function syncAll() {
    const merged = [...speedPool.slice(0, 6), ...curbPool.slice(0, 6)];
    for (const w of workers) w.postMessage({ type: "sync", pool: merged, bestFinishF });
  }

  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { wid: i + 1, seedToggles, initSegs, startPos, startF: START_FRAME, baseFinF: bestFinishF, durationSec: DURATION_SEC }
    });
    w.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalFinishes += msg.finishes;
        if (totalEvals % 1000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) finishes=${totalFinishes} (${(100*totalFinishes/totalEvals).toFixed(1)}%) bestWR=${(bestFinishF/1000).toFixed(3)}s bestFinZ=${Math.min(...curbPool.map(c=>c.finZ)).toFixed(1)}`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.finishF < bestFinishF) {
          bestFinishF = msg.res.finishF;
          speedPool.unshift({ segs: msg.segs, finishF: msg.res.finishF });
          speedPool.sort((a, b) => a.finishF - b.finishF);
          if (speedPool.length > 6) speedPool.pop();
          syncAll();
          const r = msg.res;
          console.log(`🏆🏆🏆 NEW WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} km/h | launchV=${r.launchV.toFixed(1)} | x@250=${r.xAt250.toFixed(1)} | finZ=${r.finZ.toFixed(1)} | minY=${r.minY.toFixed(3)}`);
          const rec = new ReplayRecorder();
          for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
          const vr = evalS4(sim0, car0, baseSnap, startPos, START_FRAME, msg.segs, MAX_FRAME, rec);
          if (vr.finishF > 0 && vr.minY >= 0.22) {
            const repStr = rec.serialize() + "\n";
            const name = `m4_pb_${(vr.finishF/1000).toFixed(3)}s.replay`;
            fs.writeFileSync(path.join(REPO, "runs", name), repStr);
            if (vr.finishF < 21984) {
              fs.writeFileSync(path.join(REPO, "replays", "summer1_wr_latest.replay"), repStr);
              console.log(`  💾 SAVED NEW ALL-TIME WR -> runs/${name} & replays/summer1_wr_latest.replay!!`);
            } else {
              console.log(`  💾 Saved -> runs/${name}`);
            }
          }
        }
      } else if (msg.type === "diverse") {
        const r = msg.res;
        curbPool.push({ segs: msg.segs, finishF: r.finishF, xAt250: r.xAt250, finZ: r.finZ });
        curbPool.sort((a, b) => (a.finZ + a.xAt250 * 0.2) - (b.finZ + b.xAt250 * 0.2));
        if (curbPool.length > 6) curbPool.pop();
        syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_WORKERS) { console.log(`Finished! evals=${totalEvals} finishes=${totalFinishes} bestWR=${(bestFinishF/1000).toFixed(3)}s`); process.exit(0); }
      }
    });
    workers.push(w);
  }
}

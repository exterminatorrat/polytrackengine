import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.457s.replay");
const START_FRAME = Number(process.argv[3] || 3300); // before right-curb kiss -> optimizes CP0 (186->192+), early ramp drop (5.46->5.25s), and chicane!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_FRAME = 9600;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractArcSegs(sim, carId, toggles, startF) {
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
    if (s.nextCheckpointIndex >= 2) { segs.push({ dEnd: arc + 100, mask: curMask }); break; }
  }
  return { segs, startPos, baseSnap };
}

function evalS12(sim, carId, baseSnap, startPos, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp0F = -1, cp0V = 0, cp1F = -1, cp1V = 0, minY = 999, landF = 9999, v5500 = 0;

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
    const wc = s.wheelContact ? s.wheelContact.filter(Boolean).length : 0;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (x < 145 && wc === 4 && landF === 9999) landF = f + 1;
    if (f === 5500) v5500 = s.speedKmh;
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }
  return { cp0F, cp0V, cp1F, cp1V, minY, landF, v5500 };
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
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.42 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const maxDd = mode === "macro" ? 6.5 : 0.8;
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.005 : segs[idx - 1].dEnd + 0.005;
      const hi = idx === segs.length - 2 ? 900.0 : segs[idx + 1].dEnd - 0.005;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.64 && segs.length > 4) {
      // Block shift so early curb/crest tweaks don't desync the chicane!
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 4.0 : 0.6);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.5 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 10));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.80) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.72 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.92 && segs.length < 140) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.2) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)] });
      }
    } else if (segs.length > 6) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.002;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.005) segs[i].dEnd = prev + 0.005;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 900);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, seedToggles, initSegs, startPos, startF, baseCp1, durationSec } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < startF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(0x9380 ^ (wid * 104729));

  let pool = [{ segs: initSegs, cp1F: baseCp1 }];
  let bestCp1 = baseCp1;
  parentPort.on("message", (msg) => { if (msg.type === "sync") { pool = msg.pool; bestCp1 = msg.bestCp1; } });

  const tEnd = performance.now() + durationSec * 1000;
  let evals = 0, hits = 0;
  while (performance.now() < tEnd) {
    const p = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.60 ? "macro" : "fine";
    const cand = mutateSegs(p.segs, rng, mode);
    const res = evalS12(sim, carId, baseSnap, startPos, startF, cand, bestCp1 + 60);
    evals++;
    if (res.cp1F > 0) {
      hits++;
      if (res.cp1F < bestCp1) {
        bestCp1 = res.cp1F;
        parentPort.postMessage({ type: "pb", segs: cand, res });
      } else if (res.cp1F <= bestCp1 + 35 && (res.landF < 5440 || res.cp0V > 187 || res.v5500 > 177)) {
        parentPort.postMessage({ type: "diverse", segs: cand, res });
      }
    }
    if (evals % 250 === 0) { parentPort.postMessage({ type: "stats", evals: 250, hits }); hits = 0; }
  }
  parentPort.postMessage({ type: "done" });
} else {
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const { segs: initSegs, startPos, baseSnap } = extractArcSegs(sim0, car0, seedToggles, START_FRAME);
  const chk = evalS12(sim0, car0, baseSnap, startPos, START_FRAME, initSegs, MAX_FRAME);
  console.log(`TAS Ramp-Curb Sub-9.40s Shredder (${N_WORKERS} cores = ~75% MacBook) | f=${START_FRAME} | ${initSegs.length} segs`);
  console.log(`  Baseline: CP1=${(chk.cp1F/1000).toFixed(3)}s@${chk.cp1V.toFixed(1)} | CP0=${chk.cp0F}ms@${chk.cp0V.toFixed(1)} | land=${chk.landF}ms | v5500=${chk.v5500.toFixed(1)}`);
  if (chk.cp1F <= 0) { console.error("BASELINE FAILED!"); process.exit(1); }

  let bestCp1 = chk.cp1F;
  let speedPool = [{ segs: initSegs, cp1F: bestCp1 }];
  let earlyPool = [{ segs: initSegs, cp1F: bestCp1, landF: chk.landF, cp0V: chk.cp0V }];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();
  const workers = [];

  function syncAll() {
    const merged = [...speedPool.slice(0, 6), ...earlyPool.slice(0, 6)];
    for (const w of workers) w.postMessage({ type: "sync", pool: merged, bestCp1 });
  }

  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { wid: i + 1, seedToggles, initSegs, startPos, startF: START_FRAME, baseCp1: bestCp1, durationSec: DURATION_SEC }
    });
    w.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 1000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) bestCP1=${(bestCp1/1000).toFixed(3)}s bestLand=${Math.min(...earlyPool.map(e=>e.landF))}ms`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.cp1F < bestCp1) {
          bestCp1 = msg.res.cp1F;
          speedPool.unshift({ segs: msg.segs, cp1F: msg.res.cp1F });
          speedPool.sort((a, b) => a.cp1F - b.cp1F);
          if (speedPool.length > 6) speedPool.pop();
          syncAll();
          const r = msg.res;
          console.log(`★★★ NEW TAS CP1: ${(r.cp1F/1000).toFixed(3)}s @ ${r.cp1V.toFixed(1)} km/h | CP0=${r.cp0F}ms@${r.cp0V.toFixed(1)} | land=${r.landF}ms | v5500=${r.v5500.toFixed(1)} | segs=${msg.segs.length}`);
          const rec = new ReplayRecorder();
          for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
          const vr = evalS12(sim0, car0, baseSnap, startPos, START_FRAME, msg.segs, MAX_FRAME, rec);
          if (vr.cp1F > 0 && vr.minY >= 0.22) {
            const repStr = rec.serialize() + "\n";
            fs.mkdirSync(path.join(REPO, "runs/tas_ramp_curb"), { recursive: true });
            fs.writeFileSync(path.join(REPO, "runs/tas_ramp_curb", `cp1_${(vr.cp1F/1000).toFixed(3)}s.replay`), repStr);
            fs.writeFileSync(path.join(REPO, "replays/summer1_cp1_latest.replay"), repStr);
            console.log(`  💾 Saved replays/summer1_cp1_latest.replay (${(vr.cp1F/1000).toFixed(3)}s @ ${vr.cp1V.toFixed(1)} km/h)!!`);
          }
        }
      } else if (msg.type === "diverse") {
        const r = msg.res;
        earlyPool.push({ segs: msg.segs, cp1F: r.cp1F, landF: r.landF, cp0V: r.cp0V });
        earlyPool.sort((a, b) => (a.landF - a.cp0V * 8) - (b.landF - b.cp0V * 8));
        if (earlyPool.length > 6) earlyPool.pop();
        syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_WORKERS) { console.log(`Finished! evals=${totalEvals} hits=${totalHits} bestCP1=${(bestCp1/1000).toFixed(3)}s`); process.exit(0); }
      }
    });
    workers.push(w);
  }
}

import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/m4_pb_22.115s.replay");
const START_FRAME = Number(process.argv[3] || 8500);
const N_WORKERS = Number(process.argv[4] || 4); // 4 workers = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 300);
const RNG_SALT = Number(process.argv[6] || 1);
const MAX_FRAME = 22350;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8, 4, 6, 12];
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
    if (s.hasFinished) { segs.push({ dEnd: arc + 250, mask: curMask }); break; }
  }
  return { segs, startPos, baseSnap };
}

function evalFullLap(sim, carId, baseSnap, startPos, startF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let finishF = -1, cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let minZLeft = 0, minBankV = 999, minY = 999, finXAt250 = 0;

  for (let f = startF; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22) break; // strictly valid minY >= 0.22!
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (cp1F > 0 && cp2F === -1 && x < -215 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (x >= -210 && x <= -165 && y < 12.0 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (s.nextCheckpointIndex >= 3 && z >= 248 && z <= 252 && finXAt250 === 0) finXAt250 = x;
    if (s.hasFinished) { finishF = f + 1; break; }
  }
  return { finishF, cp1F, cp1V, cp2F, cp2V, cp2X, minZLeft, minBankV, minY, finXAt250 };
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

// Upgraded TAS mutator: includes blockShift (shifts downstream segments together so earlier S3/S4 changes don't desync Jump-2!)
// + brake-stripper (removes/shortens down=true segments) + fine & macro tweaks!
function mutateTasPlan(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;

  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.38 && segs.length > 2) {
      // Single boundary shift
      const idx = Math.floor(rng() * (segs.length - 1));
      const maxDd = mode === "macro" ? 7.5 : 1.0;
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 1800.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.60 && segs.length > 5) {
      // BLOCK SHIFT: shift a range [idx..end] together by dd -> changes ONE segment's duration WITHOUT desyncing downstream turns/Jump-2!
      const idx = Math.floor(rng() * (segs.length - 2));
      const maxDd = mode === "macro" ? 5.0 : 0.8;
      const dd = (rng() * 2 - 1) * maxDd;
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.5 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 14));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.76) {
      // Mask change (strongly favor removing brake bit 4 & using full-throttle W/WA/WD!)
      const idx = Math.floor(rng() * (segs.length - 1));
      if ((segs[idx].mask & 4) && rng() < 0.65) {
        segs[idx].mask = (segs[idx].mask & ~4) | 1; // strip brake, keep steering + W!
      } else {
        segs[idx].mask = rng() < 0.75 ? [1, 3, 9][Math.floor(rng() * 3)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
      }
    } else if (r < 0.88 && segs.length < 220) {
      // Insert a short steering/throttle segment
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0.0 : segs[idx - 1].dEnd;
      const span = segs[idx].dEnd - prevD;
      if (span > 1.2) {
        const cutD = prevD + span * (0.2 + rng() * 0.6);
        segs.splice(idx, 0, { dEnd: cutD, mask: rng() < 0.78 ? [1, 3, 9][Math.floor(rng() * 3)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)] });
      }
    } else if (segs.length > 10) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  // Enforce strictly increasing dEnd and merge identical masks
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 100, 1800);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, seedToggles, initSegs, startPos, startF, baseFinF, durationSec, salt } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  for (let f = 0; f < startF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng((0x7A5218 ^ (wid * 104729)) + salt * 999983);

  let pool = [{ segs: initSegs, finishF: baseFinF }];
  let bestFinishF = baseFinF;
  parentPort.on("message", (msg) => { if (msg.type === "sync") { pool = msg.pool; bestFinishF = msg.bestFinishF; } });

  const tEnd = performance.now() + durationSec * 1000;
  let evals = 0, finishes = 0;
  while (performance.now() < tEnd) {
    const p = pool[Math.floor(rng() * pool.length)];
    const mode = rng() < 0.62 ? "macro" : "fine";
    const cand = mutateTasPlan(p.segs, mode, rng);
    const res = evalFullLap(sim, carId, baseSnap, startPos, startF, cand, bestFinishF + 140);
    evals++;
    if (res.finishF > 0) {
      finishes++;
      if (res.finishF < bestFinishF) {
        bestFinishF = res.finishF;
        parentPort.postMessage({ type: "pb", segs: cand, res });
      } else if (res.finishF <= bestFinishF + 50) {
        // Compute TAS-line diversity score (earlier CP1, higher bankV, tighter leftZ -> -144.8, higher CP2V, tighter right corner cp2X -> -103.5!)
        const tasScore = (9650 - res.cp1F) * 2.5 + (res.minBankV - 185) * 3.0 + Math.max(0, -136 - res.minZLeft) * 15.0 + (res.cp2V - 240) * 6.0 + Math.max(0, -99.5 - res.cp2X) * 12.0;
        if (tasScore > 15 && rng() < 0.35) parentPort.postMessage({ type: "diverse", segs: cand, res, tasScore });
      }
    }
    if (evals % 150 === 0) { parentPort.postMessage({ type: "stats", evals: 150, finishes }); finishes = 0; }
  }
  parentPort.postMessage({ type: "done" });
} else {
  const OUT_DIR = path.join(REPO, "runs/tas_full_shred");
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const { segs: initSegs, startPos, baseSnap } = extractArcSegs(sim0, car0, seedToggles, START_FRAME);
  const chk = evalFullLap(sim0, car0, baseSnap, startPos, START_FRAME, initSegs, MAX_FRAME);
  console.log(`TAS Full-Lap Shredder (${N_WORKERS} cores = ~75% MacBook) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${initSegs.length} segs`);
  console.log(`  Baseline: ${(chk.finishF/1000).toFixed(3)}s | CP1=${(chk.cp1F/1000).toFixed(3)}s@${chk.cp1V.toFixed(0)} | bankV=${chk.minBankV.toFixed(0)} | leftZ=${chk.minZLeft.toFixed(1)} | CP2=${(chk.cp2F/1000).toFixed(3)}s@${chk.cp2V.toFixed(1)}(x=${chk.cp2X.toFixed(1)}) | minY=${chk.minY.toFixed(3)}`);
  if (chk.finishF <= 0) { console.error("BASELINE FAILED!"); process.exit(1); }

  let bestFinishF = chk.finishF;
  let speedPool = [{ segs: initSegs, finishF: bestFinishF }];
  let tasPool = [{ segs: initSegs, finishF: bestFinishF, tasScore: 0, leftZ: chk.minZLeft, cp2V: chk.cp2V }];
  let totalEvals = 0, totalFinishes = 0, doneCount = 0;
  const t0 = Date.now();
  const workers = [];

  function syncAll() {
    const merged = [...speedPool.slice(0, 6), ...tasPool.slice(0, 6)];
    for (const w of workers) w.postMessage({ type: "sync", pool: merged, bestFinishF });
  }

  for (let i = 0; i < N_WORKERS; i++) {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { wid: i + 1, seedToggles, initSegs, startPos, startF: START_FRAME, baseFinF: bestFinishF, durationSec: DURATION_SEC, salt: RNG_SALT }
    });
    w.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalFinishes += msg.finishes;
        if (totalEvals % 900 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) finishes=${totalFinishes} (${(100*totalFinishes/totalEvals).toFixed(1)}%) bestWR=${(bestFinishF/1000).toFixed(3)}s bestLeftZ=${Math.min(...tasPool.map(t=>t.leftZ)).toFixed(1)} maxCP2V=${Math.max(...tasPool.map(t=>t.cp2V)).toFixed(1)}`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.finishF < bestFinishF) {
          bestFinishF = msg.res.finishF;
          speedPool.unshift({ segs: msg.segs, finishF: msg.res.finishF });
          speedPool.sort((a, b) => a.finishF - b.finishF);
          if (speedPool.length > 6) speedPool.pop();
          syncAll();
          const r = msg.res;
          console.log(`🏆🏆🏆 NEW WR: ${(r.finishF/1000).toFixed(3)}s | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(0)} | bankV=${r.minBankV.toFixed(0)} | leftZ=${r.minZLeft.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)}) | minY=${r.minY.toFixed(3)} | segs=${msg.segs.length}`);
          const rec = new ReplayRecorder();
          for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
          const vr = evalFullLap(sim0, car0, baseSnap, startPos, START_FRAME, msg.segs, MAX_FRAME, rec);
          if (vr.finishF > 0 && vr.minY >= 0.22) {
            const repStr = rec.serialize() + "\n";
            const name = `m4_pb_${(vr.finishF/1000).toFixed(3)}s.replay`;
            fs.writeFileSync(path.join(OUT_DIR, name), repStr);
            fs.writeFileSync(path.join(REPO, "runs", name), repStr);
            console.log(`  💾 SAVED VERIFIED WR -> runs/${name} (${(vr.finishF/1000).toFixed(3)}s, minY=${vr.minY.toFixed(3)})!!`);
          }
        }
      } else if (msg.type === "diverse") {
        const r = msg.res;
        tasPool.push({ segs: msg.segs, finishF: r.finishF, tasScore: msg.tasScore, leftZ: r.minZLeft, cp2V: r.cp2V });
        tasPool.sort((a, b) => b.tasScore - a.tasScore);
        if (tasPool.length > 6) tasPool.pop();
        syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_WORKERS) { console.log(`Finished! evals=${totalEvals} finishes=${totalFinishes} bestWR=${(bestFinishF/1000).toFixed(3)}s`); process.exit(0); }
      }
    });
    workers.push(w);
  }
}

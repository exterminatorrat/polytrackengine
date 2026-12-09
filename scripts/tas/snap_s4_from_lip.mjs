import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const S3_SEED = process.argv[2] || path.join(REPO, "runs/s3_climb/s3_eff15547_v265.2.replay");
const S4_DONOR = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.983s.replay");
const N_WORKERS = Number(process.argv[4] || 4); // 4 cores = ~75% MacBook
const DURATION_SEC = Number(process.argv[5] || 240);
const CUT_Z = Number(process.argv[6] ?? -52.0);
const MAX_FRAME = 22400;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractS4AfterLip(sim, carId, toggles) {
  sim.resetCar(carId);
  let startF = -1, px = 0, py = 0, pz = 0;
  for (let f = 0; f < MAX_FRAME; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (startF === -1 && s.nextCheckpointIndex >= 3 && s.position.z >= CUT_Z) {
      startF = f + 1; px = s.position.x; py = s.position.y; pz = s.position.z; break;
    }
  }
  let arc = 0, curM = -1;
  const segs = [];
  for (let f = startF; f < MAX_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curM) { if (curM !== -1) segs.push({ dEnd: arc, mask: curM }); curM = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - px, s.position.y - py, s.position.z - pz);
    px = s.position.x; py = s.position.y; pz = s.position.z;
    if (s.hasFinished) { segs.push({ dEnd: arc + 200, mask: curM }); break; }
  }
  return segs;
}

function snapPrefixToLip(sim, carId, toggles, cutZ = CUT_Z) {
  sim.resetCar(carId);
  let lipF = -1, lipPos = null, lipV = 0;
  for (let f = 0; f < 16500; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (lipF === -1 && s.nextCheckpointIndex >= 3 && s.position.z >= cutZ) {
      lipF = f + 1; lipPos = { ...s.position }; lipV = s.speedKmh; break;
    }
  }
  return { lipF, lipPos, lipV, baseSnap: sim.snapshot() };
}

function evalTail(sim, carId, baseSnap, lipPos, lipF, segs, cutoffF = MAX_FRAME, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = lipPos.x, py = lipPos.y, pz = lipPos.z;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, maxZ = -999, minX = 999;
  for (let f = lipF; f < cutoffF; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (z > maxZ) maxZ = z;
    if (z > 200 && x < minX) minX = x;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  // Progress score for snapping before first finish: reward high maxZ + furthest -x toward finish gate (-315, 280)
  const prog = maxZ + (minX < 999 ? Math.max(0, -150 - minX) * 2.0 : 0);
  return { finishF, finV, finZ, minY, maxZ, prog };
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

function mutateTail(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.42 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 9.0 : 1.0);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 650.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.65 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 6.0 : 0.8);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 10));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.82) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.80 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.92 && segs.length < 90) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.2) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 5][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 0.2;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].dEnd < prev + 0.08) segs[i].dEnd = prev + 0.08;
    prev = segs[i].dEnd;
  }
  segs[segs.length - 1].dEnd = Math.max(prev + 120, 650);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (!isMainThread) {
  const { wid, initSegs, s3Seed, cutZ, durationSec } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const s3T = ReplayRecorder.deserialize(fs.readFileSync(s3Seed, "utf8").trim());
  const { lipF, lipPos, baseSnap } = snapPrefixToLip(sim, carId, s3T, cutZ);

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  let pool = [initSegs];
  let bestFin = 99999;
  let bestProg = -999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; bestProg = msg.bestProg; }
  });

  const endTime = Date.now() + durationSec * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateTail(parent, rng() < 0.55 ? "macro" : "micro", rng);
    const cutoff = bestFin < 99999 ? bestFin + 80 : MAX_FRAME;
    const res = evalTail(sim, carId, baseSnap, lipPos, lipF, cand, cutoff);
    evals++;
    if (res.finishF > 0) {
      fins++;
      if (res.finishF < bestFin + 40) parentPort.postMessage({ type: "cand", segs: cand, res });
    } else if (bestFin === 99999 && res.prog > bestProg - 15) {
      parentPort.postMessage({ type: "cand", segs: cand, res });
    }
    if (evals % 250 === 0) {
      parentPort.postMessage({ type: "stat", evals, fins });
      evals = 0; fins = 0;
    }
  }
  parentPort.postMessage({ type: "done", evals, fins });
  process.exit(0);
}

// ===== MAIN THREAD =====
const sim0 = await PolyTrackSim.create(ASSET_DIR);
const track0 = sim0.loadTrackFile(TRACK_PATH);
const car0 = sim0.createCar(track0);
const s3T = ReplayRecorder.deserialize(fs.readFileSync(S3_SEED, "utf8").trim());
const s4T = ReplayRecorder.deserialize(fs.readFileSync(S4_DONOR, "utf8").trim());
const initSegs = extractS4AfterLip(sim0, car0, s4T);
const { lipF, lipPos, lipV, baseSnap } = snapPrefixToLip(sim0, car0, s3T);
const baseRes = evalTail(sim0, car0, baseSnap, lipPos, lipF, initSegs, MAX_FRAME);

console.log(`Snap & Shred S4 from High-Speed Lip (${N_WORKERS} cores = ~75% MacBook)`);
console.log(`  S3 Seed: ${path.basename(S3_SEED)} | lip=${(lipF / 1000).toFixed(3)}s @ ${lipV.toFixed(1)} km/h | ${initSegs.length} S4 segs`);
console.log(`  Initial splice: finish=${baseRes.finishF > 0 ? (baseRes.finishF / 1000).toFixed(3) + "s" : "DNF"} | maxZ=${baseRes.maxZ.toFixed(1)} | prog=${baseRes.prog.toFixed(1)}`);

let bestFin = baseRes.finishF > 0 ? baseRes.finishF : 99999;
let bestProg = baseRes.prog;
let pool = [{ segs: initSegs, res: baseRes }];

function saveWR(segs, expectedFin) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < lipF; f++) {
    const c = ReplayRecorder.getControlsAtFrame(s3T, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  const v = evalTail(sim0, car0, baseSnap, lipPos, lipF, segs, MAX_FRAME, rec);
  if (v.finishF > 0 && v.minY >= 0.22) {
    const str = rec.serialize() + "\n";
    const name = `m4_pb_${(v.finishF / 1000).toFixed(3)}s.replay`;
    fs.writeFileSync(path.join(REPO, "runs", name), str);
    if (v.finishF < 21983) {
      fs.writeFileSync(path.join(REPO, "replays/summer1_wr_latest.replay"), str);
      console.log(`  💾 SAVED NEW ALL-TIME WR -> runs/${name} & replays/summer1_wr_latest.replay!!`);
    } else {
      console.log(`  💾 Saved -> runs/${name}`);
    }
  }
}

const workers = [];
let totalEvals = 0, totalFins = 0, doneCount = 0;
const t0 = Date.now();
function broadcast() {
  const segsPool = pool.map(p => p.segs);
  for (const w of workers) w.postMessage({ type: "sync", pool: segsPool, bestFin, bestProg });
}

for (let i = 0; i < N_WORKERS; i++) {
  const w = new Worker(new URL(import.meta.url), {
    workerData: { wid: i, initSegs, s3Seed: S3_SEED, cutZ: CUT_Z, durationSec: DURATION_SEC },
  });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalFins += msg.fins;
      if (totalEvals % 1000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        console.log(`[${dt}s] evals=${totalEvals} (${rate}/s) fins=${totalFins} (${(100 * totalFins / totalEvals).toFixed(1)}%) | bestWR=${bestFin < 99999 ? (bestFin / 1000).toFixed(3) + "s" : "DNF (prog=" + bestProg.toFixed(1) + ")"}`);
      }
    } else if (msg.type === "cand") {
      const r = msg.res;
      let improved = false;
      if (r.finishF > 0) {
        if (bestFin === 99999) {
          pool = []; // drop all non-finishers immediately!
          console.log(`🎯 SNAPPED FIRST FINISH: ${(r.finishF / 1000).toFixed(3)}s @ ${r.finV.toFixed(1)} km/h | finZ=${r.finZ.toFixed(1)}`);
        }
        if (r.finishF < bestFin) {
          bestFin = r.finishF;
          improved = true;
          console.log(`🏆🏆🏆 NEW 265-LAUNCH WR: ${(r.finishF / 1000).toFixed(3)}s @ ${r.finV.toFixed(1)} km/h | finZ=${r.finZ.toFixed(1)} | minY=${r.minY.toFixed(3)}`);
          saveWR(msg.segs, r.finishF);
        }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 12) pool.length = 12;
      } else if (bestFin === 99999) {
        if (r.prog > bestProg) { bestProg = r.prog; improved = true; }
        pool.push({ segs: msg.segs, res: r });
        pool.sort((a, b) => b.res.prog - a.res.prog);
        if (pool.length > 12) pool.length = 12;
      }
      if (improved || totalFins % 25 === 0) broadcast();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalFins += msg.fins;
      doneCount++;
      if (doneCount === N_WORKERS) {
        console.log(`DONE | evals=${totalEvals} fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin / 1000).toFixed(3) + "s" : "DNF"}`);
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

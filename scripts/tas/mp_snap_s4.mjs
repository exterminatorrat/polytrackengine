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
const S3_SEED = process.argv[2] || path.join(REPO, "runs/mp_s3_global/best_mp_s3.replay");
const S4_DONOR = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.947s.replay");
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 180);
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
    } else if (r < 0.68 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 7.0 : 0.8);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.5 ? segs.length - 1 : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 6));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.84) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.7 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.93 && segs.length < 70) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.0) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9][Math.floor(rng() * 3)] });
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
  segs[segs.length - 1].dEnd = Math.max(prev + 120, 700);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (process.env.MP_SNAP_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const s3T = ReplayRecorder.deserialize(fs.readFileSync(S3_SEED, "utf8").trim());
  const donorT = ReplayRecorder.deserialize(fs.readFileSync(S4_DONOR, "utf8").trim());
  const donorSegs = extractS4AfterLip(sim, carId, donorT);
  const { lipF, lipPos, baseSnap } = snapPrefixToLip(sim, carId, s3T, CUT_Z);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [donorSegs];
  let bestFin = 99999, bestProg = -999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; bestProg = msg.bestProg; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateTail(parent, rng() < 0.55 ? "macro" : "fine", rng);
    const cutoff = bestFin < 99999 ? bestFin + 100 : MAX_FRAME;
    const res = evalTail(sim, carId, baseSnap, lipPos, lipF, cand, cutoff);
    evals++;
    if (res.finishF > 0) {
      fins++;
      if (res.finishF < bestFin + 40) process.send({ type: "cand", segs: cand, res });
    } else if (bestFin === 99999 && res.prog > bestProg - 25) {
      process.send({ type: "cand", segs: cand, res });
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const s3T = ReplayRecorder.deserialize(fs.readFileSync(S3_SEED, "utf8").trim());
  const donorT = ReplayRecorder.deserialize(fs.readFileSync(S4_DONOR, "utf8").trim());
  const donorSegs = extractS4AfterLip(sim0, car0, donorT);
  const { lipF, lipPos, lipV, baseSnap } = snapPrefixToLip(sim0, car0, s3T, CUT_Z);

  const initRes = evalTail(sim0, car0, baseSnap, lipPos, lipF, donorSegs, MAX_FRAME);
  console.log(`MP Snap S4 (${N_PROCS} OS processes) | S3=${path.basename(S3_SEED)} @ lip=${(lipF/1000).toFixed(3)}s (${lipV.toFixed(1)} km/h) | cutZ=${CUT_Z}`);
  console.log(`  Donor direct replay: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3) + "s @ " + initRes.finV.toFixed(1) : "DNF (prog=" + initRes.prog.toFixed(0) + ")"}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 99999;
  let bestProg = initRes.prog;
  let pool = [{ segs: donorSegs, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(segs) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < lipF; f++) {
      const c = ReplayRecorder.getControlsAtFrame(s3T, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalTail(sim0, car0, baseSnap, lipPos, lipF, segs, MAX_FRAME, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      fs.mkdirSync(path.join(REPO, "runs"), { recursive: true });
      const str = rec.serialize() + "\n";
      const name = `snapped_s4_${(v.finishF / 1000).toFixed(3)}s.replay`;
      fs.writeFileSync(path.join(REPO, "runs", name), str);
      fs.writeFileSync(path.join(REPO, "runs/best_snapped_s4.replay"), str);
      console.log(`  💾 Saved -> runs/${name}`);
    }
  }

  if (initRes.finishF > 0) saveWR(donorSegs);

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestFin, bestProg }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_SNAP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3) + "s" : "DNF (prog=" + bestProg.toFixed(0) + ")"}`);
        }
      } else if (msg.type === "cand") {
        const r = msg.res;
        let improved = false;
        if (r.finishF > 0) {
          if (bestFin === 99999) {
            pool = [];
            console.log(`🎯 FIRST SNAPPED FINISH: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
          }
          if (r.finishF < bestFin) {
            bestFin = r.finishF; improved = true;
            console.log(`🏆🏆🏆 NEW SNAPPED PB: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
            saveWR(msg.segs);
          }
          pool.push({ segs: msg.segs, res: r });
          pool.sort((a, b) => a.res.finishF - b.res.finishF);
          if (pool.length > 14) pool.length = 14;
        } else if (bestFin === 99999) {
          if (r.prog > bestProg) { bestProg = r.prog; improved = true; }
          pool.push({ segs: msg.segs, res: r });
          pool.sort((a, b) => b.res.prog - a.res.prog);
          if (pool.length > 14) pool.length = 14;
        }
        if (improved || totalFins % 35 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3) + "s" : "DNF"}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

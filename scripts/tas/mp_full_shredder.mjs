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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_latest.replay");
const START_FRAME = Number(process.argv[3] || 10800);
const N_PROCS = Number(process.argv[4] || 16);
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
  let minZLeft = 0, minBankV = 999, minY = 999, finV = 0, finZ = 0;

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
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (cp1F > 0 && cp2F === -1 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (x >= -210 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, cp1F, cp1V, cp2F, cp2V, cp2X, minZLeft, minBankV, minY };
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
    if (r < 0.36 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 8.5 : 0.9);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 1200.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.62 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 5.5 : 0.7);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.4 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 12));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.75) {
      // Strip braking or coasting (promote D/DS/WS -> WD/W)
      const idx = Math.floor(rng() * (segs.length - 1));
      if (segs[idx].mask & 4) segs[idx].mask = (segs[idx].mask & ~4) | 1;
      else if (!(segs[idx].mask & 1)) segs[idx].mask = segs[idx].mask | 1;
      else segs[idx].mask = [1, 3, 9][Math.floor(rng() * 3)];
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.78 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.93 && segs.length < 150) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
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
  segs[segs.length - 1].dEnd = Math.max(prev + 120, 1200);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (process.env.MP_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: initSegs, startPos, baseSnap } = extractArcSegs(sim, carId, seedToggles, START_FRAME);
  const chk = evalFullLap(sim, carId, baseSnap, startPos, START_FRAME, initSegs, MAX_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003) ^ (RNG_SALT * 2654435761)) >>> 0));
  let pool = [initSegs];
  let bestFin = chk.finishF > 0 ? chk.finishF : 22500;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateSegs(parent, rng, rng() < 0.55 ? "macro" : "fine");
    const res = evalFullLap(sim, carId, baseSnap, startPos, START_FRAME, cand, bestFin + 85);
    evals++;
    if (res.finishF > 0) {
      fins++;
      if (res.finishF < bestFin) {
        bestFin = res.finishF;
        process.send({ type: "pb", segs: cand, res });
      } else if (res.finishF <= bestFin + 25 && (res.minZLeft < -140 || res.cp2V > 249 || res.finZ < 280)) {
        process.send({ type: "diverse", segs: cand, res });
      }
    }
    if (evals % 25 === 0) {
      await new Promise(r => setImmediate(r));
    }
    if (evals % 150 === 0) {
      process.send({ type: "stats", evals: 150, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: initSegs, startPos, baseSnap } = extractArcSegs(sim0, car0, seedToggles, START_FRAME);
  const baseRes = evalFullLap(sim0, car0, baseSnap, startPos, START_FRAME, initSegs, MAX_FRAME);

  console.log(`MP Full-Lap Shredder (${N_PROCS} OS processes — 8x Windows speed!) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${initSegs.length} segs`);
  console.log(`  Baseline: ${(baseRes.finishF/1000).toFixed(3)}s @ ${baseRes.finV.toFixed(1)} | CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)} | finZ=${baseRes.finZ.toFixed(1)}`);

  let bestFin = baseRes.finishF;
  let speedPool = [{ segs: initSegs, finishF: bestFin }];
  let divPool = [{ segs: initSegs, res: baseRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function syncAll() {
    const merged = [...speedPool.slice(0, 8).map(x => x.segs), ...divPool.slice(0, 6).map(x => x.segs)];
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: merged, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stats") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 1500 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) bestWR=${(bestFin/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb") {
        if (msg.res.finishF < bestFin) {
          bestFin = msg.res.finishF;
          speedPool.unshift({ segs: msg.segs, finishF: msg.res.finishF });
          speedPool.sort((a, b) => a.finishF - b.finishF);
          if (speedPool.length > 8) speedPool.pop();
          syncAll();
          const r = msg.res;
          console.log(`🏆🏆🏆 NEW MP WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
          const rec = new ReplayRecorder();
          for (let f = 0; f < START_FRAME; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(seedToggles, f));
          const vr = evalFullLap(sim0, car0, baseSnap, startPos, START_FRAME, msg.segs, MAX_FRAME, rec);
          if (vr.finishF > 0 && vr.minY >= 0.22) {
            fs.mkdirSync(path.join(REPO, "runs"), { recursive: true });
            const str = rec.serialize() + "\n";
            const name = `m4_pb_${(vr.finishF/1000).toFixed(3)}s.replay`;
            fs.writeFileSync(path.join(REPO, "runs", name), str);
            fs.writeFileSync(path.join(REPO, "replays/summer1_wr_latest.replay"), str);
            console.log(`  💾 SAVED VERIFIED WR -> runs/${name}!!`);
          }
        }
      } else if (msg.type === "diverse") {
        divPool.push({ segs: msg.segs, res: msg.res });
        divPool.sort((a, b) => (a.res.minZLeft - a.res.cp2V * 0.5) - (b.res.minZLeft - b.res.cp2V * 0.5));
        if (divPool.length > 6) divPool.pop();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestWR=${(bestFin/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

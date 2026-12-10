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

// CLI: node scripts/tas/mp_s3_arc_land.mjs <seedReplay> <startF> <nProcs> <seconds> [outTag]
// Arc-Length (dEnd) U-Turn + PPO Brake-Stripper + Left-Wall Hug (z=-144.8) + Closed-Loop Final Deck (ZERO proxy exploits!)
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const START_FRAME = Number(process.argv[3] || 8900);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const OUT_TAG = process.argv[6] || "arc_cl";
const OUT_DIR = path.join(REPO, "runs/mp_s3_arc_cl", OUT_TAG);
const MAX_FIN_F = 22500;

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8, 4, 6];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractFinalDeckSpine(sim, carId) {
  const wrPath = path.join(REPO, "replays/summer1_wr_21.909s.replay");
  const rWR = ReplayRecorder.deserialize(fs.readFileSync(wrPath, "utf8").trim());
  sim.resetCar(carId);
  const spine = [];
  for (let f = 0; f < 21909; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(rWR, f), 1);
    if (f >= 18450 && f % 25 === 0) spine.push({ x: s.position.x, z: s.position.z });
  }
  spine.push({ x: -315, z: 283 });
  return spine;
}

function extractS3Segs(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < 19000; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 3 && s.position.z >= 146.0) {
      if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
      break;
    }
  }
  const lastArc = segs.length > 0 ? segs[segs.length - 1].dEnd : arc;
  if (segs.length === 0 && curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
  segs.push({ dEnd: lastArc + 450, mask: 1 });
  return { segs, startPos, baseSnap };
}

function evalArcCL(sim, carId, spine, baseSnap, startPos, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, cp2F = -1, cp2V = 0;
  let minZLeft = 0, minY = 999, x176 = 0, v176 = 0;
  let closedLoop = false, errS = 0, dir = 0, spIdx = 0;
  let finF = -1, finV = 0;

  for (let f = startF; f < MAX_FIN_F; f++) {
    let c;
    if (!closedLoop) {
      while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
      c = maskToCtrl(segs[si].mask);
    } else {
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    }
    const s = sim.step(carId, c, 1, MAX_FIN_F);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (!closedLoop) arc += Math.hypot(x - px, y - py, z - pz);

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp1F > 0 && x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }

    if (!closedLoop && cp2F > 0 && z >= 146 && y < 27) {
      closedLoop = true;
      spIdx = 0; errS = 0; dir = 0;
    }
    if (closedLoop && x176 === 0 && z >= 176) {
      x176 = x; v176 = s.speedKmh;
    }
    if (closedLoop && f % 2 === 0) {
      const vx = x - px, vz = z - pz, vn = Math.hypot(vx, vz) || 1;
      const fx = vx / vn, fz = vz / vn, rx = -fz, rz = fx;
      while (spIdx < spine.length - 2 && Math.hypot(spine[spIdx].x - x, spine[spIdx].z - z) < 34) spIdx++;
      const tx = spine[spIdx].x - x, tz = spine[spIdx].z - z, tn = Math.hypot(tx, tz) || 1;
      const u = Math.max(-1, Math.min(1, ((tx * rx + tz * rz) / tn) * 1.9));
      errS += u;
      if (errS >= 0.5) { dir = 1; errS -= 1; } else if (errS <= -0.5) { dir = -1; errS += 1; } else dir = 0;
    }
    px = x; py = y; pz = z;
    if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
  }

  return { cp1F, cp2F, cp2V, finF, finV, minZLeft, x176, v176, minY };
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

function mutateS3(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.34 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 9.0 : 0.9);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 700.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.58 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 7.0 : 0.8);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.45 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 14));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.76) {
      const slowIdxs = [];
      for (let i = 0; i < segs.length - 1; i++) if ((segs[i].mask & 4) || !(segs[i].mask & 1)) slowIdxs.push(i);
      if (slowIdxs.length > 0) {
        const idx = slowIdxs[Math.floor(rng() * slowIdxs.length)];
        if (rng() < 0.55) {
          segs[idx].mask = (segs[idx].mask & ~4) | 1;
        } else {
          const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
          const shrink = Math.min((segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), 5.0);
          if (shrink > 0.1) for (let k = idx; k < segs.length - 1; k++) segs[k].dEnd -= shrink;
        }
      } else {
        const idx = Math.floor(rng() * (segs.length - 1));
        segs[idx].mask = rng() < 0.6 ? 1 : 3;
      }
    } else if (r < 0.86) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.85 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.94 && segs.length < 110) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
      if (segs[idx].dEnd - prevD > 1.0) {
        segs.splice(idx, 0, { dEnd: prevD + (segs[idx].dEnd - prevD) * (0.2 + rng() * 0.6), mask: [1, 3, 9, 6][Math.floor(rng() * 4)] });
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
  segs[segs.length - 1].dEnd = Math.max(prev + 450, 950);
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

if (process.env.MP_WORKER === "1") {
  process.on("error", () => {});
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const spine = extractFinalDeckSpine(sim, carId);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim, carId, toggles, START_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [seedSegs];
  let bestFin = 22500;
  let running = true;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
    else if (msg.type === "stop") { running = false; process.exit(0); }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (running && Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateS3(parent, rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalArcCL(sim, carId, spine, baseSnap, startPos, START_FRAME, cand);
    evals++;
    if (res.finF > 0 && res.minY >= 0.22) {
      hits++;
      if (res.finF <= bestFin + 30 || res.minZLeft < -142.0 || res.cp2F < 14680 || res.x176 < -140.0) {
        try { process.send({ type: "hit", segs: cand, res }); } catch {}
      }
    }
    if (evals % 25 === 0) {
      try { process.send({ type: "hb", evals: 25, hits }); } catch {}
      hits = 0;
      await new Promise(r => setImmediate(r));
    }
  }
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const spine0 = extractFinalDeckSpine(sim0, car0);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim0, car0, toggles, START_FRAME);
  const baseRes = evalArcCL(sim0, car0, spine0, baseSnap, startPos, START_FRAME, seedSegs);

  console.log(`=== Arc-Length U-Turn + Wall-Hug + Closed-Loop-S4 (${N_PROCS} procs) | f=${START_FRAME} | ${DURATION_SEC}s ===`);
  console.log(`  Seed=${path.basename(SEED_PATH)} | Segs=${seedSegs.length} | CL-Base=${baseRes.finF>0?(baseRes.finF/1000).toFixed(3)+"s @ "+baseRes.finV.toFixed(1):"DNF"} | CP1=${(baseRes.cp1F/1000).toFixed(3)}s CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)} x176=${baseRes.x176.toFixed(1)} v176=${baseRes.v176.toFixed(1)}`);

  let bestFin = baseRes.finF > 0 ? baseRes.finF : 22500;
  let poolEntries = [{ segs: seedSegs, res: baseRes }];

  function saveReplay(segs, fname) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalArcCL(sim0, car0, spine0, baseSnap, startPos, START_FRAME, segs, rec);
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, "best_arc_cl.replay"), str);
  }

  function rebuildPool() {
    const valid = poolEntries.filter(e => e.res.finF > 0);
    if (valid.length === 0) return;
    const byFin = [...valid].sort((a, b) => a.res.finF - b.res.finF).slice(0, 8);
    const byZ = [...valid].sort((a, b) => a.res.minZLeft - b.res.minZLeft).slice(0, 4);
    const byX = [...valid].sort((a, b) => a.res.x176 - b.res.x176).slice(0, 4);
    const byCP2 = [...valid].sort((a, b) => (a.res.cp2F || 99999) - (b.res.cp2F || 99999)).slice(0, 4);
    const seen = new Set();
    const next = [];
    for (const e of [...byFin, ...byZ, ...byX, ...byCP2]) {
      const key = `${e.res.finF}_${Math.round(e.res.minZLeft*10)}_${Math.round(e.res.x176*10)}`;
      if (!seen.has(key)) { seen.add(key); next.push(e); }
    }
    poolEntries = next.slice(0, 18);
  }

  const workers = [];
  let totalEvals = 0, totalHits = 0;
  const t0 = Date.now();

  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_WORKER: "1", MP_WID: String(i + 1) },
    });
    w.on("error", () => {});
    w.on("message", (msg) => {
      if (msg.type === "hb") { totalEvals += msg.evals; totalHits += msg.hits; }
      else if (msg.type === "hit") {
        poolEntries.push({ segs: msg.segs, res: msg.res });
        if (msg.res.finF < bestFin) {
          bestFin = msg.res.finF;
          const dt = ((Date.now() - t0) / 1000).toFixed(1);
          const r = msg.res;
          console.log(`🏆🚀 [${dt}s | ${totalEvals} evals] NEW ARC-CL WR: ${(bestFin/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} x176=${r.x176.toFixed(1)} v176=${r.v176.toFixed(1)} | segs=${msg.segs.length}`);
          saveReplay(msg.segs, `arc_cl_${(bestFin/1000).toFixed(3)}s.replay`);
        }
        if (poolEntries.length > 40) rebuildPool();
      }
    });
    workers.push(w);
  }

  const timer = setInterval(() => {
    rebuildPool();
    const pool = poolEntries.map(e => e.segs);
    for (const w of workers) { try { w.send({ type: "sync", pool, bestFin }); } catch {} }
    const dt = (Date.now() - t0) / 1000;
    const minZ = Math.min(...poolEntries.map(e => e.res.minZLeft));
    const minCP2 = Math.min(...poolEntries.map(e => e.res.cp2F > 0 ? e.res.cp2F : 99999));
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals/Math.max(1,dt)).toFixed(0)}/s] evals=${totalEvals} fins=${totalHits} (${(100*totalHits/Math.max(1,totalEvals)).toFixed(1)}%) | bestCL=${(bestFin/1000).toFixed(3)}s | minZ=${minZ.toFixed(1)} | minCP2=${minCP2<99999?(minCP2/1000).toFixed(3)+"s":"--"}`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`ARC-CL DONE in ${dt.toFixed(1)}s | bestCL=${(bestFin/1000).toFixed(3)}s`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

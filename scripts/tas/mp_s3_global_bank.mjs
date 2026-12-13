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
const START_FRAME = Number(process.argv[3] || 9100); // before CP1 late-brake -> strips BOTH pre-CP1 braking AND first-half bank PPO coasting!
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const MAX_LAUNCH_F = 16050;
const OUT_DIR = path.join(REPO, "runs/mp_s3_bank");

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8, 4, 6];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractS3Segs(sim, carId, toggles, startF) {
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(toggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 3 && s.position.z >= -25.0) {
      segs.push({ dEnd: arc + 120, mask: curMask });
      break;
    }
  }
  return { segs, startPos, baseSnap };
}

function evalS3(sim, carId, baseSnap, startPos, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, cp1V = 0, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0;
  let minBankV = 999, minZLeft = 0, minY = 999;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_LAUNCH_F);
    if (recordRec) recordRec.recordFrame(c);
    const x = s.position.x, y = s.position.y, z = s.position.z;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (cp1F > 0 && cp2F === -1 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;
    if (cp1F > 0 && x >= -210 && x <= -165 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (cp2F > 0 && z >= -25.0) {
      if (x >= -105.5 && x <= -86.0 && y >= 11.5) { launchF = f + 1; launchV = s.speedKmh; launchX = x; }
      break;
    }
  }
  const effLaunch = launchF > 0 ? launchF - (launchV - 267.6) * 7.5 : 99999;
  return { cp1F, cp1V, cp2F, cp2V, cp2X, launchF, launchV, launchX, minBankV, minZLeft, minY, effLaunch };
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
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 8.0 : 0.85);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 650.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.58 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 6.0 : 0.75);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.45 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 14));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.76) {
      // Aggressive PPO brake/coast stripper: turn D/DS/WS into WD/W!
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
      segs[idx].mask = rng() < 0.8 ? [1, 3, 9, 5][Math.floor(rng() * 4)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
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
  segs[segs.length - 1].dEnd = Math.max(prev + 120, 650);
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
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim, carId, toggles, START_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [seedSegs];
  let bestEff = 99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateS3(parent, rng() < 0.55 ? "macro" : "micro", rng);
    const res = evalS3(sim, carId, baseSnap, startPos, START_FRAME, cand);
    evals++;
    if (res.launchF > 0) {
      hits++;
      if (res.effLaunch < bestEff + 45 || res.launchV > 270 || res.minBankV > 196 || res.cp2F < 14700) {
        process.send({ type: "hit", segs: cand, res });
      }
    }
    if (evals % 25 === 0) {
      await new Promise(r => setImmediate(r));
    }
    if (evals % 250 === 0) {
      process.send({ type: "stat", evals: 250, hits });
      hits = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim0, car0, seedToggles, START_FRAME);
  const baseRes = evalS3(sim0, car0, baseSnap, startPos, START_FRAME, seedSegs);

  console.log(`MP S3 Global Bank & Wall-Hug Climber (${N_PROCS} OS processes!) | f=${START_FRAME} | ${seedSegs.length} segs`);
  console.log(
    `  Baseline: eff=${baseRes.effLaunch.toFixed(1)} | launch=${(baseRes.launchF / 1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)}` +
    ` | CP2=${(baseRes.cp2F / 1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | CP1=${(baseRes.cp1F / 1000).toFixed(3)}s@${baseRes.cp1V.toFixed(1)} | bankV=${baseRes.minBankV.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)}`
  );

  let bestEff = baseRes.effLaunch, bestRes = baseRes;
  let bestLaunchV = baseRes.launchV, bestCp2F = baseRes.cp2F, bestBankV = baseRes.minBankV, bestLeftZ = baseRes.minZLeft;
  let pool = [{ segs: seedSegs, res: baseRes }];
  const procs = [];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();

  function saveS3(segs, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
      sim0.step(car0, c, 1);
      rec.recordFrame(c);
    }
    evalS3(sim0, car0, baseSnap, startPos, START_FRAME, segs, rec);
    const wCtrl = { up: true, down: false, left: false, right: false, reset: false };
    for (let f = 0; f < 300; f++) { sim0.step(car0, wCtrl, 1); rec.recordFrame(wCtrl); }
    fs.writeFileSync(path.join(OUT_DIR, `s3_${tag}.replay`), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_mp_s3.replay"), rec.serialize());
  }

  function rebuildPool(item) {
    pool.push(item);
    const keep = new Map();
    const addTop = (arr, k) => {
      for (const x of arr.slice(0, k)) {
        const key = `${x.res.launchF}_${x.res.launchV.toFixed(2)}_${x.res.cp2F}`;
        if (!keep.has(key)) keep.set(key, x);
      }
    };
    addTop([...pool].sort((a, b) => a.res.effLaunch - b.res.effLaunch), 12);
    addTop([...pool].sort((a, b) => b.res.launchV - a.res.launchV), 4);
    addTop([...pool].sort((a, b) => a.res.cp2F - b.res.cp2F), 4);
    addTop([...pool].sort((a, b) => b.res.minBankV - a.res.minBankV), 4);
    addTop([...pool].sort((a, b) => a.res.minZLeft - b.res.minZLeft), 2);
    pool = Array.from(keep.values());
  }

  function syncAll() {
    const segsPool = pool.map(p => p.segs);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: segsPool, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(
            `[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%)` +
            ` | bestEff=${bestEff.toFixed(1)} | launch=${(bestRes.launchF/1000).toFixed(3)}s@${bestRes.launchV.toFixed(1)}` +
            ` | maxV=${bestLaunchV.toFixed(1)} | bestCP2=${(bestCp2F/1000).toFixed(3)}s | maxBankV=${bestBankV.toFixed(1)} | leftZ=${bestLeftZ.toFixed(1)}`
          );
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.launchV > bestLaunchV) bestLaunchV = r.launchV;
        if (r.cp2F > 0 && r.cp2F < bestCp2F && r.launchV >= 255) {
          bestCp2F = r.cp2F; improved = true;
          saveS3(msg.segs, `cp2_${(r.cp2F/1000).toFixed(3)}s_v${r.launchV.toFixed(1)}`);
          fs.copyFileSync(path.join(OUT_DIR, "best_mp_s3.replay"), path.join(OUT_DIR, "best_mp_cp2.replay"));
          console.log(
            `⚡⚡⚡ NEW MP CP2 PB: ${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | eff=${r.effLaunch.toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)}`
          );
        }
        if (r.minBankV < 900 && r.minBankV > bestBankV) bestBankV = r.minBankV;
        if (r.minZLeft < bestLeftZ) bestLeftZ = r.minZLeft;
        if (r.effLaunch < bestEff - 0.5) {
          bestEff = r.effLaunch; bestRes = r; improved = true;
          saveS3(msg.segs, `eff${Math.round(r.effLaunch)}_v${r.launchV.toFixed(1)}`);
          console.log(
            `★★★ NEW MP S3 EFF: ${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)}` +
            ` | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)})` +
            ` | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minBankV.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)}`
          );
        }
        rebuildPool({ segs: msg.segs, res: r });
        if (improved || totalHits % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} | bestEff=${bestEff.toFixed(1)}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

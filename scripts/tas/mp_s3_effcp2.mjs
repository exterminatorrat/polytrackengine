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

// CLI: node scripts/tas/mp_s3_effcp2.mjs <seedReplay> <startF> <nProcs> <seconds> [outTag]
// Pure Arc-Length (dEnd) U-Turn + PPO Brake-Stripper + Left-Wall Hug (z=-144.8) minimizing:
//   effCP2 = cp2F - (cp2V - 248.0) * 15.0  (21.909s baseline = 14726.5; TAS WR 21.824s ~ 14605!)
// Plus requires clean Jump-2 ramp climb to z >= -25 (launchV >= 265 km/h)!
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const OPENER_PATH = process.env.OPENER_PATH || SEED_PATH;
const START_FRAME = Number(process.argv[3] || 8900);
const OPENER_START_FRAME = Number(process.env.OPENER_START_FRAME || START_FRAME);
const N_PROCS = Number(process.argv[4] || 16);
const DURATION_SEC = Number(process.argv[5] || 300);
const OUT_TAG = process.argv[6] || "effcp2";
const OUT_DIR = path.join(REPO, "runs/mp_s3_effcp2", OUT_TAG);
const MAX_LAUNCH_F = 16000;

// FULL_LAP=1 scores candidates by their real finish frame with the seed's Jump-2 + Final Deck tail
// held fixed, instead of the effCP2 proxy. This is what couples CP2 exit speed to deck air time:
// the proxy cannot see that 4 km/h at CP3 is worth ~90ms in the 45%-airborne final section.
const FULL_LAP = process.env.FULL_LAP === "1";
// PERTURB=N adds N extra evaluations of the same candidate with jittered segment boundaries and
// breeds on the worst case, so surviving lines are transferable across boundary states.
const PERTURB = Math.max(0, Number(process.env.PERTURB || 0));
const PERTURB_AMP = Number(process.env.PERTURB_AMP || 0.12);
const MAX_LAP_F = 24000;
// CONTACT_BIAS=1 scores full-lap finish plus a penalty for not reaching deep enough into the U-turn
// bowl, so the search looks for a contact line that is fast to CP3 *and* exits low/deep-left -- the
// one combination the 708-lap archive never contains.
const CONTACT_BIAS = process.env.CONTACT_BIAS === "1";
const CONTACT_TARGET_Z = Number(process.env.CONTACT_TARGET_Z || -141.5);
const CONTACT_WEIGHT = Number(process.env.CONTACT_WEIGHT || 8.0);

const VALID_MASKS = [1, 3, 9, 5, 7, 13, 0, 2, 8, 4, 6];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

// Score a candidate, then (PERTURB=N) re-score it under N jittered timings and keep the worst.
// Robust lines survive boundary-state error, which is what makes block splicing possible at all.
function evalCandidate(sim, carId, baseSnap, startPos, startF, segs, seedToggles, rng) {
  const base = evalEffCP2(sim, carId, baseSnap, startPos, startF, segs, null, seedToggles);
  if (PERTURB <= 0 || base.effCP2 >= 99999) return base;
  let worst = base.finF > 0 ? base.finF : 99999;
  for (let i = 0; i < PERTURB; i++) {
    const jittered = jitterSegs(segs, rng, PERTURB_AMP);
    const r = evalEffCP2(sim, carId, baseSnap, startPos, startF, jittered, null, seedToggles);
    const f = r.effCP2 >= 99999 ? 99999 : r.finF;
    if (f > worst) worst = f;
  }
  return { ...base, effCP2: worst };
}

function extractS3Segs(sim, carId, seedToggles, openerToggles, startF) {
  sim.resetCar(carId);
  let prevX = 0, prevY = 0, prevZ = 0, arc = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const segs = [];
  let curMask = -1;
  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    const m = ctrlToMask(c);
    if (m !== curMask) { if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask }); curMask = m; }
    const s = sim.step(carId, c, 1);
    arc += Math.hypot(s.position.x - prevX, s.position.y - prevY, s.position.z - prevZ);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
    if (s.nextCheckpointIndex >= 3 && s.position.z >= -25.0) {
      if (curMask !== -1) segs.push({ dEnd: arc, mask: curMask });
      break;
    }
  }
  const lastArc = segs.length > 0 ? segs[segs.length - 1].dEnd : arc;
  segs.push({ dEnd: lastArc + 150, mask: 1 });

  sim.resetCar(carId);
  for (let f = 0; f < OPENER_START_FRAME; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerToggles, f), 1);
    prevX = s.position.x; prevY = s.position.y; prevZ = s.position.z;
  }
  const startPos = { x: prevX, y: prevY, z: prevZ };
  const baseSnap = sim.snapshot();
  return { segs, startPos, baseSnap };
}

function evalEffCP2(sim, carId, baseSnap, startPos, startF, segs, recordRec = null, seedToggles = null) {
  sim.restore(baseSnap);
  let si = 0, arc = 0, px = startPos.x, py = startPos.y, pz = startPos.z;
  let cp1F = -1, cp2F = -1, cp2V = 0, cp2X = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999;
  let minZUturn = 0;
  let endF = -1;
  let finF = -1, finV = 0;

  for (let f = startF; f < MAX_LAUNCH_F; f++) {
    while (si < segs.length - 1 && arc >= segs[si].dEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_LAP_F);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    const vx = (x - px) * 1000;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;

    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) { endF = -f - 1; break; }
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
    if (cp1F > 0 && x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
    if (cp1F > 0 && s.nextCheckpointIndex < 3 && z < minZUturn) minZUturn = z;
    if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; cp2X = x; }
    if (cp2F > 0 && z >= -25.0) {
      if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
        launchF = f + 1;
        launchV = s.speedKmh;
        launchX = x;
        launchVx = vx;
      }
      endF = f + 1;
      break;
    }
  }

  // FULL_LAP: ride the seed's Jump-2 + Final Deck from the lip to the finish line.
  if (FULL_LAP && seedToggles && endF > 0) {
    for (let f = endF; f < MAX_LAP_F; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
      const s = sim.step(carId, c, 1, MAX_LAP_F);
      if (recordRec) recordRec.recordFrame(c);
      if (s.position.y < minY) minY = s.position.y;
      if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
    }
  }

  // Exact empirically calibrated full-lap finish predictor (matches 21.909s, 21.960s, and 22.000s to ~20ms!):
  // 21.909s baseline: cp2F=14725, cp2V=247.9, launchV=266.9, projX=-149.8 -> predFin = 21909!
  const wallPen = process.env.WALL_HUG === "1" ? Math.max(0, minZLeft - (-144.4)) * 5.0 : 0;
  const projX = launchX + 3.5 * launchVx;
  const aimPen = process.env.AIM_LEFT === "1" ? (Math.max(-155.5, projX) - (-150.0)) * 7.5 : 0;
  const proxyFit = (launchF > 0 && launchV >= 245.0 && minY >= 0.22)
    ? cp2F + 7184.0 - (cp2V - 248.0) * 6.0 - (launchV - 267.0) * 3.5 + wallPen + aimPen
    : 99999;
  let effCP2 = FULL_LAP ? (finF > 0 && minY >= 0.22 ? finF : 99999) : proxyFit;
  if (CONTACT_BIAS && effCP2 < 99999) {
    effCP2 += Math.max(0, minZUturn - CONTACT_TARGET_Z) * CONTACT_WEIGHT;
  }
  return { cp1F, cp2F, cp2V, cp2X, launchF, launchV, launchX, launchVx, projX, minZLeft, minZUturn, minY, finF, finV, effCP2 };
}

function jitterSegs(segs, rng, amp) {
  const out = segs.map((s) => ({ ...s }));
  const n = Math.max(1, Math.min(4, Math.max(1, out.length - 2)));
  for (let k = 0; k < n; k++) {
    const i = Math.floor(rng() * (out.length - 1));
    const lo = i === 0 ? 0.5 : out[i - 1].dEnd + 0.08;
    const hi = out[i + 1] ? out[i + 1].dEnd - 0.08 : 650;
    if (hi > lo) out[i].dEnd = Math.max(lo, Math.min(hi, out[i].dEnd + (rng() * 2 - 1) * amp));
  }
  return out;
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

function crossoverS3(a, b, rng) {
  const dSplit = 60 + rng() * 340;
  const out = [];
  for (const s of a) {
    if (s.dEnd < dSplit) out.push({ ...s });
    else { out.push({ dEnd: dSplit, mask: s.mask }); break; }
  }
  for (const s of b) {
    if (s.dEnd > dSplit + 0.2) out.push({ ...s });
  }
  if (out.length < 2) return a.map(s => ({ ...s }));
  const clean = [];
  for (const s of out) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].dEnd = s.dEnd;
    else clean.push(s);
  }
  return clean;
}

function mutateS3(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.30 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 9.0 : 0.85);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      const hi = idx === segs.length - 2 ? 650.0 : segs[idx + 1].dEnd - 0.08;
      if (hi > lo) segs[idx].dEnd = Math.max(lo, Math.min(hi, segs[idx].dEnd + dd));
    } else if (r < 0.50 && segs.length > 4) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const dd = (rng() * 2 - 1) * (mode === "macro" ? 7.0 : 0.75);
      const lo = idx === 0 ? 0.5 : segs[idx - 1].dEnd + 0.08;
      if (segs[idx].dEnd + dd > lo) {
        const endK = rng() < 0.45 ? (segs.length - 1) : Math.min(segs.length - 1, idx + 2 + Math.floor(rng() * 14));
        for (let k = idx; k < endK; k++) segs[k].dEnd += dd;
      }
    } else if (r < 0.65 && segs.length < 110) {
      // Micro-PWM tap insertion: insert a short 0.6-4.5m micro-steering tap (W inside WD/WA or WD/WA inside W)
      const longIdxs = [];
      for (let i = 0; i < segs.length - 1; i++) {
        const prevD = i === 0 ? 0 : segs[i - 1].dEnd;
        if (segs[i].dEnd - prevD > 6.0) longIdxs.push(i);
      }
      if (longIdxs.length > 0) {
        const idx = longIdxs[Math.floor(rng() * longIdxs.length)];
        const prevD = idx === 0 ? 0 : segs[idx - 1].dEnd;
        const len = segs[idx].dEnd - prevD;
        const tapLen = Math.min(len * 0.4, 0.6 + rng() * 4.0);
        const tapStart = prevD + rng() * (len - tapLen - 0.4) + 0.2;
        const origMask = segs[idx].mask;
        const tapMask = origMask === 1 ? (rng() < 0.65 ? 3 : 9) : 1;
        segs.splice(idx, 1,
          { dEnd: tapStart, mask: origMask },
          { dEnd: tapStart + tapLen, mask: tapMask },
          { dEnd: segs[idx].dEnd, mask: origMask }
        );
      }
    } else if (r < 0.78) {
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
      const preferred = CONTACT_BIAS ? [1, 9, 13, 3] : [1, 3, 9, 5];
      segs[idx].mask = rng() < 0.85 ? preferred[Math.floor(rng() * preferred.length)] : VALID_MASKS[Math.floor(rng() * VALID_MASKS.length)];
    } else if (r < 0.94 && segs.length < 90) {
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
  segs[segs.length - 1].dEnd = Math.max(prev + 150, 650);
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
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const openerToggles = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim, carId, toggles, openerToggles, START_FRAME);

  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));
  let pool = [seedSegs];
  let bestEff = 99999;
  let running = true;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestEff = msg.bestEff; }
    else if (msg.type === "stop") { running = false; process.exit(0); }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (running && Date.now() < endTime) {
    let cand;
    if (pool.length >= 2 && rng() < 0.22) {
      const a = pool[Math.floor(rng() * pool.length)];
      const b = pool[Math.floor(rng() * pool.length)];
      cand = mutateS3(crossoverS3(a, b, rng), "micro", rng);
    } else {
      const parent = pool[Math.floor(rng() * pool.length)];
      cand = mutateS3(parent, rng() < 0.50 ? "macro" : "micro", rng);
    }
    const res = evalCandidate(sim, carId, baseSnap, startPos, OPENER_START_FRAME, cand, toggles, rng);
    evals++;
    if (res.launchF > 0 && res.minY >= 0.22) {
      hits++;
      if (FULL_LAP ? res.effCP2 < bestEff + 40 : (res.effCP2 < bestEff + 35 || res.minZLeft < -142.5 || res.cp2V > 250.0 || res.cp2F < 14680)) {
        try { process.send({ type: "hit", segs: cand, res }); } catch {}
      }
    }
    if (evals % 40 === 0) {
      try { process.send({ type: "hb", evals: 40, hits }); } catch {}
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
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const openerToggles = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const { segs: seedSegs, startPos, baseSnap } = extractS3Segs(sim0, car0, toggles, openerToggles, START_FRAME);
  const baseRes = evalEffCP2(sim0, car0, baseSnap, startPos, OPENER_START_FRAME, seedSegs, null, toggles);

  const FIT_NAME = FULL_LAP ? "finish" : "effCP2";
  console.log(`=== Arc-Length S3 (${N_PROCS} procs) | seedF=${START_FRAME} openerF=${OPENER_START_FRAME} | ${DURATION_SEC}s | objective=${FIT_NAME}${PERTURB > 0 ? ` x${1 + PERTURB} (perturb ${PERTURB_AMP}m)` : ""} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | Seed=${path.basename(SEED_PATH)} | Segs=${seedSegs.length} | Base: CP1=${(baseRes.cp1F/1000).toFixed(3)}s CP2=${(baseRes.cp2F/1000).toFixed(3)}s@${baseRes.cp2V.toFixed(1)} | Lip=${(baseRes.launchF/1000).toFixed(3)}s@${baseRes.launchV.toFixed(1)} | leftZ=${baseRes.minZLeft.toFixed(1)} | effCP2=${baseRes.effCP2.toFixed(1)}`);

  let bestEff = baseRes.effCP2;
  let bestCP2F = baseRes.cp2F > 0 ? baseRes.cp2F : 99999;
  let poolEntries = [{ segs: seedSegs, res: baseRes }];

  function saveReplay(segs, fname, latestName = "best_effcp2.replay") {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < OPENER_START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerToggles, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    evalEffCP2(sim0, car0, baseSnap, startPos, OPENER_START_FRAME, segs, rec, toggles);
    const str = rec.serialize() + "\n";
    fs.writeFileSync(path.join(OUT_DIR, fname), str);
    fs.writeFileSync(path.join(OUT_DIR, latestName), str);
  }

  function rebuildPool() {
    const valid = poolEntries.filter(e => e.res.launchF > 0);
    if (valid.length === 0) return;
    const byEff = [...valid].sort((a, b) => a.res.effCP2 - b.res.effCP2).slice(0, 8);
    const byV = [...valid].sort((a, b) => b.res.cp2V - a.res.cp2V).slice(0, 4);
    const byZ = [...valid].sort((a, b) => a.res.minZLeft - b.res.minZLeft).slice(0, 4);
    const byCP2 = [...valid].sort((a, b) => a.res.cp2F - b.res.cp2F).slice(0, 4);
    const seen = new Set();
    const next = [];
    for (const e of [...byEff, ...byV, ...byZ, ...byCP2]) {
      const key = `${Math.round(e.res.effCP2)}_${Math.round(e.res.minZLeft*10)}_${Math.round(e.res.cp2V*10)}`;
      if (!seen.has(key)) { seen.add(key); next.push(e); }
    }
    poolEntries = next.slice(0, 20);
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
        if (msg.res.effCP2 < bestEff - 0.5) {
          bestEff = msg.res.effCP2;
          const dt = ((Date.now() - t0) / 1000).toFixed(1);
          const r = msg.res;
          console.log(`🔥🏆 [${dt}s | ${totalEvals} evals] NEW ${FIT_NAME}=${(bestEff/1000).toFixed(3)}s | uturnZ=${(r.minZUturn ?? 0).toFixed(1)} | CP1=${(r.cp1F/1000).toFixed(3)}s CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)} | fin=${r.finF > 0 ? (r.finF/1000).toFixed(3) + "s" : "DNF"} projX=${r.projX.toFixed(1)} | leftZ=${r.minZLeft.toFixed(1)} | segs=${msg.segs.length}`);
          saveReplay(msg.segs, FULL_LAP ? `s3_${(bestEff/1000).toFixed(3)}s_cp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay` : `effcp2_${Math.round(bestEff)}_cp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, FULL_LAP ? "best_full_lap.replay" : "best_effcp2.replay");
        }
        if (msg.res.cp2F > 0 && msg.res.cp2F < bestCP2F - 3 && msg.res.launchV >= 245.0) {
          bestCP2F = msg.res.cp2F;
          const dt = ((Date.now() - t0) / 1000).toFixed(1);
          const r = msg.res;
          console.log(`⚡ [${dt}s] NEW minCP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} | Lip=${r.launchV.toFixed(1)} projX=${r.projX.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)} eff=${r.effCP2.toFixed(1)}`);
          saveReplay(msg.segs, `mincp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`, "best_mincp2.replay");
        }
        if (poolEntries.length > 50) rebuildPool();
      }
    });
    workers.push(w);
  }

  const timer = setInterval(() => {
    rebuildPool();
    const pool = poolEntries.map(e => e.segs);
    for (const w of workers) { try { w.send({ type: "sync", pool, bestEff }); } catch {} }
    const dt = (Date.now() - t0) / 1000;
    const minZ = Math.min(...poolEntries.map(e => e.res.minZLeft));
    const maxV = Math.max(...poolEntries.map(e => e.res.cp2V));
    const minCP2 = Math.min(...poolEntries.map(e => e.res.cp2F > 0 ? e.res.cp2F : 99999));
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals/Math.max(1,dt)).toFixed(0)}/s] evals=${totalEvals} hits=${totalHits} (${(100*totalHits/Math.max(1,totalEvals)).toFixed(1)}%) | best${FIT_NAME === "finish" ? "Fin" : "EffCP2"}=${(bestEff/1000).toFixed(3)} | maxCP2V=${maxV.toFixed(1)} | minZ=${minZ.toFixed(1)} | minCP2=${(minCP2/1000).toFixed(3)}s`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`S3 SEARCH DONE in ${dt.toFixed(1)}s | best ${FIT_NAME}=${(bestEff/1000).toFixed(3)}s`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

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

// CLI: node scripts/tas/mp_s3_beam_mpc.mjs <openerReplay> <spineReplay> <startF> <nProcs> <beamK> [outTag]
// Parallel Receding-Horizon Micro-PWM Beam Search (MAP-Elites Diversity) for Sector 3!
// Advances STEP_MS=250ms at a time from f=startF -> CP1 -> Banked U-Turn -> Left Wall -> Right Apex -> CP2 -> Jump-2 Lip.
// Branches over 9 smooth 1000Hz Sigma-Delta PWM micro-steering actions (15%, 30%, 50%, 75%, 100% WD, WA, W, entry brake)
// with ZERO mid-turn brake after depth 6 — completely escaping the f=12401 local minimum!
const OPENER_PATH = process.argv[2] || path.join(REPO, "runs/mp_s1_opening/cp1_9.436s.replay");
const SPINE_PATH = process.argv[3] || path.join(REPO, "runs/mp_s3_effcp2/mini_9436_wall_aim/best_effcp2.replay");
const START_F = Number(process.argv[4] || 8600);
const N_PROCS = Number(process.argv[5] || 10);
const BEAM_K = Number(process.argv[6] || 140);
const OUT_TAG = process.argv[7] || "beam_s3";
const OUT_DIR = path.join(REPO, "runs/s3_beam_mpc", OUT_TAG);

const STEP_MS = Number(process.env.STEP_MS || 250);
const MAX_DEPTH = Number(process.env.STOP_DEPTH || Math.ceil((16600 - START_F) / STEP_MS));

// Action tables: { up, down, u (steer duty in [-1, 1]) }
const ENTRY_ACTIONS = [
  { up: true,  down: false, u:  0.00 }, // 0: W
  { up: true,  down: false, u:  0.30 }, // 1: WD 30%
  { up: true,  down: false, u:  0.65 }, // 2: WD 65%
  { up: true,  down: false, u:  1.00 }, // 3: WD 100%
  { up: true,  down: false, u: -0.40 }, // 4: WA 40%
  { up: false, down: true,  u:  1.00 }, // 5: SD (hard entry brake + right)
  { up: true,  down: true,  u:  1.00 }, // 6: WSD (trail brake + right)
  { up: false, down: false, u:  1.00 }, // 7: D (coast right)
  { up: false, down: true,  u:  0.00 }, // 8: S (straight brake)
];

const MID_ACTIONS = [
  { up: true, down: false, u:  0.00 }, // 0: W
  { up: true, down: false, u:  0.15 }, // 1: WD 15% (~1.1 deg R)
  { up: true, down: false, u:  0.30 }, // 2: WD 30% (~2.1 deg R)
  { up: true, down: false, u:  0.55 }, // 3: WD 55%
  { up: true, down: false, u:  0.80 }, // 4: WD 80%
  { up: true, down: false, u:  1.00 }, // 5: WD 100%
  { up: true, down: false, u: -0.35 }, // 6: WA 35%
  { up: true, down: false, u: -1.00 }, // 7: WA 100%
  { up: true, down: true,  u:  1.00 }, // 8: WSD 100% (sharp right drift)
];

function getActionsForDepth(d) {
  return (START_F + d * STEP_MS) < 10100 ? ENTRY_ACTIONS : MID_ACTIONS;
}

function buildSpine(sim, carId, toggles, startF) {
  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < startF; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const pts = [{ s: 0, x: px, y: py, z: pz }];
  let arc = 0;
  for (let f = startF; f < 16000; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    const { x, y, z } = s.position;
    arc += Math.hypot(x - px, y - py, z - pz);
    px = x; py = y; pz = z;
    if (arc - pts[pts.length - 1].s >= 2.0) pts.push({ s: arc, x, y, z });
    if (s.nextCheckpointIndex >= 3 && z >= -20.0) break;
  }
  for (let i = 0; i < pts.length; i++) {
    const a = pts[Math.max(0, i - 2)], b = pts[Math.min(pts.length - 1, i + 2)];
    const dx = b.x - a.x, dz = b.z - a.z, len = Math.hypot(dx, dz) || 1;
    pts[i].rx = -dz / len;
    pts[i].rz = dx / len;
  }
  return pts;
}

function evalSequence(sim, carId, baseSnap, startPos, spine, actions, recordRec = null) {
  sim.restore(baseSnap);
  let px = startPos.x, py = startPos.y, pz = startPos.z;
  let errS = 0, hint = 0;
  let cp1F = -1, cp2F = -1, cp2V = 0;
  let launchF = -1, launchV = 0, launchX = 0, launchVx = 0;
  let minZLeft = 0, minY = 999, dead = false, lastV = 0, lastVx = 0, lastVz = 0;
  const nPts = spine.length;
  const totalF = actions.length * STEP_MS;

  for (let step = 0; step < actions.length; step++) {
    const act = getActionsForDepth(step)[actions[step]];
    for (let k = 0; k < STEP_MS; k++) {
      const f = START_F + step * STEP_MS + k;
      let dir = 0;
      if (act.u >= 0.999) { dir = 1; errS = 0; }
      else if (act.u <= -0.999) { dir = -1; errS = 0; }
      else if (Math.abs(act.u) < 1e-6) { dir = 0; errS = 0; }
      else {
        errS += act.u;
        if (errS >= 0.5) { dir = 1; errS -= 1.0; }
        else if (errS <= -0.5) { dir = -1; errS += 1.0; }
      }
      const c = { up: act.up, down: act.down, right: dir === 1, left: dir === -1, reset: false };
      const s = sim.step(carId, c, 1, 16200);
      if (recordRec) recordRec.recordFrame(c);

      const { x, y, z } = s.position;
      const vx = (x - px) * 1000;
      const vz = (z - pz) * 1000;
      px = x; py = y; pz = z;
      lastV = s.speedKmh;
      lastVx = vx; lastVz = vz;

      if (y < minY) minY = y;
      if (y < 0.22 || y > 44 || x < -335 || z < -165) { dead = true; break; }
      if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
      if (cp1F > 0 && x >= -215 && x <= -160 && y < 12.5 && z < minZLeft) minZLeft = z;
      if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
      if (cp2F > 0 && z >= -25.0) {
        if (x >= -105.5 && x <= -86.0 && y >= 11.5) {
          launchF = f + 1;
          launchV = s.speedKmh;
          launchX = x;
          launchVx = vx;
        } else {
          dead = true;
        }
        break;
      }
    }
    if (dead || launchF > 0) break;

    // Advance monotonic spine hint at end of each 250ms chunk
    let bestD2 = 1e18, bestI = hint;
    const lo = Math.max(0, hint - 3), hi = Math.min(nPts - 1, hint + 25);
    for (let i = lo; i <= hi; i++) {
      const d2 = (spine[i].x - px) ** 2 + (spine[i].z - pz) ** 2;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    hint = bestI;
    // Prune stalled or wildly off-track cars immediately
    if (bestD2 > 34 * 34 || (step >= 5 && lastV < 135)) { dead = true; break; }
  }

  const sp = spine[hint];
  const latOff = (px - sp.x) * sp.rx + (pz - sp.z) * sp.rz;
  const projX = launchX + 3.5 * launchVx;
  const aimPen = (Math.max(-155.5, projX) - (-150.0)) * 4.0;
  const validLaunch = launchF > 0 && launchV >= 245.0 && minY >= 0.22;
  const predFin = validLaunch
    ? cp2F + 7184.0 - (cp2V - 248.0) * 6.0 - (launchV - 267.0) * 3.5 + aimPen
    : 99999;

  // At fixed depth d (fixed time f!), pure track progress sp.s IS time gained!
  // Only a small 0.15s kinetic lookahead so high-banking 350km/h cars don't crowd out tight 215km/h apex lines!
  const score = dead ? -1e9 : (sp.s + (lastV / 3.6) * 0.15 + (cp2F > 0 ? 10 : 0));

  return {
    dead, validLaunch, predFin, score,
    s: sp.s, latOff, v: lastV, yaw: Math.atan2(lastVz, lastVx), x: px, y: py, z: pz,
    cp1F, cp2F, cp2V, launchF, launchV, projX, minZLeft, minY,
  };
}

if (process.env.BM_WORKER === "1") {
  process.on("error", () => {});
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const spineT = ReplayRecorder.deserialize(fs.readFileSync(SPINE_PATH, "utf8").trim());
  const spine = buildSpine(sim, carId, spineT, START_F);

  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };

  process.on("message", (msg) => {
    if (msg.type === "eval") {
      const results = msg.batch.map(item => ({
        idx: item.idx,
        res: evalSequence(sim, carId, baseSnap, startPos, spine, item.actions),
      }));
      process.send({ type: "res", results });
    } else if (msg.type === "exit") {
      process.exit(0);
    }
  });
  process.send({ type: "ready" });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  const spineT = ReplayRecorder.deserialize(fs.readFileSync(SPINE_PATH, "utf8").trim());
  const spine = buildSpine(sim, carId, spineT, START_F);

  sim.resetCar(carId);
  let px = 0, py = 0, pz = 0;
  for (let f = 0; f < START_F; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
    px = s.position.x; py = s.position.y; pz = s.position.z;
  }
  const baseSnap = sim.snapshot();
  const startPos = { x: px, y: py, z: pz };

  const workers = [];
  let readyCnt = 0;
  await new Promise((resolve) => {
    for (let i = 0; i < N_PROCS; i++) {
      const w = fork(__filename, process.argv.slice(2), { env: { ...process.env, BM_WORKER: "1" } });
      w.on("message", (m) => { if (m.type === "ready" && ++readyCnt === N_PROCS) resolve(); });
      workers.push(w);
    }
  });

  async function evalBatch(items) {
    const perW = Math.ceil(items.length / N_PROCS);
    const out = new Array(items.length);
    await Promise.all(workers.map((w, wi) => new Promise((resolve) => {
      const slice = items.slice(wi * perW, (wi + 1) * perW);
      if (!slice.length) return resolve();
      const onMsg = (m) => {
        if (m.type === "res") {
          w.off("message", onMsg);
          for (const r of m.results) out[r.idx] = r.res;
          resolve();
        }
      };
      w.on("message", onMsg);
      w.send({ type: "eval", batch: slice });
    })));
    return out;
  }

  function saveReplay(actions, fname, appendWD = 0) {
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_F; f++) rec.recordFrame(ReplayRecorder.getControlsAtFrame(openerT, f));
    const vr = evalSequence(sim, carId, baseSnap, startPos, spine, actions, rec);
    for (let f = 0; f < appendWD; f++) rec.recordFrame({ up: true, down: false, left: false, right: true, reset: false });
    fs.writeFileSync(path.join(OUT_DIR, fname), rec.serialize());
    fs.writeFileSync(path.join(OUT_DIR, "best_beam.replay"), rec.serialize());
    return vr;
  }

  console.log(`=== Receding-Horizon Micro-PWM Beam Search for S3 (${N_PROCS} procs) | f=${START_F} | step=${STEP_MS}ms | K=${BEAM_K} | maxD=${MAX_DEPTH} ===`);
  console.log(`  Opener=${path.basename(OPENER_PATH)} | Spine=${path.basename(SPINE_PATH)} (${spine[spine.length - 1].s.toFixed(1)}m)`);

  const t0 = Date.now();
  let beam = [{ actions: [] }];
  let bestPred = 99999;
  let bestCP2Score = 99999;
  let totalLaunches = 0;
  let totalEvals = 0;

  for (let d = 0; d < MAX_DEPTH; d++) {
    const acts = getActionsForDepth(d);
    const candidates = [];
    for (const node of beam) {
      for (let a = 0; a < acts.length; a++) {
        candidates.push({ idx: candidates.length, actions: [...node.actions, a] });
      }
    }
    const evalRes = await evalBatch(candidates);
    totalEvals += candidates.length;

    const alive = [];
    for (let i = 0; i < candidates.length; i++) {
      const r = evalRes[i];
      if (r.cp2F > 0 && r.cp2V >= 235 && r.minY >= 0.22) {
        const cp2Sc = r.cp2F - (r.cp2V - 248.0) * 8.0;
        if (cp2Sc < bestCP2Score - 2) {
          bestCP2Score = cp2Sc;
          saveReplay(candidates[i].actions, `beam_cp2_${(r.cp2F/1000).toFixed(3)}s_v${r.cp2V.toFixed(1)}.replay`);
          console.log(`⚡ [d=${d + 1}] NEW BEAM CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)} leftZ=${r.minZLeft.toFixed(1)} cp2Sc=${cp2Sc.toFixed(1)}`);
        }
      }
      if (r.validLaunch) {
        totalLaunches++;
        if (r.predFin < bestPred - 0.1) {
          bestPred = r.predFin;
          const vr = saveReplay(candidates[i].actions, `beam_pred_${Math.round(bestPred)}_cp2_${(r.cp2F/1000).toFixed(3)}s.replay`);
          console.log(`🔥🔥🔥 [d=${d + 1} f=${START_F + (d + 1) * STEP_MS}] NEW BEAM S3 predFin=${vr.predFin.toFixed(1)}ms | CP1=${(vr.cp1F/1000).toFixed(3)}s CP2=${(vr.cp2F/1000).toFixed(3)}s@${vr.cp2V.toFixed(1)} | Lip=${(vr.launchF/1000).toFixed(3)}s@${vr.launchV.toFixed(1)} projX=${vr.projX.toFixed(1)} | leftZ=${vr.minZLeft.toFixed(1)}`);
        }
      } else if (!r.dead && r.launchF < 0) {
        alive.push({ actions: candidates[i].actions, res: r });
      }
    }

    if (alive.length === 0) {
      console.log(`[d=${d + 1}/${MAX_DEPTH}] Beam exhausted (launches=${totalLaunches}, bestPred=${bestPred.toFixed(1)}ms)`);
      break;
    }

    // 3D MAP-Elites Speed-Band Round-Robin Diversity Selection:
    // Keep top 3 per (sBin [6m], vBin [15km/h], latBin [3m]) cell and round-robin across speed bands!
    alive.sort((a, b) => b.res.score - a.res.score);
    const selected = [];
    const used = new Set();
    const addNode = (item) => {
      const key = item.actions.join(",");
      if (!used.has(key)) { used.add(key); selected.push({ actions: item.actions, res: item.res }); }
    };

    // Always protect top 30 pure progress leaders
    for (const item of alive.slice(0, 30)) addNode(item);
    // CRITICAL: Always protect top 60 wide left-wall huggers (minZLeft <= -141.5) so they NEVER get pruned at d=22..24 by doomed inside wall-slammers!
    const wide = alive.filter(a => a.res.minZLeft <= -141.5);
    for (const item of wide.slice(0, 60)) addNode(item);
    // Always protect top 30 CP2-passed cars so Jump-2 ramp approach never gets crowded out!
    const passedCP2 = alive.filter(a => a.res.cp2F > 0);
    for (const item of passedCP2.slice(0, 30)) addNode(item);

    const cells = new Map();
    for (const item of alive) {
      const sBin = Math.floor(item.res.s / 10.0);
      const vBin = Math.floor(item.res.v / 20.0);
      const latBin = Math.floor(Math.max(-12, Math.min(12, item.res.latOff)) / 4.0);
      const yawBin = Math.floor(item.res.yaw / 0.35); // ~20-deg heading diversity protects early-rotated CP2 turn-in!
      const ck = `${sBin}_${vBin}_${latBin}_${yawBin}`;
      const list = cells.get(ck) || [];
      if (list.length < 2) { list.push(item); cells.set(ck, list); }
    }
    const byVBand = new Map();
    for (const list of cells.values()) {
      for (const item of list) {
        const vb = Math.floor(item.res.v / 15.0);
        const bl = byVBand.get(vb) || [];
        bl.push(item);
        byVBand.set(vb, bl);
      }
    }
    for (const list of byVBand.values()) list.sort((a, b) => b.res.score - a.res.score);
    const bands = [...byVBand.values()];
    for (let rank = 0; selected.length < BEAM_K; rank++) {
      let added = false;
      for (const list of bands) {
        if (rank < list.length && selected.length < BEAM_K) { addNode(list[rank]); added = true; }
      }
      if (!added) break;
    }

    beam = selected.slice(0, BEAM_K);
    const top = alive[0].res;
    const minZ = Math.min(...beam.map(b => b.res.minZLeft));
    const maxV = Math.max(...beam.map(b => b.res.v));
    const el = (Date.now() - t0) / 1000;
    console.log(`[d=${d + 1}/${MAX_DEPTH} | f=${START_F + (d + 1) * STEP_MS} | ${el.toFixed(1)}s] cands=${candidates.length} alive=${alive.length} beam=${beam.length} | topS=${top.s.toFixed(0)}m@${top.v.toFixed(0)} | maxV=${maxV.toFixed(0)} minZ=${minZ.toFixed(1)} | launches=${totalLaunches} bestPred=${bestPred.toFixed(1)}ms`);
    if (d + 1 === MAX_DEPTH && totalLaunches === 0) {
      const bestWide = alive.filter(a => a.res.minZLeft <= -142.0)[0] || alive[0];
      if (bestWide) {
        saveReplay(bestWide.actions, "beam_handoff_wide.replay", 2200);
        console.log(`💾 SAVED HANDOFF -> beam_handoff_wide.replay (s=${bestWide.res.s.toFixed(0)}m v=${bestWide.res.v.toFixed(1)} minZ=${bestWide.res.minZLeft.toFixed(1)})`);
      }
    }
  }

  for (const w of workers) w.send({ type: "exit" });
  console.log(`BEAM-MPC DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | evals=${totalEvals} launches=${totalLaunches} | bestPred=${bestPred.toFixed(1)}ms -> ${path.join(OUT_DIR, "best_beam.replay")}`);
}

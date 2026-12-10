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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.923s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const DURATION_SEC = Number(process.argv[4] || 240);
const KNOTS = Number(process.argv[5] || 12);
const PWM_Q = Number(process.argv[6] || 2);
const OUT_DIR = path.join(REPO, "runs/pwm_s1_clean");

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Smooth 12-knot 500Hz Sigma-Delta PWM S1 opening (f=0..s1End) -> attack left curb aggressively -> hit CP0 bevel faster & cleaner!
// Baseline 21.923s at f=3760 (start of D curb-hook): pos=(200.6, 55.34, -4.6), v=217? Let's trace exact target at x=199.5!
function evalSmoothS1(sim, carId, baseSnap, seedT, g, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0, dir = 0;
  let hookF = -1, cp0F = -1, cp0V = 0, cp0Z = 0, v2405 = 0, x2405 = 0, z2405 = 0, cp1F = -1, cp1V = 0;
  let minY = 999, minX = 320;
  const u = g.u, n = u.length, span = g.s1End;

  // Phase 1: Smooth PWM opening from f=0 until x <= g.hookX (or f >= g.s1End)
  for (let f = 0; f < 4200; f++) {
    let c;
    if (hookF === -1) {
      if (f % PWM_Q === 0) {
        const pos = Math.min(n - 1, Math.max(0, (f / span) * (n - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), frac = pos - i0;
        err += u[i0] * (1 - frac) + u[i1] * frac;
        if (err >= 0.5) { dir = 1; err -= 1.0; }
        else if (err <= -0.5) { dir = -1; err += 1.0; }
        else { dir = 0; }
      }
      c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    } else {
      // Phase 2: Replay seedT's exact bevel hook starting from f=3760!
      const sf = 3760 + (f - hookF);
      c = ReplayRecorder.getControlsAtFrame(seedT, sf);
    }

    const s = sim.step(carId, c, 1, 4200);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (y < minY) minY = y;
    if (x < minX) minX = x;
    if (y < 52.0 || y > 62.0) return { ok: true, score: -5000 + (320 - minX) * 10, cp0F: -1, cp0V: 0, cp0Z: 0, v2405, x2405, z2405, cp1F: -1, cp1V: 0, minY };
    if (f + 1 === 2405) { v2405 = s.speedKmh; x2405 = x; z2405 = z; }
    if (hookF === -1 && (x <= g.hookX || f >= g.s1End)) {
      hookF = f + 1;
    }
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) {
      cp0F = f + 1; cp0V = s.speedKmh; cp0Z = z;
      break;
    }
  }
  if (cp0F === -1 || cp0F > 4160) return { ok: true, score: -4000 + (320 - minX) * 15, cp0F: -1, cp0V: 0, cp0Z: 0, v2405, x2405, z2405, cp1F: -1, cp1V: 0, minY };

  // Continue through S2 (CP0 -> CP1) using seedT's bevel/ramp controls to verify clean downward ramp landing!
  for (let f = cp0F; f < 9550; f++) {
    const sf = 3760 + (f - hookF);
    const c = ReplayRecorder.getControlsAtFrame(seedT, sf);
    const s = sim.step(carId, c, 1, 9550);
    if (recordRec) recordRec.recordFrame(c);
    const { y } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 62.0) break;
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }

  // Score: huge bonus if it cleanly lands on downward ramp and hits CP1! Otherwise guide toward bevel (cp0Z ~ -5.3, early cp0F, high cp0V)
  const bevelErr = Math.abs(cp0Z - (-5.3));
  let score = (4079 - cp0F) * 10 + (cp0V - 186.0) * 3 - bevelErr * 40;
  if (cp1F > 0 && minY >= 0.22) {
    score = 5000 + (9489 - cp1F) * 20 + (cp1V - 300.3) * 2;
  }
  return { ok: true, score, hookF, cp0F, cp0V, cp0Z, v2405, x2405, z2405, cp1F, cp1V, minY };
}

function extractKnots(toggles, aF, bF, nKnots) {
  const u = new Array(nKnots).fill(0);
  const span = (bF - aF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(aF + k * span), b = Math.floor(aF + (k + 1) * span);
    let sum = 0, cnt = 0;
    for (let f = a; f < b; f++) {
      const c = ReplayRecorder.getControlsAtFrame(toggles, f);
      sum += (c.right ? 1 : 0) - (c.left ? 1 : 0);
      cnt++;
    }
    u[k] = cnt > 0 ? sum / cnt : 0;
  }
  return u;
}

function randomSmoothG(rng, baseU) {
  return { u: baseU.map(v => Math.max(-1, Math.min(1, v + (rng() * 2 - 1) * 0.12))), s1End: 3760, hookX: 199.5 + (rng() * 2 - 1) * 2.0 };
}

function mutateG(inG, mode, rng) {
  const g = { u: inG.u.slice(), s1End: inG.s1End, hookX: inG.hookX };
  const n = g.u.length;
  const r = rng();
  if (r < 0.45) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 2.8;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.25 : 0.04);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      g.u[k] = Math.max(-1, Math.min(1, g.u[k] + amp * Math.exp(-d * d)));
    }
  } else if (r < 0.85) {
    const idx = Math.floor(rng() * n);
    g.u[idx] = Math.max(-1, Math.min(1, g.u[idx] + (rng() * 2 - 1) * (mode === "macro" ? 0.20 : 0.03)));
  } else {
    g.hookX = Math.max(190, Math.min(208, g.hookX + (rng() * 2 - 1) * (mode === "macro" ? 2.5 : 0.3)));
  }
  return g;
}

if (process.env.PWMS1_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const baseU = extractKnots(seedT, 0, 3760, KNOTS);
  const initG = { u: baseU, s1End: 3760, hookX: 200.6 };

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [initG];
  let bestScore = -99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, cp1Hits = 0;
  while (Date.now() < endTime) {
    const cand = rng() < 0.10
      ? randomSmoothG(rng, baseU)
      : mutateG(pool[Math.floor(rng() * pool.length)], rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalSmoothS1(sim, carId, baseSnap, seedT, cand);
    evals++;
    if (res.ok) {
      if (res.cp1F > 0) cp1Hits++;
      if (res.score > bestScore - 40) process.send({ type: "hit", g: cand, res });
    }
    if (evals % 30 === 0) await new Promise(r => setImmediate(r));
    if (evals % 300 === 0) {
      process.send({ type: "stat", evals: 300, cp1Hits });
      cp1Hits = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const baseSnap = sim0.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  console.log(`MP Smooth 500Hz PWM S1 Opening (${N_PROCS} OS procs) | Replacing 75 noisy chatters (0..3760) with ${KNOTS} smooth knots!`);
  let bestScore = -99999, bestCp1 = 99999, bestCp0 = 99999;
  let pool = [];
  const procs = [];
  let totalEvals = 0, totalCp1 = 0, doneCount = 0;
  const t0 = Date.now();

  function saveFullIfBetter(g, tag) {
    const rec = new ReplayRecorder();
    const v = evalSmoothS1(sim0, car0, baseSnap, seedT, g, rec);
    if (v.cp1F > 0 && v.minY >= 0.22) {
      // Extend through the rest of 21.923s shifted by hookF - 3760 to check full-lap finish!
      let finF = -1, finV = 0;
      for (let f = v.cp1F; f < 22300; f++) {
        const sf = 3760 + (f - v.hookF);
        const c = ReplayRecorder.getControlsAtFrame(seedT, sf);
        const s = sim0.step(car0, c, 1, 22300);
        rec.recordFrame(c);
        if (s.position.y < 0.22) break;
        if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
      }
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `s1_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_smooth_s1.replay"), str);
      if (finF > 0) console.log(`  🏁 FULL-LAP SPLICE VERIFIED: ${(finF/1000).toFixed(3)}s @ ${finV.toFixed(1)} km/h!!`);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestScore }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWMS1_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalCp1 += msg.cp1Hits;
        if (totalEvals % 3000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) cp1Hits=${totalCp1} | bestCP0=${bestCp0 < 99999 ? (bestCp0/1000).toFixed(3)+"s" : "-"} | bestCP1=${bestCp1 < 99999 ? (bestCp1/1000).toFixed(3)+"s" : "-"}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp0F > 0 && r.cp0F < bestCp0) bestCp0 = r.cp0F;
        if (r.cp1F > 0 && r.cp1F < bestCp1) bestCp1 = r.cp1F;
        if (r.score > bestScore) {
          bestScore = r.score; improved = true;
          console.log(`🏆 NEW SMOOTH S1 PB: CP0=${(r.cp0F/1000).toFixed(3)}s@${r.cp0V.toFixed(1)}(z=${r.cp0Z.toFixed(1)}) | v2405=${r.v2405.toFixed(1)}(x=${r.x2405.toFixed(1)},z=${r.z2405.toFixed(1)}) | CP1=${r.cp1F > 0 ? (r.cp1F/1000).toFixed(3)+"s@"+r.cp1V.toFixed(1) : "DNF"}`);
          if (r.cp1F > 0) saveFullIfBetter(msg.g, `cp1_${(r.cp1F/1000).toFixed(3)}s`);
        }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => b.res.score - a.res.score);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalCp1 % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestCP0=${(bestCp0/1000).toFixed(3)}s | bestCP1=${bestCp1 < 99999 ? (bestCp1/1000).toFixed(3)+"s" : "-"}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

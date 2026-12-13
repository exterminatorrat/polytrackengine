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
const SEED_PATH = process.argv[2] || path.join(REPO, "runs/mp_s1_opening/best_s1_cp1.replay");
const N_PROCS = Number(process.argv[3] || 10);
const DURATION_SEC = Number(process.argv[4] || 300);
const PWM_Q = Number(process.argv[5] || 5);
const OUT_DIR = path.join(REPO, "runs/pwm_s1s2");

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function extractKnots(toggles, aF, bF, nKnots) {
  const u = new Array(nKnots).fill(0);
  const span = (bF - aF) / nKnots;
  for (let k = 0; k < nKnots; k++) {
    const a = Math.floor(aF + k * span);
    const b = Math.floor(aF + (k + 1) * span);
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

// Evaluate 200Hz Sigma-Delta PWM on S1 (0..3760) + preserved bevel/ramp-drop (3760..5560 with shiftable start) + 200Hz PWM on S2 (5560..CP1)!
function evalPwmS1S2(sim, carId, baseSnap, seedT, g, cutoffF = 9550, recordRec = null) {
  sim.restore(baseSnap);
  let err1 = 0, dir1 = 0, err2 = 0, dir2 = 0;
  let cp0F = -1, cp0V = 0, cp1F = -1, cp1V = 0, minY = 999, v2405 = 0, v5500 = 0;
  const n1 = g.uS1.length, n2 = g.uS2.length;
  const s1End = g.s1End;
  const s2Start = g.s2Start;
  const s2Span = 9500 - s2Start;

  for (let f = 0; f < cutoffF; f++) {
    let c;
    if (f < s1End) {
      if (f % PWM_Q === 0) {
        const pos = Math.min(n1 - 1, Math.max(0, (f / s1End) * (n1 - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(n1 - 1, i0 + 1), frac = pos - i0;
        err1 += g.uS1[i0] * (1 - frac) + g.uS1[i1] * frac;
        if (err1 >= 0.5) { dir1 = 1; err1 -= 1.0; }
        else if (err1 <= -0.5) { dir1 = -1; err1 += 1.0; }
        else { dir1 = 0; }
      }
      c = { up: true, down: false, right: dir1 === 1, left: dir1 === -1, reset: false };
    } else if (f < s2Start) {
      // Bevel & downward ramp drop (shifted by g.bevelShift)
      const sf = Math.max(3760, Math.min(5600, f - s1End + 3760));
      c = ReplayRecorder.getControlsAtFrame(seedT, sf);
    } else {
      const dt = f - s2Start;
      if (dt % PWM_Q === 0) {
        const pos = Math.min(n2 - 1, Math.max(0, (dt / s2Span) * (n2 - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(n2 - 1, i0 + 1), frac = pos - i0;
        err2 += g.uS2[i0] * (1 - frac) + g.uS2[i1] * frac;
        if (err2 >= 0.5) { dir2 = 1; err2 -= 1.0; }
        else if (err2 <= -0.5) { dir2 = -1; err2 += 1.0; }
        else { dir2 = 0; }
      }
      c = { up: true, down: false, right: dir2 === 1, left: dir2 === -1, reset: false };
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const y = s.position.y;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 62.0) break;
    if (f + 1 === 2405) v2405 = s.speedKmh;
    if (f + 1 === 5500) v5500 = s.speedKmh;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) { cp0F = f + 1; cp0V = s.speedKmh; }
    if (s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; break; }
  }
  const effCp1 = cp1F > 0 ? cp1F - (cp1V - 350.0) * 1.2 : 99999;
  return { cp0F, cp0V, cp1F, cp1V, minY, v2405, v5500, effCp1 };
}

function bumpVec(vec, mode, rng) {
  const u = vec.slice();
  const n = u.length;
  if (rng() < 0.45) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 3.0;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.25 : 0.05);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      u[k] = Math.max(-1, Math.min(1, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const nOps = mode === "macro" ? (1 + Math.floor(rng() * 2)) : 1;
    const step = mode === "macro" ? 0.18 : 0.04;
    for (let op = 0; op < nOps; op++) {
      const idx = Math.floor(rng() * n);
      u[idx] = Math.max(-1, Math.min(1, u[idx] + (rng() * 2 - 1) * step));
    }
  }
  return u;
}

function mutateS1S2(inG, mode, rng) {
  const g = { ...inG, uS1: inG.uS1.slice(), uS2: inG.uS2.slice() };
  const r = rng();
  if (r < 0.42) g.uS1 = bumpVec(g.uS1, mode, rng);
  else if (r < 0.80) g.uS2 = bumpVec(g.uS2, mode, rng);
  else if (r < 0.92) { g.uS1 = bumpVec(g.uS1, mode, rng); g.uS2 = bumpVec(g.uS2, mode, rng); }
  else {
    const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 30 : 5));
    g.s1End = Math.max(3650, Math.min(3850, g.s1End + df));
    g.s2Start = Math.max(5400, Math.min(5700, g.s2Start + df));
  }
  return g;
}

if (process.env.PWM12_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const initG = {
    s1End: 3760, s2Start: 5563,
    uS1: extractKnots(seedT, 0, 3760, 20),
    uS2: extractKnots(seedT, 5563, 9440, 20),
  };
  const initRes = evalPwmS1S2(sim, carId, baseSnap, seedT, initG, 9600);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [initG];
  let bestCp1 = initRes.cp1F > 0 ? initRes.cp1F : 9600;
  let bestEff = initRes.effCp1;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestCp1 = msg.bestCp1; bestEff = msg.bestEff; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateS1S2(parent, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalPwmS1S2(sim, carId, baseSnap, seedT, cand, bestCp1 + 60);
    evals++;
    if (res.cp1F > 0 && res.minY >= 0.22) {
      hits++;
      if (res.cp1F < bestCp1 || res.effCp1 < bestEff + 12) process.send({ type: "hit", g: cand, res });
    }
    if (evals % 25 === 0) await new Promise(r => setImmediate(r));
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
  const baseSnap = sim0.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const initG = {
    s1End: 3760, s2Start: 5563,
    uS1: extractKnots(seedT, 0, 3760, 20),
    uS2: extractKnots(seedT, 5563, 9440, 20),
  };
  const initRes = evalPwmS1S2(sim0, car0, baseSnap, seedT, initG, 9600);

  console.log(`MP 200Hz Sigma-Delta PWM S1+S2 (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | Q=${PWM_Q}ms`);
  console.log(`  Baseline: ${initRes.cp1F > 0 ? "CP1="+(initRes.cp1F/1000).toFixed(3)+"s@"+initRes.cp1V.toFixed(1) : "DNF"} | CP0=${initRes.cp0F > 0 ? (initRes.cp0F/1000).toFixed(3)+"s@"+initRes.cp0V.toFixed(1) : "-"} | v2405=${initRes.v2405.toFixed(1)}`);

  let bestCp1 = initRes.cp1F > 0 ? initRes.cp1F : 9600;
  let bestEff = initRes.effCp1;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalHits = 0, doneCount = 0;
  const t0 = Date.now();

  function saveBest(g, tag) {
    const rec = new ReplayRecorder();
    const v = evalPwmS1S2(sim0, car0, baseSnap, seedT, g, 9600, rec);
    if (v.cp1F > 0 && v.minY >= 0.22) {
      const w = { up: true, right: false, down: false, left: false, reset: false };
      for (let f = 0; f < 300; f++) { sim0.step(car0, w, 1); rec.recordFrame(w); }
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `pwm12_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_pwm12.replay"), str);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestCp1, bestEff }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWM12_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalHits += msg.hits;
        if (totalEvals % 2000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) hits=${totalHits} (${(100*totalHits/totalEvals).toFixed(1)}%) | bestCP1=${(bestCp1/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.cp1F < bestCp1) {
          bestCp1 = r.cp1F; improved = true;
          console.log(`🏆🏆🏆 NEW PWM S1+S2 CP1 PB: ${(r.cp1F/1000).toFixed(3)}s @ ${r.cp1V.toFixed(1)} | CP0=${(r.cp0F/1000).toFixed(3)}s@${r.cp0V.toFixed(1)} | v2405=${r.v2405.toFixed(1)} | v5500=${r.v5500.toFixed(1)}`);
          saveBest(msg.g, `${(r.cp1F/1000).toFixed(3)}s`);
        }
        if (r.effCp1 < bestEff) { bestEff = r.effCp1; improved = true; }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => a.res.effCp1 - b.res.effCp1);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalHits % 40 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestCP1=${(bestCp1/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

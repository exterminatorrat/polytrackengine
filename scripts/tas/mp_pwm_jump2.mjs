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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.934s.replay");
const START_FRAME = Number(process.argv[3] || 15250);
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 240);
const PWM_Q = Number(process.argv[6] || 5);
const OUT_DIR = path.join(REPO, "runs/pwm_jump2");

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

// Genome:
// - Lip (15250..airStart): uLip[6] continuous steering onto Jump-2 lip (15-deg diagonal cut!)
// - Air (airStart..deckStart): 3-phase mid-air pitch/roll control (brakeStart, brakeEnd, leftStart, leftEnd, rightStart, rightEnd)
// - Deck (deckStart..Fin): uDeck[24] 200Hz Sigma-Delta PWM continuous steering!
function evalJump2Pwm(sim, carId, baseSnap, startF, g, cutoffF = 22100, recordRec = null) {
  sim.restore(baseSnap);
  let errL = 0, dirL = 0, errD = 0, dirD = 0;
  let finishF = -1, finV = 0, finZ = 0, minY = 999, launchV = 0, v18800 = 0;
  const nL = g.uLip.length, nD = g.uDeck.length;
  const lipSpan = Math.max(40, g.airStart - startF);
  const deckSpan = 3500;

  for (let f = startF; f < cutoffF; f++) {
    let c;
    if (f < g.airStart) {
      const dt = f - startF;
      if (dt % PWM_Q === 0) {
        const pos = Math.min(nL - 1, Math.max(0, (dt / lipSpan) * (nL - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(nL - 1, i0 + 1), frac = pos - i0;
        errL += g.uLip[i0] * (1 - frac) + g.uLip[i1] * frac;
        if (errL >= 0.5) { dirL = 1; errL -= 1.0; }
        else if (errL <= -0.5) { dirL = -1; errL += 1.0; }
        else { dirL = 0; }
      }
      c = { up: true, down: false, right: dirL === 1, left: dirL === -1, reset: false };
    } else if (f < g.deckStart) {
      const dn = f >= g.brakeStart && f < g.brakeEnd;
      const lf = f >= g.leftStart && f < g.leftEnd;
      const rt = !lf && f >= g.rightStart && f < g.rightEnd;
      c = { up: true, down: dn, right: rt, left: lf, reset: false };
    } else {
      const dt = f - g.deckStart;
      if (dt % PWM_Q === 0) {
        const pos = Math.min(nD - 1, Math.max(0, (dt / deckSpan) * (nD - 1)));
        const i0 = Math.floor(pos), i1 = Math.min(nD - 1, i0 + 1), frac = pos - i0;
        errD += g.uDeck[i0] * (1 - frac) + g.uDeck[i1] * frac;
        if (errD >= 0.5) { dirD = 1; errD -= 1.0; }
        else if (errD <= -0.5) { dirD = -1; errD += 1.0; }
        else { dirD = 0; }
      }
      c = { up: true, down: false, right: dirD === 1, left: dirD === -1, reset: false };
    }

    const s = sim.step(carId, c, 1, cutoffF);
    if (recordRec) recordRec.recordFrame(c);
    const { y, z } = s.position;
    if (y < minY) minY = y;
    if (y < 0.22) break;
    if (launchV === 0 && z >= -25.0) launchV = s.speedKmh;
    if (f + 1 === 18800) v18800 = s.speedKmh;
    if (s.hasFinished) { finishF = f + 1; finV = s.speedKmh; finZ = z; break; }
  }
  return { finishF, finV, finZ, minY, launchV, v18800 };
}

function bumpVec(vec, mode, rng) {
  const u = vec.slice();
  const n = u.length;
  if (rng() < 0.45) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 3.0;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.28 : 0.05);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      u[k] = Math.max(-1, Math.min(1, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const idx = Math.floor(rng() * n);
    u[idx] = Math.max(-1, Math.min(1, u[idx] + (rng() * 2 - 1) * (mode === "macro" ? 0.22 : 0.05)));
  }
  return u;
}

function mutateG(inG, mode, rng) {
  const g = { ...inG, uLip: inG.uLip.slice(), uDeck: inG.uDeck.slice() };
  const r = rng();
  const sc = mode === "macro" ? 180 : 20;
  if (r < 0.28) g.uLip = bumpVec(g.uLip, mode, rng);
  else if (r < 0.62) g.uDeck = bumpVec(g.uDeck, mode, rng);
  else if (r < 0.85) {
    const sub = rng();
    if (sub < 0.20) g.airStart = Math.max(15300, Math.min(15850, g.airStart + Math.round((rng() * 2 - 1) * sc)));
    else if (sub < 0.40) g.brakeStart = Math.max(15300, Math.min(18500, g.brakeStart + Math.round((rng() * 2 - 1) * sc * 2)));
    else if (sub < 0.60) g.brakeEnd = Math.max(15300, Math.min(18700, g.brakeEnd + Math.round((rng() * 2 - 1) * sc * 2)));
    else if (sub < 0.78) g.leftStart = Math.max(15500, Math.min(18600, g.leftStart + Math.round((rng() * 2 - 1) * sc * 2)));
    else if (sub < 0.90) g.leftEnd = Math.max(15500, Math.min(18700, g.leftEnd + Math.round((rng() * 2 - 1) * sc * 2)));
    else g.deckStart = Math.max(18200, Math.min(18800, g.deckStart + Math.round((rng() * 2 - 1) * sc)));
  } else {
    g.uLip = bumpVec(g.uLip, mode, rng);
    g.uDeck = bumpVec(g.uDeck, mode, rng);
  }
  return g;
}

if (process.env.PWMJ2_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim.snapshot();

  const initG = {
    uLip: extractKnots(seedT, START_FRAME, 15473, 6),
    airStart: 15473, brakeStart: 15473, brakeEnd: 18505,
    leftStart: 17219, leftEnd: 18503, rightStart: 17008, rightEnd: 17087,
    deckStart: 18505,
    uDeck: extractKnots(seedT, 18505, 21934, 24),
  };
  const initRes = evalJump2Pwm(sim, carId, baseSnap, START_FRAME, initG, 22200);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [initG];
  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFin = msg.bestFin; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateG(parent, rng() < 0.50 ? "macro" : "fine", rng);
    const res = evalJump2Pwm(sim, carId, baseSnap, START_FRAME, cand, bestFin + 60);
    evals++;
    if (res.finishF > 0 && res.minY >= 0.22) {
      fins++;
      if (res.finishF < bestFin) {
        bestFin = res.finishF;
        process.send({ type: "pb", g: cand, res });
      } else if (res.finishF <= bestFin + 10) {
        process.send({ type: "diverse", g: cand, res });
      }
    }
    if (evals % 30 === 0) await new Promise(r => setImmediate(r));
    if (evals % 300 === 0) {
      process.send({ type: "stat", evals: 300, fins });
      fins = 0;
    }
  }
  process.send({ type: "done" });
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedT, f), 1);
  const baseSnap = sim0.snapshot();

  const initG = {
    uLip: extractKnots(seedT, START_FRAME, 15473, 6),
    airStart: 15473, brakeStart: 15473, brakeEnd: 18505,
    leftStart: 17219, leftEnd: 18503, rightStart: 17008, rightEnd: 17087,
    deckStart: 18505,
    uDeck: extractKnots(seedT, 18505, 21934, 24),
  };
  const initRes = evalJump2Pwm(sim0, car0, baseSnap, START_FRAME, initG, 22200);

  console.log(`MP 200Hz Sigma-Delta PWM Jump-2 + Air + Final Deck (${N_PROCS} OS procs) | Seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | Q=${PWM_Q}ms`);
  console.log(`  Baseline: ${initRes.finishF > 0 ? (initRes.finishF/1000).toFixed(3)+"s @ "+initRes.finV.toFixed(1)+" | v188="+initRes.v18800.toFixed(1) : "DNF"}`);

  let bestFin = initRes.finishF > 0 ? initRes.finishF : 22200;
  let pool = [{ g: initG, res: initRes }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(g, tag) {
    const rec = new ReplayRecorder();
    sim0.resetCar(car0);
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(seedT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    const v = evalJump2Pwm(sim0, car0, baseSnap, START_FRAME, g, 22250, rec);
    if (v.finishF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `j2_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_j2.replay"), str);
      console.log(`  💾 SAVED VERIFIED WR -> runs/pwm_jump2/j2_${tag}.replay!!`);
    }
  }

  function syncAll() {
    const gPool = pool.map(p => p.g);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: gPool, bestFin }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, PWMJ2_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 3000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} (${(100*totalFins/totalEvals).toFixed(1)}%) | bestWR=${(bestFin/1000).toFixed(3)}s`);
        }
      } else if (msg.type === "pb" || msg.type === "diverse") {
        const r = msg.res;
        let improved = false;
        if (r.finishF < bestFin) {
          bestFin = r.finishF; improved = true;
          console.log(`🏆🏆🏆 NEW JUMP-2 PWM WR: ${(r.finishF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | launchV=${r.launchV.toFixed(1)} | v188=${r.v18800.toFixed(1)} | finZ=${r.finZ.toFixed(1)}`);
          saveWR(msg.g, `${(r.finishF/1000).toFixed(3)}s`);
        }
        pool.push({ g: msg.g, res: r });
        pool.sort((a, b) => a.res.finishF - b.res.finishF);
        if (pool.length > 14) pool.length = 14;
        if (improved || totalFins % 45 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${(bestFin/1000).toFixed(3)}s`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

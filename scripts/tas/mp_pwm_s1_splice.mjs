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
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.921s.replay");
const N_PROCS = Number(process.argv[3] || 10);
const DURATION_SEC = Number(process.argv[4] || 240);
const KNOTS = Number(process.argv[5] || 14);
const PWM_Q = Number(process.argv[6] || 15);
const OUT_DIR = path.join(REPO, "runs/pwm_s1_splice");

// Exact 21.921s state at f=3500 on flat road BEFORE bevel hook:
const TGT_X = 213.767;
const TGT_Z = -3.267;
const TGT_V = 208.16;
const TGT_FZ = -0.1019;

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

function evalSplice(sim, carId, baseSnap, seedT, u, recordRec = null) {
  sim.restore(baseSnap);
  let err = 0, dir = 0, spliceF = -1, spZ = 0, spV = 0, spFz = 0, minX = 320, v2405 = 0;
  const n = u.length, span = 3500;

  for (let f = 0; f < 3600; f++) {
    if (f % PWM_Q === 0) {
      const pos = Math.min(n - 1, Math.max(0, (f / span) * (n - 1)));
      const i0 = Math.floor(pos), i1 = Math.min(n - 1, i0 + 1), frac = pos - i0;
      err += u[i0] * (1 - frac) + u[i1] * frac;
      if (err >= 0.5) { dir = 1; err -= 1.0; }
      else if (err <= -0.5) { dir = -1; err += 1.0; }
      else { dir = 0; }
    }
    const c = { up: true, down: false, right: dir === 1, left: dir === -1, reset: false };
    const s = sim.step(carId, c, 1, 3600);
    if (recordRec) recordRec.recordFrame(c);
    const { x, y, z } = s.position;
    if (x < minX) minX = x;
    if (y < 52.0 || y > 62.0) return { score: -5000 + (320 - minX) * 10, spliceF: -1, finF: -1 };
    if (f + 1 === 2405) v2405 = s.speedKmh;
    if (x <= TGT_X) {
      const q = s.quaternion;
      spFz = 1 - 2 * (q.x * q.x + q.y * q.y);
      spliceF = f + 1; spZ = z; spV = s.speedKmh;
      break;
    }
  }
  if (spliceF === -1) return { score: -4000 + (320 - minX) * 15, spliceF: -1, finF: -1 };

  const zErr = Math.abs(spZ - TGT_Z);
  const vErr = Math.abs(spV - TGT_V);
  const fzErr = Math.abs(spFz - TGT_FZ);
  // Smooth state-match score: reward matching (z, fz, v) tightly AND arriving BEFORE f=3500!
  let score = (3500 - spliceF) * 12.0 - zErr * 180.0 - fzErr * 600.0 - vErr * 15.0;

  let finF = -1, finV = 0, cp1F = -1, minY = 999;
  if (zErr < 1.2 && fzErr < 0.08 && vErr < 8.0) {
    // Test full-lap splice straight into 21.921s's f=3500..Finish!
    for (let f = spliceF; f < 22100; f++) {
      const sf = 3500 + (f - spliceF);
      const c = ReplayRecorder.getControlsAtFrame(seedT, sf);
      const s = sim.step(carId, c, 1, 22100);
      if (recordRec) recordRec.recordFrame(c);
      if (s.position.y < minY) minY = s.position.y;
      if (s.position.y < 0.22) break;
      if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
      if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
    }
    if (finF > 0 && minY >= 0.22) {
      score = 10000 + (22000 - finF) * 50.0;
    } else if (cp1F > 0) {
      score += 1500 + (9500 - cp1F) * 10;
    }
  }
  return { score, spliceF, spZ, spV, spFz, v2405, cp1F, finF, finV, minY };
}

function mutateU(inU, mode, rng) {
  const u = inU.slice();
  const n = u.length;
  if (rng() < 0.50) {
    const c = Math.floor(rng() * n), w = 1.0 + rng() * 3.0;
    const amp = (rng() * 2 - 1) * (mode === "macro" ? 0.25 : 0.03);
    for (let k = 0; k < n; k++) {
      const d = (k - c) / w;
      u[k] = Math.max(-1, Math.min(1, u[k] + amp * Math.exp(-d * d)));
    }
  } else {
    const idx = Math.floor(rng() * n);
    u[idx] = Math.max(-1, Math.min(1, u[idx] + (rng() * 2 - 1) * (mode === "macro" ? 0.20 : 0.025)));
  }
  return u;
}

if (process.env.SPLICE_WORKER === "1") {
  const wid = Number(process.env.MP_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  const baseU = extractKnots(seedT, 0, 3500, KNOTS);

  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));
  let pool = [baseU];
  let bestScore = -99999;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, fins = 0;
  while (Date.now() < endTime) {
    const cand = mutateU(pool[Math.floor(rng() * pool.length)], rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalSplice(sim, carId, baseSnap, seedT, cand);
    evals++;
    if (res.finF > 0) fins++;
    if (res.score > bestScore - 30) process.send({ type: "hit", u: cand, res });
    if (evals % 30 === 0) await new Promise(r => setImmediate(r));
    if (evals % 400 === 0) {
      process.send({ type: "stat", evals: 400, fins });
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
  const baseSnap = sim0.snapshot();
  const seedT = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());

  console.log(`MP Smooth S1 State-Matched Splice (${N_PROCS} OS procs) | Target f=3500: x=${TGT_X}, z=${TGT_Z}, v=${TGT_V}, fz=${TGT_FZ}`);
  let bestScore = -99999, bestFin = 99999;
  let pool = [{ u: extractKnots(seedT, 0, 3500, KNOTS), res: { score: -99999 } }];
  const procs = [];
  let totalEvals = 0, totalFins = 0, doneCount = 0;
  const t0 = Date.now();

  function saveWR(u, tag) {
    const rec = new ReplayRecorder();
    const v = evalSplice(sim0, car0, baseSnap, seedT, u, rec);
    if (v.finF > 0 && v.minY >= 0.22) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `smooth_s1_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_smooth_s1_wr.replay"), str);
      console.log(`  💾 SAVED SMOOTH-START WR -> runs/pwm_s1_splice/smooth_s1_${tag}.replay!!`);
    }
  }

  function syncAll() {
    const uPool = pool.map(p => p.u);
    for (const p of procs) { if (p.connected) { try { p.send({ type: "sync", pool: uPool, bestScore }); } catch {} } }
  }

  for (let i = 0; i < N_PROCS; i++) {
    const p = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, SPLICE_WORKER: "1", MP_WID: String(i + 1) },
    });
    p.on("message", (msg) => {
      if (msg.type === "stat") {
        totalEvals += msg.evals; totalFins += msg.fins;
        if (totalEvals % 4000 === 0) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`[${dt.toFixed(0)}s] evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) fins=${totalFins} | bestScore=${bestScore.toFixed(1)} | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
        }
      } else if (msg.type === "hit") {
        const r = msg.res;
        let improved = false;
        if (r.finF > 0 && r.finF < bestFin) {
          bestFin = r.finF; improved = true;
          console.log(`🏆🏆🏆 NEW SMOOTH-START WR: ${(r.finF/1000).toFixed(3)}s @ ${r.finV.toFixed(1)} | splice=${(r.spliceF/1000).toFixed(3)}s (gain=${3500-r.spliceF}ms!) | v2405=${r.v2405.toFixed(1)} | z=${r.spZ.toFixed(2)}`);
          saveWR(msg.u, `${(r.finF/1000).toFixed(3)}s`);
        }
        if (r.score > bestScore) {
          bestScore = r.score; improved = true;
          if (r.finF <= 0 && r.spliceF > 0) {
            console.log(`🎯 SPLICE APPROACH: f=${r.spliceF} (vs 3500) | z=${r.spZ.toFixed(2)} (tgt ${TGT_Z}) | v=${r.spV.toFixed(1)} (tgt ${TGT_V}) | fz=${r.spFz.toFixed(3)} | CP1=${r.cp1F > 0 ? (r.cp1F/1000).toFixed(3)+"s" : "-"}`);
          }
        }
        pool.push({ u: msg.u, res: r });
        pool.sort((a, b) => b.res.score - a.res.score);
        if (pool.length > 16) pool.length = 16;
        if (improved || totalFins % 30 === 0) syncAll();
      } else if (msg.type === "done") {
        doneCount++;
        if (doneCount === N_PROCS) {
          const dt = (Date.now() - t0) / 1000;
          console.log(`DONE in ${dt.toFixed(1)}s | evals=${totalEvals} (${(totalEvals/dt).toFixed(0)}/s) | bestWR=${bestFin < 99999 ? (bestFin/1000).toFixed(3)+"s" : "DNF"}`);
          process.exit(0);
        }
      }
    });
    procs.push(p);
  }
}

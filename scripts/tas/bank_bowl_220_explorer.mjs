import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const SEED_PATH = process.argv[2] || path.join(REPO, "replays/summer1_wr_21.983s.replay");
const START_FRAME = Number(process.argv[3] || 8700); // before late-brake into CP1 -> full freedom over CP1 speed + banked U-turn + left-wall exit!
const N_WORKERS = Number(process.argv[4] || 4);      // 4 cores = ~75% of 6-core MacBook
const DURATION_SEC = Number(process.argv[5] || 180);
const MAX_EXIT_F = 13800;
const OUT_DIR = path.join(REPO, "runs/bank_220");

// Masks: W=1, WD=3, WA=9, WS=5, WSD=7, WSA=13, S=4, SD=6, SA=12, NONE=0
const BANK_MASKS = [1, 3, 9, 5, 7, 13, 4, 0, 2, 8];
function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function extractSeedRecipe(toggles, startF, maxF) {
  const segs = [];
  let curM = -1;
  for (let f = startF; f < maxF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) {
      if (curM !== -1) segs.push({ fEnd: f - startF, mask: curM });
      curM = m;
    }
  }
  segs.push({ fEnd: 6000, mask: curM === -1 ? 1 : curM });
  return segs;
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

// Structured 8-phase banked U-turn recipe:
// Phase 0: pre-brake cruise (W/WA/WD)
// Phase 1: late brake (WS/WSA/WSD/S) -> sets CP1 speed 295..330 km/h
// Phase 2: CP1 entry steer onto banked wall
// Phase 3..7: 5 high-speed bowl phases (biased toward pure W and gentle WA/WD!)
function randomRecipe(rng) {
  const segs = [];
  const d0 = 20 + rng() * 350;
  const d1 = d0 + 80 + rng() * 520;
  const d2 = d1 + 60 + rng() * 450;
  const d3 = d2 + 120 + rng() * 700;
  const d4 = d3 + 120 + rng() * 700;
  const d5 = d4 + 120 + rng() * 700;
  const d6 = d5 + 120 + rng() * 700;
  const d7 = 5000;
  segs.push({ fEnd: d0, mask: [1, 3, 9][Math.floor(rng() * 3)] });
  segs.push({ fEnd: d1, mask: [5, 7, 13, 4, 1][Math.floor(rng() * 5)] });
  segs.push({ fEnd: d2, mask: [1, 9, 3, 13, 5][Math.floor(rng() * 5)] });
  segs.push({ fEnd: d3, mask: rng() < 0.55 ? 1 : [1, 9, 3, 5][Math.floor(rng() * 4)] });
  segs.push({ fEnd: d4, mask: rng() < 0.55 ? 1 : [1, 9, 3][Math.floor(rng() * 3)] });
  segs.push({ fEnd: d5, mask: rng() < 0.55 ? 1 : [1, 9, 3][Math.floor(rng() * 3)] });
  segs.push({ fEnd: d6, mask: rng() < 0.50 ? 1 : [1, 9, 3][Math.floor(rng() * 3)] });
  segs.push({ fEnd: d7, mask: [1, 9, 3][Math.floor(rng() * 3)] });
  return segs;
}

function mutateRecipe(inSegs, mode, rng) {
  const segs = inSegs.map(s => ({ ...s }));
  const nOps = mode === "macro" ? (1 + Math.floor(rng() * 3)) : 1;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    if (r < 0.45 && segs.length > 2) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 180 : 25);
      const lo = idx === 0 ? 10 : segs[idx - 1].fEnd + 10;
      const hi = idx === segs.length - 2 ? 4200 : segs[idx + 1].fEnd - 10;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.65 && segs.length > 3) {
      const idx = Math.floor(rng() * (segs.length - 2));
      const df = (rng() * 2 - 1) * (mode === "macro" ? 140 : 20);
      const lo = idx === 0 ? 10 : segs[idx - 1].fEnd + 10;
      if (segs[idx].fEnd + df > lo) {
        for (let k = idx; k < segs.length - 1; k++) segs[k].fEnd += df;
      }
    } else if (r < 0.85) {
      const idx = Math.floor(rng() * (segs.length - 1));
      segs[idx].mask = rng() < 0.45 ? 1 : BANK_MASKS[Math.floor(rng() * BANK_MASKS.length)];
    } else if (r < 0.94 && segs.length < 18) {
      const idx = Math.floor(rng() * (segs.length - 1));
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 40) {
        segs.splice(idx, 0, { fEnd: prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5), mask: [1, 3, 9, 5][Math.floor(rng() * 4)] });
      }
    } else if (segs.length > 5) {
      segs.splice(Math.floor(rng() * (segs.length - 1)), 1);
    }
  }
  let prev = 10;
  for (let i = 0; i < segs.length - 1; i++) {
    if (segs[i].fEnd < prev + 10) segs[i].fEnd = prev + 10;
    prev = segs[i].fEnd;
  }
  segs[segs.length - 1].fEnd = 5000;
  return segs;
}

function evalBankExit(sim, carId, baseSnap, startF, segs, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp1F = -1, cp1V = 0, minBankV = 999, minY = 999;
  let exitF = -1, exitV = 0, exitZ = 0, exitYawCos = 0, maxProg = -999;

  for (let f = startF; f < MAX_EXIT_F; f++) {
    const dt = f - startF;
    while (si < segs.length - 1 && dt >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_EXIT_F);
    if (recordRec) recordRec.recordFrame(c);

    const x = s.position.x, y = s.position.y, z = s.position.z;
    if (y < minY) minY = y;
    if (y < 0.22 || y > 55 || x < -335 || z < -165) break;

    if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
      cp1F = f + 1; cp1V = s.speedKmh;
    }
    if (cp1F > 0 && x < -205 && s.speedKmh < minBankV) minBankV = s.speedKmh;

    // Progress around the U-turn (z drops from 0 -> -145, then x rises from -290 -> -185)
    if (cp1F > 0) {
      const prog = z < -100 ? (150 + (x + 290)) : (-z);
      if (prog > maxProg) maxProg = prog;
    }

    // Clean exit onto plateau heading +x (x >= -170, z in [-146.5, -120], y < 12.2)
    // Baseline 21.983s WR crosses x=-170 at f=13188 @ 215.7 km/h (z=-137.4, minBankV=189.1)
    // TAS WR crosses x=-170 around ~12.95s @ 225+ km/h (z=-144.8, minBankV=211-225!)
    if (cp1F > 0 && x >= -170 && z <= -120 && z >= -146.5 && y < 12.2) {
      const q = s.quaternion;
      const fx = 2 * (q.x * q.z + q.w * q.y); // forward x component (+1 = straight down plateau!)
      const fz = 1 - 2 * (q.x * q.x + q.y * q.y);
      if (fx > 0.72 && Math.abs(fz) < 0.70) {
        exitF = f + 1;
        exitV = s.speedKmh;
        exitZ = z;
        exitYawCos = fx;
      }
      break;
    }
  }

  // Realistic physics weight: 1 km/h at x=-170 is worth ~4.5ms over remaining 250m to Jump-2 + reward high minBankV (205-225 km/h!)
  let score = -99999;
  if (exitF > 0) {
    const bankBonus = minBankV < 900 ? Math.max(0, minBankV - 190) * 6.0 : 0;
    const effExit = exitF - (exitV - 215) * 4.5 - bankBonus;
    score = 50000 - effExit;
  } else if (cp1F > 0) {
    score = maxProg * 10 + (minBankV < 900 ? minBankV * 3 : 0);
  }
  return { score, cp1F, cp1V, minBankV, exitF, exitV, exitZ, exitYawCos, minY };
}

if (!isMainThread) {
  const { wid, startF } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const toggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
  for (let f = 0; f < startF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
  const baseSnap = sim.snapshot();

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  const seedSegs = extractSeedRecipe(toggles, startF, 13250);
  let pool = [seedSegs];
  let bestScore = -99999;

  parentPort.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestScore = msg.bestScore; }
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, exits = 0;
  while (Date.now() < endTime) {
    let cand;
    if (pool.length === 0 || rng() < 0.15) {
      cand = randomRecipe(rng);
    } else {
      const parent = pool[Math.floor(rng() * pool.length)];
      cand = mutateRecipe(parent, rng() < 0.60 ? "macro" : "micro", rng);
    }
    const res = evalBankExit(sim, carId, baseSnap, startF, cand);
    evals++;
    if (res.exitF > 0) exits++;
    if (res.score > bestScore - 350 || (res.exitF > 0 && res.exitV > 205)) {
      parentPort.postMessage({ type: "cand", segs: cand, res });
    }
    if (evals % 500 === 0) {
      parentPort.postMessage({ type: "stat", evals, exits });
      evals = 0; exits = 0;
    }
  }
  parentPort.postMessage({ type: "done", evals, exits });
  process.exit(0);
}

// ===== MAIN THREAD =====
fs.mkdirSync(OUT_DIR, { recursive: true });
const sim0 = await PolyTrackSim.create(ASSET_DIR);
const track0 = sim0.loadTrackFile(TRACK_PATH);
const car0 = sim0.createCar(track0);
const seedToggles = ReplayRecorder.deserialize(fs.readFileSync(SEED_PATH, "utf8").trim());
for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(seedToggles, f), 1);
const baseSnap = sim0.snapshot();

const seedSegs0 = extractSeedRecipe(seedToggles, START_FRAME, 13250);
const baseRes = evalBankExit(sim0, car0, baseSnap, START_FRAME, seedSegs0);
console.log(`Bank-Bowl 220 km/h Explorer (${N_WORKERS} cores = ~75% MacBook) | seed=${path.basename(SEED_PATH)} | f=${START_FRAME} | ${seedSegs0.length} segs`);
console.log(`  Baseline: exit=${(baseRes.exitF / 1000).toFixed(3)}s@${baseRes.exitV.toFixed(1)} (z=${baseRes.exitZ.toFixed(1)}, bankV=${baseRes.minBankV.toFixed(1)}, CP1=${(baseRes.cp1F / 1000).toFixed(3)}s@${baseRes.cp1V.toFixed(1)})`);

let bestScore = baseRes.score;
let bestRes = baseRes;
let maxExitV = baseRes.exitV;
let pool = [{ segs: seedSegs0, res: baseRes }];

function saveExitReplay(segs, tag) {
  const rec = new ReplayRecorder();
  sim0.resetCar(car0);
  for (let f = 0; f < START_FRAME; f++) {
    const c = ReplayRecorder.getControlsAtFrame(seedToggles, f);
    sim0.step(car0, c, 1);
    rec.recordFrame(c);
  }
  evalBankExit(sim0, car0, baseSnap, START_FRAME, segs, rec);
  fs.writeFileSync(path.join(OUT_DIR, `bank_${tag}.replay`), rec.serialize());
  fs.writeFileSync(path.join(OUT_DIR, "best_bank_exit.replay"), rec.serialize());
}

function rebuildPool(item) {
  pool.push(item);
  const keep = new Map();
  const addTop = (arr, k) => {
    for (const x of arr.slice(0, k)) {
      const key = `${x.res.exitF}_${x.res.exitV.toFixed(1)}_${Math.round(x.res.score)}`;
      if (!keep.has(key)) keep.set(key, x);
    }
  };
  addTop([...pool].sort((a, b) => b.res.score - a.res.score), 14);
  addTop([...pool].filter(x => x.res.exitF > 0).sort((a, b) => a.res.exitF - b.res.exitF), 6);
  addTop([...pool].filter(x => x.res.exitF > 0 && x.res.minBankV < 900).sort((a, b) => b.res.minBankV - a.res.minBankV), 6);
  pool = Array.from(keep.values());
}

const workers = [];
let totalEvals = 0, totalExits = 0, doneCount = 0;
const t0 = Date.now();
function broadcast() {
  const segsPool = pool.map(p => p.segs);
  for (const w of workers) w.postMessage({ type: "sync", pool: segsPool, bestScore });
}

for (let i = 0; i < N_WORKERS; i++) {
  const w = new Worker(new URL(import.meta.url), { argv: process.argv.slice(2), workerData: { wid: i, startF: START_FRAME } });
  w.on("message", (msg) => {
    if (msg.type === "stat") {
      totalEvals += msg.evals; totalExits += msg.exits;
      if (totalEvals % 2000 === 0) {
        const dt = ((Date.now() - t0) / 1000).toFixed(0);
        const rate = (totalEvals / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
        const bStr = bestRes && bestRes.exitF > 0
          ? `exit=${(bestRes.exitF / 1000).toFixed(3)}s@${bestRes.exitV.toFixed(1)} (z=${bestRes.exitZ.toFixed(1)}, bankV=${bestRes.minBankV.toFixed(1)}, CP1=${(bestRes.cp1F / 1000).toFixed(3)}s@${bestRes.cp1V.toFixed(0)})`
          : `score=${bestScore.toFixed(0)}`;
        console.log(`[${dt}s] evals=${totalEvals} (${rate}/s) exits=${totalExits} | maxExitV=${maxExitV.toFixed(1)} | BEST: ${bStr}`);
      }
    } else if (msg.type === "cand") {
      const r = msg.res;
      if (r.exitF > 0 && r.exitV > maxExitV) maxExitV = r.exitV;
      let improved = false;
      if (r.score > bestScore + 1.0) {
        bestScore = r.score;
        bestRes = r;
        improved = true;
        if (r.exitF > 0) {
          saveExitReplay(msg.segs, `exit${(r.exitF / 1000).toFixed(3)}s_v${r.exitV.toFixed(1)}`);
          console.log(
            `★★★ NEW BANK EXIT: ${(r.exitF / 1000).toFixed(3)}s @ ${r.exitV.toFixed(1)} km/h | z=${r.exitZ.toFixed(1)} | yaw=${r.exitYawCos.toFixed(2)}` +
            ` | bankV=${r.minBankV.toFixed(1)} | CP1=${(r.cp1F / 1000).toFixed(3)}s@${r.cp1V.toFixed(1)}`
          );
        }
      }
      rebuildPool({ segs: msg.segs, res: r });
      if (improved || totalExits % 40 === 0) broadcast();
    } else if (msg.type === "done") {
      totalEvals += msg.evals; totalExits += msg.exits;
      doneCount++;
      if (doneCount === N_WORKERS) {
        console.log(`\nDONE | evals=${totalEvals} exits=${totalExits} | maxExitV=${maxExitV.toFixed(1)}`);
        if (bestRes && bestRes.exitF > 0) {
          console.log(`  BEST: exit=${(bestRes.exitF / 1000).toFixed(3)}s@${bestRes.exitV.toFixed(1)} (z=${bestRes.exitZ.toFixed(1)}, bankV=${bestRes.minBankV.toFixed(1)}, CP1=${(bestRes.cp1F / 1000).toFixed(3)}s@${bestRes.cp1V.toFixed(1)})`);
        }
        process.exit(0);
      }
    }
  });
  workers.push(w);
}

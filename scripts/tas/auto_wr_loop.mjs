import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/auto_wr_loop.mjs <nProcs> <maxRounds>
// Autonomous multi-round WR discovery loop:
//   Each round:
//     1. Runs mp_s3_effcp2.mjs (AIM_LEFT=1, calibrated 7.5ms/m projX) from rotating best seeds & start frames
//     2. Splices best S3 -> S4 (splice_s3_to_s4.mjs)
//     3. Closes S4 with 1000Hz mp_cmaes_pwm.mjs -> mp_cmaes_jump2_air.mjs -> mp_cmaes_pwm.mjs
//     4. Independently verifies from frame 0 (minY >= 0.22); if new WR < bestWR, saves to replays/summer1_wr_<t>s.replay + latest!
//   Stops early if verified WR <= 21.823s (SUB-21.824s TAS WR!).
const N_PROCS = Number(process.argv[2] || 10);
const MAX_ROUNDS = Number(process.argv[3] || 12);

const sim = await PolyTrackSim.create(ASSET_DIR);
const carId = sim.createCar(sim.loadTrackFile(TRACK_PATH));

function verifyFull(replayPath) {
  if (!fs.existsSync(replayPath)) return null;
  const t = ReplayRecorder.deserialize(fs.readFileSync(replayPath, "utf8").trim());
  sim.resetCar(carId);
  let cp0 = -1, cp1 = -1, cp2 = -1, cp2V = 0, fin = -1, finV = 0, minY = 999;
  for (let f = 0; f < 22400; f++) {
    const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(t, f), 1);
    if (s.position.y < minY) minY = s.position.y;
    if (cp0 < 0 && s.nextCheckpointIndex >= 1) cp0 = f + 1;
    if (cp1 < 0 && s.nextCheckpointIndex >= 2) cp1 = f + 1;
    if (cp2 < 0 && s.nextCheckpointIndex >= 3) { cp2 = f + 1; cp2V = s.speedKmh; }
    if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
  }
  if (fin > 0 && minY >= 0.22) return { fin, finV, cp0, cp1, cp2, cp2V, minY };
  return null;
}

function runNode(args, envExtra = {}) {
  const res = spawnSync(process.execPath, args, {
    cwd: REPO,
    env: { ...process.env, ...envExtra },
    stdio: "inherit",
  });
  return res.status === 0;
}

function findBestInDir(dir, prefix) {
  if (!fs.existsSync(dir)) return null;
  const files = fs.readdirSync(dir).filter(f => f.startsWith(prefix) && f.endsWith(".replay"));
  let best = null, bestT = 99999;
  for (const f of files) {
    const m = f.match(/(\d+\.\d+)s\.replay$/);
    if (m) {
      const t = parseFloat(m[1]);
      if (t < bestT) { bestT = t; best = path.join(dir, f); }
    }
  }
  return best;
}

let currentWRPath = path.join(REPO, "replays/summer1_wr_21.909s.replay");
let bestWR = verifyFull(currentWRPath)?.fin || 21909;
console.log(`=== AUTONOMOUS WR LOOP STARTED | Procs=${N_PROCS} | Rounds=${MAX_ROUNDS} | Baseline WR=${(bestWR/1000).toFixed(3)}s ===`);

const seeds = [
  { name: "21909_8400", path: "replays/summer1_wr_21.909s.replay", startF: 8400, wall: "0" },
  { name: "9436_8400",  path: "runs/mp_s3_effcp2/mini_9436_wall_aim/best_effcp2.replay", startF: 8400, wall: "0" },
  { name: "21909_10000", path: "runs/mp_s3_effcp2/mini_21909_8400_aim/best_effcp2.replay", startF: 10000, wall: "1" },
  { name: "aim273_8400", path: "runs/mp_s3_effcp2/aim_wall_273/best_effcp2.replay", startF: 8400, wall: "1" },
];

for (let round = 1; round <= MAX_ROUNDS; round++) {
  const cfg = seeds[(round - 1) % seeds.length];
  const seedPath = fs.existsSync(path.join(REPO, cfg.path)) ? cfg.path : currentWRPath;
  const tag = `auto_r${round}_${cfg.name}`;
  console.log(`\n==================== ROUND ${round}/${MAX_ROUNDS} (${tag}) | Current WR=${(bestWR/1000).toFixed(3)}s ====================`);

  // 1. S3 Arc-Length Evolution (300s)
  runNode(["scripts/tas/mp_s3_effcp2.mjs", seedPath, String(cfg.startF), String(N_PROCS), "300", tag], {
    AIM_LEFT: "1",
    WALL_HUG: cfg.wall,
  });

  const bestS3 = path.join(REPO, "runs/mp_s3_effcp2", tag, "best_effcp2.replay");
  if (!fs.existsSync(bestS3)) {
    console.log(`[Round ${round}] No improved S3 saved, advancing.`);
    continue;
  }
  // Feed improved S3 back into this slot for future rounds!
  cfg.path = path.relative(REPO, bestS3);

  // 2. Splice S3 -> S4
  const splicedPath = path.join(REPO, "runs/mp_s3_effcp2", tag, "spliced.replay");
  if (!runNode(["scripts/tas/splice_s3_to_s4.mjs", bestS3, currentWRPath, splicedPath])) continue;

  // 3. Close S4 with 1000Hz CMA-ES (350 gens)
  runNode(["scripts/tas/mp_cmaes_pwm.mjs", splicedPath, "18450", String(N_PROCS), "350", "48", "1", "0.04"]);
  const bestCma1 = path.join(REPO, "runs/cmaes_pwm/best_cma.replay");
  const cmaCandidate = fs.existsSync(bestCma1) ? bestCma1 : findBestInDir(path.join(REPO, "runs/cmaes_pwm"), "cma_");
  if (!cmaCandidate) continue;

  // Check if already a new WR
  let candBestPath = cmaCandidate;
  let v1 = verifyFull(cmaCandidate);
  console.log(`[Round ${round}] After CMA-PWM #1: ${v1 ? (v1.fin/1000).toFixed(3) + "s@" + v1.finV.toFixed(1) : "DNF"}`);

  // 4. Jump-2 Air + Ramp polish (200 gens)
  const j2Tag = `auto_j2_r${round}`;
  runNode(["scripts/tas/mp_cmaes_jump2_air.mjs", candBestPath, String(N_PROCS), "200", "35.0", j2Tag]);
  const j2Best = findBestInDir(path.join(REPO, "runs/cmaes_jump2", j2Tag), "j2_");
  if (j2Best) {
    const v2 = verifyFull(j2Best);
    console.log(`[Round ${round}] After Jump-2 CMA: ${v2 ? (v2.fin/1000).toFixed(3) + "s@" + v2.finV.toFixed(1) : "DNF"}`);
    if (v2 && (!v1 || v2.fin < v1.fin)) { candBestPath = j2Best; v1 = v2; }
  }

  // 5. Final Deck polish if close to WR (< bestWR + 50ms)
  if (v1 && v1.fin < bestWR + 50) {
    runNode(["scripts/tas/mp_cmaes_pwm.mjs", candBestPath, "18450", String(N_PROCS), "350", "48", "1", "0.02"]);
    const postBest = findBestInDir(path.join(REPO, "runs/cmaes_pwm"), "cma_");
    if (postBest) {
      const v3 = verifyFull(postBest);
      if (v3 && v3.fin < v1.fin) { candBestPath = postBest; v1 = v3; }
    }
  }

  // 6. Save if new verified WR!
  if (v1 && v1.fin < bestWR) {
    bestWR = v1.fin;
    const tStr = (bestWR / 1000).toFixed(3);
    const wrFile = path.join(REPO, `replays/summer1_wr_${tStr}s.replay`);
    const latestFile = path.join(REPO, "replays/summer1_wr_latest.replay");
    const data = fs.readFileSync(candBestPath, "utf8");
    fs.writeFileSync(wrFile, data);
    fs.writeFileSync(latestFile, data);
    currentWRPath = wrFile;
    console.log(`\n🏆🏆🏆 NEW VERIFIED ALL-TIME WR: ${tStr}s @ ${v1.finV.toFixed(1)} km/h | CP0=${(v1.cp0/1000).toFixed(3)}s CP1=${(v1.cp1/1000).toFixed(3)}s CP2=${(v1.cp2/1000).toFixed(3)}s@${v1.cp2V.toFixed(1)} | minY=${v1.minY.toFixed(3)} -> ${wrFile}\n`);
    if (bestWR <= 21823) {
      console.log(`🎉🎉🎉 SUB-21.824s TAS WORLD RECORD BROKEN: ${tStr}s!! STOPPING LOOP! 🎉🎉🎉`);
      break;
    }
  }
}

console.log(`=== AUTONOMOUS WR LOOP DONE | Best Verified WR: ${(bestWR/1000).toFixed(3)}s ===`);

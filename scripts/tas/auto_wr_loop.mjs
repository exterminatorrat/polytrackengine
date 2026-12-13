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

const wrDir = path.join(REPO, "replays");
let currentWRPath = findBestInDir(wrDir, "summer1_wr_") || path.join(REPO, "replays/summer1_wr_latest.replay");
let bestWR = verifyFull(currentWRPath)?.fin || 21908;
console.log(`=== AUTONOMOUS WR LOOP v5 (WIDE-PP + RESIDUAL 1000Hz PWM, 11.5/11.5 law) | Procs=${N_PROCS} | Rounds=${MAX_ROUNDS} | Baseline WR=${(bestWR/1000).toFixed(3)}s (${path.basename(currentWRPath)}) ===`);

const WIDE_SEED = "runs/cmaes_s3_wide_pp/wide_pp_r2/wpp_14800_cp2_14.825s.replay";
const cfgs = [
  { name: "wpp_wr_s06",   src: "wr",    sigma: "0.06", gens: "600" },
  { name: "wpp_chain_s04",src: "chain", sigma: "0.04", gens: "600" },
  { name: "wpp_wide_s06", src: "wide",  sigma: "0.06", gens: "600" },
  { name: "wpp_chain_s03",src: "chain", sigma: "0.03", gens: "600" },
];
let chainSeed = null;

for (let round = 1; round <= MAX_ROUNDS; round++) {
  const cfg = cfgs[(round - 1) % cfgs.length];
  let seedPath = path.relative(REPO, currentWRPath);
  if (cfg.src === "chain" && chainSeed && fs.existsSync(chainSeed)) seedPath = path.relative(REPO, chainSeed);
  else if (cfg.src === "wide" && fs.existsSync(path.join(REPO, WIDE_SEED))) seedPath = WIDE_SEED;

  const tag = `auto5_r${round}_${cfg.name}`;
  const roundDir = path.join(REPO, "runs/cmaes_s3_wide_pp", tag);
  if (fs.existsSync(roundDir)) fs.rmSync(roundDir, { recursive: true, force: true });
  console.log(`\n==================== ROUND ${round}/${MAX_ROUNDS} (${tag}) | Seed=${seedPath} | Current WR=${(bestWR/1000).toFixed(3)}s ====================`);

  // 1. S3 Hybrid Wide-Sweep + Closed-Loop Pure-Pursuit + 16 Residual 1000Hz PWM Knots
  runNode(["scripts/tas/mp_cmaes_s3_wide_pp.mjs", seedPath, String(N_PROCS), cfg.gens, tag, cfg.sigma]);

  const bestS3 = path.join(roundDir, "best_wide_pp.replay");
  if (!fs.existsSync(bestS3)) {
    console.log(`[Round ${round}] No improved Wide-PP saved, advancing.`);
    continue;
  }
  chainSeed = bestS3;

  // 2. Splice S3 -> S4 using current best WR's tail
  const splicedPath = path.join(roundDir, "spliced.replay");
  if (!runNode(["scripts/tas/splice_s3_to_s4.mjs", bestS3, currentWRPath, splicedPath])) continue;

  // Clean old cma_*.replay so we always pick this round's best!
  const cmaDir = path.join(REPO, "runs/cmaes_pwm");
  if (fs.existsSync(cmaDir)) {
    for (const f of fs.readdirSync(cmaDir)) {
      if (f.startsWith("cma_") || f === "best_cma.replay") fs.unlinkSync(path.join(cmaDir, f));
    }
  }

  // 3. Close S4 with 1000Hz CMA-ES (400 gens)
  runNode(["scripts/tas/mp_cmaes_pwm.mjs", splicedPath, "18400", String(N_PROCS), "400", "48", "1", "0.045"]);
  const cmaCandidate = findBestInDir(cmaDir, "cma_");
  if (!cmaCandidate) continue;

  // Copy candidate out of cmaDir so later cmaDir cleanup NEVER unlinks it!
  const safeCandPath = path.join(roundDir, "round_cand.replay");
  fs.copyFileSync(cmaCandidate, safeCandPath);
  let candBestPath = safeCandPath;
  let v1 = verifyFull(candBestPath);
  console.log(`[Round ${round}] After CMA-PWM #1: ${v1 ? (v1.fin/1000).toFixed(3) + "s@" + v1.finV.toFixed(1) : "DNF"}`);

  // 4. Joint Jump-2 + Final Deck CMA-ES (350 gens)
  const j2Tag = `auto5_s4j_r${round}`;
  runNode(["scripts/tas/mp_cmaes_s4_joint.mjs", candBestPath, String(N_PROCS), "350", "0.035", j2Tag]);
  const j2Best = path.join(REPO, "runs/cmaes_s4_joint", j2Tag, "best_s4j.replay");
  if (fs.existsSync(j2Best)) {
    const v2 = verifyFull(j2Best);
    console.log(`[Round ${round}] After Joint-S4 CMA: ${v2 ? (v2.fin/1000).toFixed(3) + "s@" + v2.finV.toFixed(1) : "DNF"}`);
    if (v2 && (!v1 || v2.fin < v1.fin)) {
      fs.copyFileSync(j2Best, safeCandPath);
      v1 = v2;
    }
  }

  // 5. Final Deck 1000Hz polish if within 40ms of WR
  if (v1 && v1.fin < bestWR + 40) {
    if (fs.existsSync(cmaDir)) {
      for (const f of fs.readdirSync(cmaDir)) {
        if (f.startsWith("cma_") || f === "best_cma.replay") fs.unlinkSync(path.join(cmaDir, f));
      }
    }
    runNode(["scripts/tas/mp_cmaes_pwm.mjs", candBestPath, "18400", String(N_PROCS), "400", "48", "1", "0.025"]);
    const postBest = findBestInDir(cmaDir, "cma_");
    if (postBest) {
      const v3 = verifyFull(postBest);
      if (v3 && v3.fin < v1.fin) {
        fs.copyFileSync(postBest, safeCandPath);
        v1 = v3;
      }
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
    chainSeed = null;
    console.log(`\n🏆🏆🏆 NEW VERIFIED ALL-TIME WR: ${tStr}s @ ${v1.finV.toFixed(1)} km/h | CP0=${(v1.cp0/1000).toFixed(3)}s CP1=${(v1.cp1/1000).toFixed(3)}s CP2=${(v1.cp2/1000).toFixed(3)}s@${v1.cp2V.toFixed(1)} | minY=${v1.minY.toFixed(3)} -> ${wrFile}\n`);
    if (bestWR <= 21823) {
      console.log(`🎉🎉🎉 SUB-21.824s TAS WORLD RECORD BROKEN: ${tStr}s!! STOPPING LOOP! 🎉🎉🎉`);
      break;
    }
  }
}

console.log(`=== AUTONOMOUS WR LOOP DONE | Best Verified WR: ${(bestWR/1000).toFixed(3)}s ===`);

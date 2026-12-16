// Promote a candidate replay into the tracked `replays/` set when it beats the current best.
//
//   node scripts/wr/promote.mjs <track> <candidate.replay>
//
// It re-simulates the candidate from frame 0 on the real track, refuses anything that does not
// finish on track, and only then writes `replays/<track>_wr_<time>s.replay` plus the
// `replays/manifest.json` entry the replay theatre reads.
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { verifyReplay } from "./gen_lap.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

const [trackName, candidate] = process.argv.slice(2);
if (!trackName || !candidate) {
  console.error("usage: node scripts/wr/promote.mjs <track> <candidate.replay>");
  process.exit(1);
}

const bestOf = (track) => {
  const dir = path.join(REPO, "replays");
  let best = null, bestMs = Infinity;
  for (const f of fs.readdirSync(dir)) {
    const m = f.match(new RegExp(`^${track}_wr_(\\d+\\.\\d+)s\\.replay$`));
    if (!m) continue;
    const ms = Math.round(parseFloat(m[1]) * 1000);
    if (ms < bestMs) { bestMs = ms; best = f; }
  }
  return { file: best, ms: bestMs };
};

const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
const toggles = ReplayRecorder.deserialize(fs.readFileSync(candidate, "utf8").trim());
const ver = verifyReplay(sim, track, toggles, { maxSec: 120 });
if (!ver.finished) {
  console.log(JSON.stringify({ track: trackName, promoted: false, reason: "candidate does not finish on track", minY: +ver.minY.toFixed(2) }));
  process.exit(2);
}

const current = bestOf(trackName);
if (ver.fin >= current.ms) {
  console.log(JSON.stringify({ track: trackName, promoted: false, reason: "not faster than current best", candidateMs: ver.fin, bestMs: current.ms }));
  process.exit(3);
}

const timeS = ver.fin / 1000;
const file = `${trackName}_wr_${timeS.toFixed(3)}s.replay`;
fs.writeFileSync(path.join(REPO, "replays", file), fs.readFileSync(candidate));

const manifestPath = path.join(REPO, "replays/manifest.json");
const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, "utf8")) : [];
const entry = {
  file,
  track: trackName,
  timeMs: ver.fin,
  kind: "wr",
  campaign: "sigma-delta-cmaes",
  seed: current.file || "game-import",
  notes: `gates ${ver.gates.join("/")} ms, minY ${ver.minY.toFixed(2)}, improved ${current.ms - ver.fin} ms`,
};
const existing = manifest.findIndex((e) => e.file === file);
if (existing >= 0) manifest[existing] = entry;
else manifest.push(entry);
fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);

console.log(JSON.stringify({ track: trackName, promoted: true, timeS: +timeS.toFixed(3), improvedMs: current.ms - ver.fin, gates: ver.gates, file }));

// Import a run from the real PolyTrack game and turn it into one of this repo's replays.
//
// The game keeps a player's personal best (with its input recording) in localStorage under
// keys like `polytrack_v4_prod_record_<track>`. Paste that record, or the raw recording code
// the game's share button produces, and this writes a verified `replays/` artefact plus the
// manifest entry the replay theatre reads.
//
//   node scripts/wr/import_game_record.mjs --track summer2 --in record.json
//   node scripts/wr/import_game_record.mjs --track summer2 --string "PolyTrack2..."
//   node scripts/wr/import_game_record.mjs --track summer2 --localstorage /tmp/profile/...
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";
import { verifyReplay } from "./gen_lap.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

/** Find anything inside an arbitrary JSON blob that decodes as a toggle recording. */
export function findRecording(node, depth = 0) {
  if (node == null || depth > 6) return null;
  if (typeof node === "string") {
    if (node.length < 24) return null;
    const stripped = node.trim().replace(/^PolyTrack2?/, "");
    try {
      const toggles = ReplayRecorder.deserialize(stripped);
      if (toggles && toggles.up) return stripped;
    } catch {
      return null;
    }
    return null;
  }
  if (Array.isArray(node)) {
    for (const item of node) {
      const hit = findRecording(item, depth + 1);
      if (hit) return hit;
    }
    return null;
  }
  if (typeof node === "object") {
    const preferred = ["carRecording", "recording", "replay", "ghost", "toggles", "inputs"];
    for (const key of preferred) {
      if (key in node) {
        const hit = findRecording(node[key], depth + 1);
        if (hit) return hit;
      }
    }
    for (const value of Object.values(node)) {
      const hit = findRecording(value, depth + 1);
      if (hit) return hit;
    }
  }
  return null;
}

/** Re-simulate a recording on a track, then write the replay plus its manifest entry. */
export async function importRecording(trackName, payload, { write = true } = {}) {
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
  const toggles = ReplayRecorder.deserialize(payload);
  const ver = verifyReplay(sim, track, toggles, { maxSec: 180 });
  if (!ver.finished) {
    return { track: trackName, imported: false, reason: "recording does not finish on this track", minY: +ver.minY.toFixed(2) };
  }
  const timeS = ver.fin / 1000;
  const file = `${trackName}_wr_${timeS.toFixed(3)}s.replay`;
  const outPath = path.join(REPO, "replays", file);
  const summary = { track: trackName, imported: true, timeS: +timeS.toFixed(3), out: path.relative(REPO, outPath), gates: ver.gates, minY: +ver.minY.toFixed(2) };
  if (!write) return summary;

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, payload);

  const manifestPath = path.join(REPO, "replays/manifest.json");
  const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, "utf8")) : [];
  const entry = {
    file,
    track: trackName,
    timeMs: ver.fin,
    kind: "wr",
    campaign: "game-import",
    seed: "human",
    notes: `Imported from the live game; gates ${ver.gates.join("/")} ms, minY ${ver.minY.toFixed(2)}`,
  };
  const existing = manifest.findIndex((e) => e.file === file);
  if (existing >= 0) manifest[existing] = entry;
  else manifest.push(entry);
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
  return summary;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const trackName = process.argv[2] && !process.argv[2].startsWith("--") ? process.argv[2] : argOf("track", "summer2");
  const inPath = argOf("in", null);
  let payload = argOf("string", null);
  if (!payload && inPath) {
    const text = fs.readFileSync(inPath, "utf8").trim();
    try {
      payload = findRecording(JSON.parse(text)) || findRecording({ v: text });
    } catch {
      payload = findRecording({ v: text });
    }
  }
  if (!payload) {
    console.error("No toggle recording found in the input. Paste either the game's record JSON or the raw recording code.");
    process.exit(1);
  }
  const summary = await importRecording(trackName, payload);
  console.log(JSON.stringify(summary));
  if (!summary.imported) process.exit(2);
}

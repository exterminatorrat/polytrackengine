// Calibration scan: extract (CP3 time, CP3 speed, Jump-2 launch speed, projX, real finish) for every
// finished clean lap under runs/ and replays/, so deck-time sensitivity can be fitted instead of
// guessed. Writes runs/lap_features.json for e.g.
//   deck_ms = a*cp3V + b*launchV + c*projX + d   (fit with numpy lstsq over the JSON)
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const OUT_PATH = path.join(REPO, "runs/lap_features.json");

const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(TRACK_PATH);
const carId = sim.createCar(track);

function walk(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name === "node_modules" || e.name === ".git" || e.name === "vendor") continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (e.name.endsWith(".replay")) out.push(p);
  }
  return out;
}

const files = [...walk(path.join(REPO, "runs")), ...walk(path.join(REPO, "replays"))];
const rows = [];
for (const file of files) {
  let toggles;
  try {
    toggles = ReplayRecorder.deserialize(fs.readFileSync(file, "utf8").trim());
  } catch {
    continue;
  }
  sim.resetCar(carId);
  let s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, 0), 1);
  let cp3F = -1, cp3V = 0, launchF = -1, launchV = 0, projX = 0, minY = 1e9, fin = -1;
  let px = s.position.x;
  for (let f = 1; f < 26000; f++) {
    s = sim.step(carId, ReplayRecorder.getControlsAtFrame(toggles, f), 1);
    if (s.position.y < minY) minY = s.position.y;
    if (cp3F < 0 && s.nextCheckpointIndex >= 3) {
      cp3F = f + 1;
      cp3V = s.speedKmh;
    }
    if (cp3F > 0 && launchF < 0 && s.position.z >= -25 && s.position.x >= -105.5 && s.position.x <= -86 && s.position.y >= 11.5) {
      launchF = f + 1;
      launchV = s.speedKmh;
      projX = s.position.x + 3.5 * (s.position.x - px) * 1000; // launchVx in m/s, mp_s3_effcp2 convention
    }
    px = s.position.x;
    if (s.hasFinished) {
      fin = f + 1;
      break;
    }
  }
  if (fin > 0 && minY >= 0.22 && cp3F > 0) {
    rows.push({ file: path.relative(REPO, file), fin, cp3F, cp3V, launchF, launchV, projX, minY });
  }
}

fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
fs.writeFileSync(OUT_PATH, JSON.stringify(rows, null, 1));
console.log(`scanned ${files.length} replays -> ${rows.length} clean finishing laps in ${path.relative(REPO, OUT_PATH)}`);
sim.dispose();

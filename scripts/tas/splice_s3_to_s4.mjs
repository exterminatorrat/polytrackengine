import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

// CLI: node scripts/tas/splice_s3_to_s4.mjs <s3Replay> <tailReplay> <outReplay>
// Sweeps Jump-2 WD->WS transition time around z=-25 lip and splices tailReplay's WS/WSA/FinalDeck.
const S3_PATH = process.argv[2];
const TAIL_PATH = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.909s.replay");
const OUT_PATH = process.argv[4] || path.join(REPO, "runs/s3_arcpwm/spliced_latest.replay");

const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(TRACK_PATH);
const carId = sim.createCar(track);

const s3T = ReplayRecorder.deserialize(fs.readFileSync(S3_PATH, "utf8").trim());
const tailT = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());

// Find tail's Jump-2 WS start frame (first frame > 15200 with down=true)
let tailWS = 15473;
for (let f = 15200; f < 16000; f++) {
  const c = ReplayRecorder.getControlsAtFrame(tailT, f);
  if (c.down) { tailWS = f; break; }
}

// Find S3's launchF (z >= -25 after CP2)
sim.resetCar(carId);
let launchF = -1, cp1F = -1, cp2F = -1, cp2V = 0;
for (let f = 0; f < 16500; f++) {
  const s = sim.step(carId, ReplayRecorder.getControlsAtFrame(s3T, f), 1);
  if (cp1F === -1 && s.nextCheckpointIndex >= 2) cp1F = f + 1;
  if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f + 1; cp2V = s.speedKmh; }
  if (cp2F > 0 && s.position.z >= -25.0) { launchF = f + 1; break; }
}
if (launchF < 0) { console.error("S3 replay never reached Jump-2 lip!"); process.exit(1); }

const baseF = Math.max(0, launchF - 80);
sim.resetCar(carId);
for (let f = 0; f < baseF; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(s3T, f), 1);
const baseSnap = sim.snapshot();

let bestFin = 99999, bestX = 999, bestT = launchF, bestShift = 0, bestV = 0;

for (let tWS = launchF - 60; tWS <= launchF + 160; tWS += 10) {
  for (const deckShift of [-60, -30, 0, 30, 60]) {
    sim.restore(baseSnap);
    let fin = -1, finV = 0, minX = 999, minY = 999;
    for (let f = baseF; f < 22400; f++) {
      let c;
      if (f < tWS) {
        c = ReplayRecorder.getControlsAtFrame(s3T, f);
      } else {
        const tf = tailWS + (f - tWS) + (f > tWS + 2800 ? deckShift : 0);
        c = ReplayRecorder.getControlsAtFrame(tailT, Math.max(0, tf));
      }
      const s = sim.step(carId, c, 1, 22400);
      if (s.position.y < minY) minY = s.position.y;
      if (s.position.y < 0.22) break;
      if (s.position.x < minX) minX = s.position.x;
      if (s.hasFinished) { fin = f + 1; finV = s.speedKmh; break; }
    }
    const better = (fin > 0 && minY >= 0.22 && fin < bestFin) || (bestFin === 99999 && minX < bestX);
    if (better) {
      if (fin > 0 && minY >= 0.22) { bestFin = fin; bestV = finV; }
      bestX = minX; bestT = tWS; bestShift = deckShift;
    }
  }
}

// Save best spliced replay
const rec = new ReplayRecorder();
for (let f = 0; f < 22400; f++) {
  let c;
  if (f < bestT) {
    c = ReplayRecorder.getControlsAtFrame(s3T, f);
  } else {
    const tf = tailWS + (f - bestT) + (f > bestT + 2800 ? bestShift : 0);
    c = ReplayRecorder.getControlsAtFrame(tailT, Math.max(0, tf));
  }
  rec.recordFrame(c);
}
fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
fs.writeFileSync(OUT_PATH, rec.serialize());
console.log(`SPLICE DONE | CP1=${(cp1F / 1000).toFixed(3)}s CP2=${(cp2F / 1000).toFixed(3)}s@${cp2V.toFixed(1)} | bestT=${bestT} shift=${bestShift} | fin=${bestFin < 99999 ? (bestFin / 1000).toFixed(3) + "s@" + bestV.toFixed(1) : "DNF(minX=" + bestX.toFixed(1) + ")"} -> ${OUT_PATH}`);

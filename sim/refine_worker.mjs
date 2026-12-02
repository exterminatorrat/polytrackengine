import readline from "node:readline";
import { PolyTrackSim } from "./engine.mjs";
import { ReplayRecorder } from "./replay.mjs";

function normalizeToggles(toggles) {
  const out = {};
  for (const k of ["up", "right", "down", "left", "reset"]) {
    const arr = Array.isArray(toggles[k]) ? toggles[k].map((v) => Math.max(0, Math.round(v))) : [];
    arr.sort((a, b) => a - b);
    // Remove pairs of identical toggle frames (zero-duration pulses)
    const cleaned = [];
    for (let i = 0; i < arr.length; i++) {
      if (cleaned.length > 0 && cleaned[cleaned.length - 1] === arr[i]) {
        cleaned.pop();
      } else {
        cleaned.push(arr[i]);
      }
    }
    out[k] = cleaned;
  }
  return out;
}

function evaluateToggles(sim, track, toggles, maxFrames) {
  const norm = normalizeToggles(toggles);
  const eventSet = new Set([0, maxFrames]);
  for (const k of ["up", "right", "down", "left", "reset"]) {
    for (const f of norm[k]) {
      if (f > 0 && f < maxFrames) eventSet.add(f);
    }
  }
  const events = Array.from(eventSet).sort((a, b) => a - b);

  const carId = sim.createCar(track);
  try {
    let lastState = null;
    for (let i = 0; i < events.length - 1; i++) {
      const f0 = events[i];
      const f1 = events[i + 1];
      if (f1 <= f0) continue;
      const controls = ReplayRecorder.getControlsAtFrame(norm, f0);
      lastState = sim.step(carId, controls, f1 - f0, maxFrames);
      if (lastState.hasFinished) {
        return {
          hasFinished: true,
          finishFrames: lastState.finishFrames,
          checkpoint: lastState.checkpoint,
        };
      }
      if (lastState.frames >= maxFrames) {
        break;
      }
    }
    return {
      hasFinished: false,
      finishFrames: null,
      checkpoint: lastState ? lastState.checkpoint : 0,
    };
  } finally {
    sim.deleteCar(carId);
  }
}

async function main() {
  const trackPath = process.argv[2];
  if (!trackPath) {
    console.error("Usage: node sim/refine_worker.mjs <trackPath>");
    process.exit(1);
  }

  const sim = await PolyTrackSim.create();
  const track = sim.loadTrackFile(trackPath);

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    const req = JSON.parse(line);
    if (req.cmd === "decode") {
      const toggles = ReplayRecorder.deserialize(req.replay);
      process.stdout.write(JSON.stringify({ toggles }) + "\n");
    } else if (req.cmd === "encode") {
      const rec = new ReplayRecorder();
      rec.toggles = normalizeToggles(req.toggles);
      process.stdout.write(JSON.stringify({ replay: rec.serialize() }) + "\n");
    } else if (req.cmd === "eval") {
      const res = evaluateToggles(sim, track, req.toggles, req.maxFrames ?? 60000);
      process.stdout.write(JSON.stringify(res) + "\n");
    } else if (req.cmd === "close") {
      sim.dispose();
      process.stdout.write(JSON.stringify({ ok: true }) + "\n");
      rl.close();
      process.exit(0);
    } else {
      process.stdout.write(JSON.stringify({ error: `Unknown cmd: ${req.cmd}` }) + "\n");
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

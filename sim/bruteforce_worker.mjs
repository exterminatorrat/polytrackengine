import path from "node:path";
import readline from "node:readline";
import { PolyTrackSim, parseCarState } from "./engine.mjs";
import { ReplayRecorder } from "./replay.mjs";

const CAR_STATE_BUFFER_BYTES = 227;
const CHANNELS = ["up", "right", "down", "left", "reset"];

function normalizeToggles(toggles) {
  const out = {};
  for (const k of CHANNELS) {
    const arr = Array.isArray(toggles?.[k])
      ? toggles[k].map((v) => Math.max(0, Math.round(v)))
      : [];
    arr.sort((a, b) => a - b);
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

function buildEvents(normToggles, maxFrames) {
  const eventSet = new Set([0, maxFrames]);
  for (const k of CHANNELS) {
    for (const f of normToggles[k]) {
      if (f > 0 && f < maxFrames) eventSet.add(f);
    }
  }
  return Array.from(eventSet).sort((a, b) => a - b);
}

function peekFrameMetrics(heap, dv, ptr) {
  const frames = heap[ptr + 4] | (heap[ptr + 5] << 8) | (heap[ptr + 6] << 16);
  const speedKmh = dv.getFloat32(ptr + 7, true);
  const flags = heap[ptr + 11];
  const hasFinished = (flags & 2) !== 0;
  const cpOff = ptr + (hasFinished ? 15 : 12);
  const nextCheckpointIndex = dv.getUint16(cpOff, true);

  const impOff = ptr + (hasFinished ? 45 : 42);
  const numImp = heap[impOff];
  let frameMaxImpulse = 0;
  if (numImp > 0) {
    for (let k = 0; k < numImp; k++) {
      const val = dv.getFloat32(impOff + 1 + k * 4, true);
      if (val > frameMaxImpulse) frameMaxImpulse = val;
    }
  }

  return { frames, speedKmh, hasFinished, nextCheckpointIndex, frameMaxImpulse };
}

function readParsedState(sim, ptr) {
  return parseCarState(new Uint8Array(sim.mod.HEAPU8.buffer, ptr, CAR_STATE_BUFFER_BYTES));
}

function analyzeReplay(sim, track, replayStr, maxFrames = 60000) {
  const toggles = normalizeToggles(ReplayRecorder.deserialize(replayStr));
  const events = buildEvents(toggles, maxFrames);
  const carId = sim.createCar(track);
  const ptr = sim.stateBufPtr;
  const mod = sim.mod;

  let heap = mod.HEAPU8;
  let dv = new DataView(heap.buffer);
  let prevCp = 0;
  let maxImpulse = 0;
  let maxSpeedKmh = 0;
  let hasFinished = false;
  let finishFrames = null;
  const checkpointEvents = [];

  try {
    outer: for (let i = 0; i < events.length - 1; i++) {
      const f0 = events[i];
      const f1 = events[i + 1];
      if (f1 <= f0) continue;
      const ctrl = ReplayRecorder.getControlsAtFrame(toggles, f0);
      const up = !!ctrl.up;
      const right = !!ctrl.right;
      const down = !!ctrl.down;
      const left = !!ctrl.left;
      const reset = !!ctrl.reset;

      const steps = f1 - f0;
      for (let s = 0; s < steps; s++) {
        mod.ccall(
          "updateCarModel",
          "void",
          ["number", "boolean", "boolean", "boolean", "boolean", "boolean", "number"],
          [carId, up, right, down, left, reset, ptr]
        );
        if (mod.HEAPU8.buffer !== dv.buffer) {
          heap = mod.HEAPU8;
          dv = new DataView(heap.buffer);
        }
        const m = peekFrameMetrics(heap, dv, ptr);
        if (m.speedKmh > maxSpeedKmh) maxSpeedKmh = m.speedKmh;
        if (m.frameMaxImpulse > maxImpulse) maxImpulse = m.frameMaxImpulse;

        if (m.nextCheckpointIndex > prevCp) {
          const st = readParsedState(sim, ptr);
          for (let cp = prevCp; cp < m.nextCheckpointIndex; cp++) {
            checkpointEvents.push({
              cp,
              frame: st.frames,
              speedKmh: st.speedKmh,
              pos: st.position,
              quat: st.quaternion,
            });
          }
          prevCp = m.nextCheckpointIndex;
        }

        if (m.hasFinished) {
          const st = readParsedState(sim, ptr);
          hasFinished = true;
          finishFrames = st.finishFrames;
          break outer;
        }
        if (m.frames >= maxFrames) {
          break outer;
        }
      }
    }

    return {
      finishFrames,
      hasFinished,
      checkpointEvents,
      maxImpulse,
      maxSpeedKmh,
      toggles,
    };
  } finally {
    sim.deleteCar(carId);
  }
}

function evalSegment(
  sim,
  track,
  toggles,
  targetCp = -1,
  maxFrames = 60000,
  wallImpulseThreshold = 0
) {
  const norm = normalizeToggles(toggles);
  const events = buildEvents(norm, maxFrames);
  const carId = sim.createCar(track);
  const ptr = sim.stateBufPtr;
  const mod = sim.mod;

  let heap = mod.HEAPU8;
  let dv = new DataView(heap.buffer);
  let maxImpulse = 0;
  let lastFrames = 0;

  try {
    for (let i = 0; i < events.length - 1; i++) {
      const f0 = events[i];
      const f1 = events[i + 1];
      if (f1 <= f0) continue;
      const ctrl = ReplayRecorder.getControlsAtFrame(norm, f0);
      const up = !!ctrl.up;
      const right = !!ctrl.right;
      const down = !!ctrl.down;
      const left = !!ctrl.left;
      const reset = !!ctrl.reset;

      const steps = f1 - f0;
      for (let s = 0; s < steps; s++) {
        mod.ccall(
          "updateCarModel",
          "void",
          ["number", "boolean", "boolean", "boolean", "boolean", "boolean", "number"],
          [carId, up, right, down, left, reset, ptr]
        );
        if (mod.HEAPU8.buffer !== dv.buffer) {
          heap = mod.HEAPU8;
          dv = new DataView(heap.buffer);
        }
        const m = peekFrameMetrics(heap, dv, ptr);
        lastFrames = m.frames;
        if (m.frameMaxImpulse > maxImpulse) maxImpulse = m.frameMaxImpulse;

        if (wallImpulseThreshold > 0 && m.frameMaxImpulse >= wallImpulseThreshold) {
          const st = readParsedState(sim, ptr);
          return {
            reached: false,
            wallHit: true,
            frame: st.frames,
            speedKmh: st.speedKmh,
            pos: st.position,
            maxImpulse,
            hasFinished: false,
            finishFrames: null,
          };
        }

        if (targetCp === -1) {
          if (m.hasFinished) {
            const st = readParsedState(sim, ptr);
            return {
              reached: true,
              frame: st.finishFrames ?? st.frames,
              speedKmh: st.speedKmh,
              pos: st.position,
              maxImpulse,
              hasFinished: true,
              finishFrames: st.finishFrames,
            };
          }
        } else if (m.nextCheckpointIndex > targetCp) {
          const st = readParsedState(sim, ptr);
          return {
            reached: true,
            frame: st.frames,
            speedKmh: st.speedKmh,
            pos: st.position,
            maxImpulse,
            hasFinished: st.hasFinished,
            finishFrames: st.finishFrames,
          };
        }

        if (m.hasFinished || m.frames >= maxFrames) {
          const st = readParsedState(sim, ptr);
          return {
            reached: false,
            frame: st.frames,
            speedKmh: st.speedKmh,
            pos: st.position,
            maxImpulse,
            hasFinished: st.hasFinished,
            finishFrames: st.finishFrames,
          };
        }
      }
    }

    const st = readParsedState(sim, ptr);
    return {
      reached: false,
      frame: lastFrames,
      speedKmh: st.speedKmh,
      pos: st.position,
      maxImpulse,
      hasFinished: false,
      finishFrames: null,
    };
  } finally {
    sim.deleteCar(carId);
  }
}

async function main() {
  const assetDir = process.env.POLYTRACK_ASSET_DIR || path.resolve("vendor/polytrack/0.6.3");
  const trackPath =
    process.argv[2] || path.join(assetDir, "tracks/official/summer1.track");

  const sim = await PolyTrackSim.create(assetDir);
  const track = sim.loadTrackFile(trackPath);

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    const req = JSON.parse(line);
    if (req.cmd === "decode") {
      const toggles = normalizeToggles(ReplayRecorder.deserialize(req.replay));
      process.stdout.write(JSON.stringify({ toggles }) + "\n");
    } else if (req.cmd === "encode") {
      const rec = new ReplayRecorder();
      rec.toggles = normalizeToggles(req.toggles);
      process.stdout.write(JSON.stringify({ replay: rec.serialize() }) + "\n");
    } else if (req.cmd === "analyze") {
      const res = analyzeReplay(sim, track, req.replay, req.maxFrames ?? 60000);
      process.stdout.write(JSON.stringify(res) + "\n");
    } else if (req.cmd === "eval_segment") {
      const res = evalSegment(
        sim,
        track,
        req.toggles,
        req.targetCp ?? -1,
        req.maxFrames ?? 60000,
        req.wallImpulseThreshold ?? 0
      );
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

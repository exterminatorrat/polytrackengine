import os from "node:os";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { PolyTrackSim } from "./engine.mjs";
import { ReplayRecorder } from "./replay.mjs";

const ASSET_DIR = path.resolve("vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");

if (!isMainThread) {
  // Multi-worker benchmark child
  const { ticks } = workerData;
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const t0 = performance.now();
  const state = sim.step(carId, { up: true, right: false, down: false, left: false, reset: false }, ticks);
  const dt = (performance.now() - t0) / 1000;
  sim.dispose();
  parentPort.postMessage({ ticks, dt, speedKmh: state.speedKmh, frames: state.frames });
  process.exit(0);
}

async function runBenchmark() {
  const tInit0 = performance.now();
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const initMs = performance.now() - tInit0;

  const deterministic = sim.testDeterminism();
  console.log(`PolyTrackSim initialized in ${initMs.toFixed(1)} ms | testDeterminism() = ${deterministic}`);
  if (!deterministic) {
    throw new Error("Physics WASM failed built-in determinism test!");
  }

  const track = sim.loadTrackFile(TRACK_PATH);
  console.log(
    `Loaded track "${track.metadata.name}" by ${track.metadata.author}: ` +
      `${track.parts.length} parts, ${track.checkpoints.length} checkpoints, ${track.finishes.length} finish(es)`
  );
  console.log("Start transform:", track.startTransform);

  // 1. Sanity rollout + ReplayRecorder determinism check (3 seconds = 3000 physics ticks)
  const carId = sim.createCar(track);
  const recorder = new ReplayRecorder();
  const rolloutFrames = 3000;
  let state = null;
  for (let f = 0; f < rolloutFrames; f++) {
    const ctrl = {
      up: true,
      right: f >= 1500 && f < 2200,
      down: false,
      left: f >= 2400 && f < 2700,
      reset: false,
    };
    recorder.recordFrame(ctrl);
    state = sim.step(carId, ctrl, 1);
  }
  const replayStr = recorder.serialize();
  console.log(
    `Rollout @ ${state.frames}ms: speed=${state.speedKmh.toFixed(2)} km/h, ` +
      `pos=(${state.position.x.toFixed(2)}, ${state.position.y.toFixed(2)}, ${state.position.z.toFixed(2)}), ` +
      `nextCP=${state.nextCheckpointIndex}, wheelContacts=${state.wheelContact.map((w) => (w ? 1 : 0)).join("")}, ` +
      `replayLen=${replayStr.length} chars`
  );

  // Replay round-trip parity check
  const decodedToggles = ReplayRecorder.deserialize(replayStr);
  sim.resetCar(carId);
  let replayState = null;
  for (let f = 0; f < rolloutFrames; f++) {
    const ctrl = ReplayRecorder.getControlsAtFrame(decodedToggles, f);
    replayState = sim.step(carId, ctrl, 1);
  }
  const posMatch =
    state.position.x === replayState.position.x &&
    state.position.y === replayState.position.y &&
    state.position.z === replayState.position.z &&
    state.speedKmh === replayState.speedKmh &&
    state.frames === replayState.frames;
  console.log(`Replay round-trip bit-exact match: ${posMatch}`);
  if (!posMatch) {
    throw new Error("Replay round-trip mismatch!");
  }

  // 2. Single-worker throughput benchmark (20,000 physics ticks = 20s of race time)
  sim.resetCar(carId);
  const singleTicks = 20000;
  const t1 = performance.now();
  sim.step(carId, { up: true, right: false, down: false, left: false, reset: false }, singleTicks);
  const dtSingle = (performance.now() - t1) / 1000;
  const singleTps = singleTicks / dtSingle;
  console.log(
    `Single-worker: ${singleTicks} ticks in ${(dtSingle * 1000).toFixed(1)} ms ` +
      `=> ${Math.round(singleTps).toLocaleString()} ticks/s (${(singleTps / 1000).toFixed(1)}x realtime, ` +
      `${Math.round(singleTps / 50).toLocaleString()} RL steps/s @ 20Hz)`
  );
  sim.dispose();

  // 3. Multi-worker throughput benchmark across all CPU cores
  const numWorkers = os.cpus().length;
  const ticksPerWorker = 20000;
  const tMulti0 = performance.now();
  const results = await Promise.all(
    Array.from({ length: numWorkers }, () => {
      return new Promise((resolve, reject) => {
        const w = new Worker(new URL(import.meta.url), {
          workerData: { ticks: ticksPerWorker },
        });
        w.on("message", resolve);
        w.on("error", reject);
      });
    })
  );
  const dtMultiWall = (performance.now() - tMulti0) / 1000;
  const maxWorkerDt = Math.max(...results.map((r) => r.dt));
  const totalTicks = numWorkers * ticksPerWorker;
  const aggTps = totalTicks / maxWorkerDt;
  console.log(
    `Multi-worker (${numWorkers} cores): ${totalTicks.toLocaleString()} ticks in ${(maxWorkerDt * 1000).toFixed(1)} ms sim time ` +
      `(${(dtMultiWall * 1000).toFixed(1)} ms incl. worker boot) => ` +
      `${Math.round(aggTps).toLocaleString()} ticks/s (${(aggTps / 1000).toFixed(1)}x realtime, ` +
      `${Math.round(aggTps / 50).toLocaleString()} RL steps/s @ 20Hz)`
  );
}

runBenchmark().catch((err) => {
  console.error(err);
  process.exit(1);
});

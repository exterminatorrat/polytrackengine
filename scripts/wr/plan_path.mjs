// Build a drivable route plan for any PolyTrack track and save it as JSON.
//
//   node scripts/wr/plan_path.mjs <track> [--cell 1] [--spacing 2] [--slope 0.7]
//                                  [--out runs/<track>/plan.json]
import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { TrackRaycaster } from "../../sim/geometry.mjs";
import { buildRoadGrid, buildTrackPath } from "../../sim/roadgrid.mjs";

const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");

const argOf = (name, dflt = null) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};

const trackName = process.argv[2];
if (!trackName) {
  console.error("usage: node scripts/wr/plan_path.mjs <track> [--cell 1] [--spacing 2] [--slope 0.7] [--out plan.json]");
  process.exit(1);
}
const cell = Number(argOf("cell", 1.0));
const spacing = Number(argOf("spacing", 2.0));
const maxSlope = Number(argOf("slope", 0.7));
const outPath = argOf("out", path.join(REPO, `runs/${trackName}/plan.json`));

const t0 = performance.now();
const sim = await PolyTrackSim.create(ASSET_DIR);
const track = sim.loadTrackFile(path.join(ASSET_DIR, `tracks/official/${trackName}.track`));
const raycaster = new TrackRaycaster(track, sim.partMetaById);
const grid = buildRoadGrid(sim, track, { cell });
const plan = buildTrackPath(sim, track, raycaster, { cell, spacing, maxSlope, grid });

plan.track = trackName;
plan.trackFile = `vendor/polytrack/0.6.3/tracks/official/${trackName}.track`;
plan.startPosition = track.startTransform.position;
plan.gates = plan.gateIndex.map((idx) => ({ index: idx, arcMeters: idx * plan.spacing }));
plan.buildMs = Math.round(performance.now() - t0);

// sanity diagnostics
let maxGrade = 0, maxGap = 0;
for (let i = 1; i < plan.points.length; i++) {
  const a = plan.points[i - 1], b = plan.points[i];
  const dy = Math.abs(b[1] - a[1]);
  const horiz = Math.hypot(b[0] - a[0], b[2] - a[2]) || 1e-6;
  maxGrade = Math.max(maxGrade, dy / horiz);
  maxGap = Math.max(maxGap, dy);
}
plan.diagnostics = {
  points: plan.points.length,
  totalLengthM: Math.round(plan.totalLength),
  maxGrade: +maxGrade.toFixed(2),
  maxStepM: +maxGap.toFixed(2),
  freeWidth: plan.widths.filter((_, i) => i % 2 === 0).map((l, i) => l + plan.widths[i * 2 + 1]),
};
const free = plan.diagnostics.freeWidth;
free.sort((a, b) => a - b);
plan.diagnostics.freeWidth = {
  min: +free[0].toFixed(1),
  p10: +free[Math.floor(free.length * 0.1)].toFixed(1),
  median: +free[Math.floor(free.length / 2)].toFixed(1),
  max: +free[free.length - 1].toFixed(1),
};

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, JSON.stringify(plan));
console.log(JSON.stringify({
  out: path.relative(REPO, outPath),
  points: plan.diagnostics.points,
  totalLengthM: plan.diagnostics.totalLengthM,
  maxGrade: plan.diagnostics.maxGrade,
  maxStepM: plan.diagnostics.maxStepM,
  freeWidth: plan.diagnostics.freeWidth,
  gates: plan.gateIndex,
  gatesArcM: plan.gates.map((g) => Math.round(g.arcMeters)),
  gridInfo: plan.gridInfo,
  buildMs: plan.buildMs,
}));

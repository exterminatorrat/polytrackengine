import fs from "node:fs";
import path from "node:path";
import { PolyTrackSim } from "../sim/engine.mjs";
import { ReplayRecorder } from "../sim/replay.mjs";
import { PART_SIZE, ROTATION_QUATERNIONS } from "../sim/track.mjs";

const VERSION = process.env.POLYTRACK_VERSION || "0.6.3";
const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const VENDOR_DIR = path.join(REPO, "vendor/polytrack", VERSION);
const REPLAYS_DIR = path.join(REPO, "replays");
const OUT_DIR = path.join(REPO, "site", "data");
const MODELS_OUT_DIR = path.join(REPO, "site", "models");
const SAMPLE_EVERY = Number(process.env.SAMPLE_EVERY || 10);
const MAX_RUNS = Number(process.env.MAX_RUNS || 40);

function extractPartVisualTable(vendorDir) {
  const bundlePath = path.join(vendorDir, "main.bundle.js");
  const s = fs.readFileSync(bundlePath, "utf8");
  const enumStart = s.indexOf('e[e.Straight=0]="Straight"');
  const enumStr = s.slice(enumStart, s.indexOf("}(", enumStart));
  const nameToId = {};
  for (const m of enumStr.matchAll(/e\[e\.(\w+)=(\d+)\]/g)) nameToId[m[1]] = Number(m[2]);

  const table = {};
  const re = /new d\("[^"]+",[^,]+,s\.A\.(\w+),(\[\[.*?\]\]),/g;
  for (const m of s.matchAll(re)) {
    const id = nameToId[m[1]];
    if (id === undefined) continue;
    const raw = m[2]
      .replace(/!0/g, "true")
      .replace(/!1/g, "false")
      .replace(/Math\.PI/g, String(Math.PI))
      .replace(/new c\.Pq0\(([^)]+)\)/g, "[$1]")
      .replace(/new c\.T20\(\)\.setFromAxisAngle\(new c\.Pq0\(([^)]+)\),([^)]+)\)/g, "{axis:[$1],angle:$2}");
    try {
      table[id] = Function("return " + raw)();
    } catch {}
  }
  return table;
}

const r2 = (n) => Math.round(n * 100) / 100;

function trackNameFor(file) {
  const m = /^([a-z]+\d+)_/.exec(path.basename(file));
  return m ? m[1] : "summer1";
}

function labelFor(file) {
  return path.basename(file, ".replay").replace(/_/g, " ");
}

function timeFromName(file) {
  const m = /_(\d+\.\d+)s\.replay$/.exec(path.basename(file));
  return m ? Math.round(parseFloat(m[1]) * 1000) : null;
}

function applyQuat(vx, vy, vz, q) {
  const [qx, qy, qz, qw] = q;
  const ix = qw * vx + qy * vz - qz * vy;
  const iy = qw * vy + qz * vx - qx * vz;
  const iz = qw * vz + qx * vy - qy * vx;
  const iw = -qx * vx - qy * vy - qz * vz;
  return [
    ix * qw + iw * -qx + iy * -qz - iz * -qy,
    iy * qw + iw * -qy + iz * -qx - ix * -qz,
    iz * qw + iw * -qz + ix * -qy - iy * -qx,
  ];
}

function extractTrackGeometry(track, partMetaById, visualTable) {
  const positions = [];
  const colors = [];
  const normals = [];
  const checkpointMarkers = [];
  let startMarker = null;
  let finishMarker = null;

  for (const p of track.parts) {
    const meta = partMetaById.get(p.id);
    if (!meta) continue;
    const q = ROTATION_QUATERNIONS[p.rotationAxis][p.rotation];
    const ox = p.x * PART_SIZE;
    const oy = p.y * PART_SIZE;
    const oz = p.z * PART_SIZE;

    if (meta.startOffset) {
      const so = applyQuat(meta.startOffset[0], meta.startOffset[1], meta.startOffset[2], q);
      startMarker = [r2(so[0] + ox), r2(so[1] + oy), r2(so[2] + oz)];
    }
    if (meta.detector) {
      const dc = applyQuat(meta.detector.center[0], meta.detector.center[1], meta.detector.center[2], q);
      const pos = [r2(dc[0] + ox), r2(dc[1] + oy), r2(dc[2] + oz)];
      if (meta.detector.type === 0) checkpointMarkers.push({ order: p.checkpointOrder ?? checkpointMarkers.length, pos });
      else if (meta.detector.type === 1) finishMarker = pos;
    }

    const verts = meta.vertices;
    for (let i = 0; i + 8 < verts.length; i += 9) {
      const a = applyQuat(verts[i], verts[i + 1], verts[i + 2], q);
      const b = applyQuat(verts[i + 3], verts[i + 4], verts[i + 5], q);
      const c = applyQuat(verts[i + 6], verts[i + 7], verts[i + 8], q);
      const ax = a[0] + ox, ay = a[1] + oy, az = a[2] + oz;
      const bx = b[0] + ox, by = b[1] + oy, bz = b[2] + oz;
      const cx = c[0] + ox, cy = c[1] + oy, cz = c[2] + oz;

      const e1 = [bx - ax, by - ay, bz - az];
      const e2 = [cx - ax, cy - ay, cz - az];
      const nx = e1[1] * e2[2] - e1[2] * e2[1];
      const ny = e1[2] * e2[0] - e1[0] * e2[2];
      const nz = e1[0] * e2[1] - e1[1] * e2[0];
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-4) continue;
      const uny = ny / nl;

      let col;
      if (meta.detector?.type === 1 && uny > 0.25) col = [0.16, 0.72, 0.45];
      else if (meta.detector?.type === 0 && uny > 0.25) col = [0.92, 0.68, 0.18];
      else if (uny > 0.25) col = [0.22, 0.26, 0.34];
      else col = [0.48, 0.54, 0.64];

      for (const [vx, vy, vz] of [[ax, ay, az], [bx, by, bz], [cx, cy, cz]]) {
        positions.push(r2(vx), r2(vy), r2(vz));
        normals.push(r2(nx / nl), r2(ny / nl), r2(nz / nl));
        colors.push(col[0], col[1], col[2]);
      }
    }
  }

  checkpointMarkers.sort((a, b) => a.order - b.order);

  const partDefs = {};
  const partInstances = [];
  for (const p of track.parts) {
    if (visualTable[p.id] && !partDefs[p.id]) partDefs[p.id] = visualTable[p.id];
    partInstances.push(p.id, p.x, p.y, p.z, p.rotationAxis, p.rotation);
  }

  return {
    positions,
    normals,
    colors,
    triCount: positions.length / 9,
    partSize: PART_SIZE,
    partDefs,
    partInstances,
    markers: {
      start: startMarker,
      checkpoints: checkpointMarkers.map((c) => c.pos),
      finish: finishMarker,
    },
  };
}

function simulate(sim, track, replayString, legacy = false) {
  const toggles = legacy ? ReplayRecorder.deserializeLegacy(replayString) : ReplayRecorder.deserialize(replayString);
  const splits = [];
  let lastToggle = 0;
  for (const arr of Object.values(toggles)) if (arr.length) lastToggle = Math.max(lastToggle, arr[arr.length - 1]);
  const maxFrames = Math.min(180000, Math.max(lastToggle + 12000, 30000));

  const carId = sim.createCar(track);
  const samples = [];
  let frame = 0;
  let finished = false;
  let finishFrames = null;
  let maxSpeedKmh = 0;
  let maxCp = 0;
  let lastCp = 0;

  try {
    while (frame < maxFrames) {
      const controls = ReplayRecorder.getControlsAtFrame(toggles, frame);
      const s = sim.step(carId, controls, 1, maxFrames);
      frame = s.frames;
      if (s.speedKmh > maxSpeedKmh) maxSpeedKmh = s.speedKmh;
      if (s.nextCheckpointIndex > maxCp) maxCp = s.nextCheckpointIndex;
      if (s.nextCheckpointIndex > lastCp) {
        splits.push(frame);
        lastCp = s.nextCheckpointIndex;
      }
      if (frame % SAMPLE_EVERY === 0 || s.hasFinished) {
        const slip = s.wheelSkidInfo && s.wheelSkidInfo.length
          ? s.wheelSkidInfo.reduce((a, v) => a + Math.abs(v || 0), 0) / s.wheelSkidInfo.length
          : 0;
        const contact = s.wheelContact ? s.wheelContact.filter((w) => w != null).length : 0;
        samples.push(
          r2(frame),
          r2(s.position.x), r2(s.position.y), r2(s.position.z),
          +s.quaternion.x.toFixed(3), +s.quaternion.y.toFixed(3), +s.quaternion.z.toFixed(3), +s.quaternion.w.toFixed(3),
          r2(s.speedKmh),
          +((s.steering ?? 0)).toFixed(3),
          +slip.toFixed(3),
          contact,
        );
      }
      if (s.hasFinished && !finished) {
        finished = true;
        finishFrames = s.finishFrames ?? frame;
        break;
      }
      if (s.frames === frame && frame > maxFrames - 100) break;
    }
  } finally {
    sim.deleteCar(carId);
  }

  return { samples, frames: frame, finished, finishFrames, maxSpeedKmh: r2(maxSpeedKmh), maxCp, splits, toggles };
}

async function main() {
  if (!fs.existsSync(VENDOR_DIR)) {
    console.log(`vendor assets missing at ${VENDOR_DIR}; fetching`);
    const { spawnSync } = await import("node:child_process");
    const r = spawnSync(process.execPath, [path.join(REPO, "scripts/fetch_polytrack.mjs")], { stdio: "inherit" });
    if (r.status !== 0) throw new Error("fetch_polytrack.mjs failed");
  }

  fs.rmSync(OUT_DIR, { recursive: true, force: true });
  fs.mkdirSync(path.join(OUT_DIR, "tracks"), { recursive: true });
  fs.mkdirSync(path.join(OUT_DIR, "runs"), { recursive: true });

  fs.mkdirSync(MODELS_OUT_DIR, { recursive: true });
  const srcModelsDir = path.join(VENDOR_DIR, "models");
  for (const f of fs.readdirSync(srcModelsDir)) {
    if (f.endsWith(".glb")) fs.copyFileSync(path.join(srcModelsDir, f), path.join(MODELS_OUT_DIR, f));
  }
  const dracoOutDir = path.join(REPO, "site/draco");
  const srcDracoDir = path.join(VENDOR_DIR, "lib/draco");
  if (fs.existsSync(srcDracoDir)) {
    fs.mkdirSync(dracoOutDir, { recursive: true });
    for (const f of fs.readdirSync(srcDracoDir)) {
      fs.copyFileSync(path.join(srcDracoDir, f), path.join(dracoOutDir, f));
    }
  }
  const visualTable = extractPartVisualTable(VENDOR_DIR);

  let userManifest = [];
  const manifestPath = path.join(REPLAYS_DIR, "manifest.json");
  if (fs.existsSync(manifestPath)) {
    try {
      userManifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
      if (!Array.isArray(userManifest)) userManifest = [];
      console.log(`replays/manifest.json: ${userManifest.length} annotated runs`);
    } catch (e) {
      console.warn(`replays/manifest.json unreadable (${e.message})`);
    }
  }
  const annotation = new Map(userManifest.filter((m) => m && m.file).map((m) => [m.file, m]));

  const files = fs
    .readdirSync(REPLAYS_DIR)
    .filter((f) => f.endsWith(".replay"))
    .sort()
    .slice(0, MAX_RUNS);

  const sim = await PolyTrackSim.create(VENDOR_DIR);
  const tracksDir = path.join(VENDOR_DIR, "tracks/official");
  const trackCache = new Map();
  const runs = [];

  for (const file of files) {
    const name = trackNameFor(file);
    const trackPath = path.join(tracksDir, `${name}.track`);
    if (!fs.existsSync(trackPath)) {
      console.warn(`skip ${file}: no track ${name}`);
      continue;
    }
    if (!trackCache.has(name)) {
      const t = sim.loadTrackFile(trackPath);
      const geom = extractTrackGeometry(t, sim.partMetaById, visualTable);
      fs.writeFileSync(path.join(OUT_DIR, "tracks", `${name}.json`), JSON.stringify(geom));
      trackCache.set(name, { track: t, geomTris: geom.triCount });
      console.log(`track ${name}: ${geom.triCount} tris`);
    }
    const { track } = trackCache.get(name);

    const raw = fs.readFileSync(path.join(REPLAYS_DIR, file), "utf8").trim();
    let res;
    let encoding = "delta";
    try {
      res = simulate(sim, track, raw);
      // A file written by the pre-2026-12-13 absolute codec decodes to nonsense under the game's
      // delta framing, so the car never reaches a checkpoint. Re-run it as absolute before giving up.
      if (!res.finished && res.maxCp === 0) {
        const alt = simulate(sim, track, raw, true);
        if (alt.maxCp > res.maxCp || alt.finished || alt.frames > res.frames) {
          res = alt;
          encoding = "absolute";
        }
      }
    } catch (e) {
      try {
        res = simulate(sim, track, raw, true);
        encoding = "absolute";
      } catch (e2) {
        console.warn(`skip ${file}: ${e2.message}`);
        continue;
      }
    }

    const ann = annotation.get(file) || {};
    const timeMs = ann.timeMs ?? timeFromName(file) ?? (res.finished ? res.finishFrames : null);
    const id = path.basename(file, ".replay");
    fs.mkdirSync(path.join(OUT_DIR, "replays"), { recursive: true });
    fs.writeFileSync(path.join(OUT_DIR, "replays", `${id}.replay`), raw + "\n");
    fs.writeFileSync(
      path.join(OUT_DIR, "runs", `${id}.json`),
      JSON.stringify({
        id,
        track: name,
        frameStride: SAMPLE_EVERY,
        samples: res.samples,
        toggles: res.toggles,
        splits: res.splits,
        maxSpeedKmh: res.maxSpeedKmh,
        maxCp: res.maxCp,
        encoding,
      }),
    );
    runs.push({
      id,
      label: ann.notes ? `${labelFor(file)} — ${ann.notes}` : labelFor(file),
      kind: ann.kind ?? null,
      campaign: ann.campaign ?? null,
      track: name,
      timeMs,
      finished: res.finished,
      frames: res.frames,
      maxSpeedKmh: res.maxSpeedKmh,
      checkpoints: res.maxCp,
      splits: res.splits,
      solver: ann.solver ?? null,
      encoding,
      note: ann.notes ?? null,
    });
    console.log(`run ${id}: ${res.finished ? `${(res.finishFrames / 1000).toFixed(3)}s` : "DNF"} ${res.maxSpeedKmh} km/h`);
  }

  sim.dispose();

  runs.sort(
    (a, b) =>
      (a.finished === b.finished ? 0 : a.finished ? -1 : 1) ||
      (a.timeMs ?? 1e9) - (b.timeMs ?? 1e9) ||
      a.label.localeCompare(b.label),
  );
  const pretty = (n) => n.replace(/^([a-z]+)(\d+)$/, (_, w, i) => w.charAt(0).toUpperCase() + w.slice(1) + " " + i);
  const official = fs
    .readdirSync(tracksDir)
    .filter((f) => f.endsWith(".track"))
    .map((f) => path.basename(f, ".track"))
    .sort();
  const tracks = official.map((n) => {
    const own = runs.filter((r) => r.track === n && r.finished && r.timeMs);
    return { id: n, name: pretty(n), bestMs: own.length ? Math.min(...own.map((r) => r.timeMs)) : null, runs: own.length };
  });

  fs.writeFileSync(
    path.join(OUT_DIR, "manifest.json"),
    JSON.stringify(
      {
        generatedAt: new Date().toISOString(),
        engine: `polytrack ${VERSION}`,
        runs,
        tracks,
      },
      null,
      0,
    ),
  );
  console.log(`\nmanifest: ${runs.length} runs, ${trackCache.size} track(s) → ${path.relative(REPO, OUT_DIR)}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

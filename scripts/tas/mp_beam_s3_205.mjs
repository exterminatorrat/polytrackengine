import fs from "node:fs";
import path from "node:path";
import { fork } from "node:child_process";
import { fileURLToPath } from "node:url";
import { PolyTrackSim } from "../../sim/engine.mjs";
import { ReplayRecorder } from "../../sim/replay.mjs";

const __filename = fileURLToPath(import.meta.url);
const REPO = path.resolve(".");
const ASSET_DIR = path.join(REPO, "vendor/polytrack/0.6.3");
const TRACK_PATH = path.join(ASSET_DIR, "tracks/official/summer1.track");
const OPENER_PATH = process.argv[2] || path.join(REPO, "replays/summer1_cp1_9.439s.replay");
const START_FRAME = Number(process.argv[3] || 8700);
const N_PROCS = Number(process.argv[4] || 16);
const OUT_DIR = path.join(REPO, "runs/beam_s3_205");

// Masks: W=1, D=2, WD=3, S=4, WS=5, DS=6, WSD=7, A=8, WA=9
function maskToCtrl(m) {
  return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false };
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function stepSegs(sim, carId, startF, maxF, segs, onStep, recordRec = null) {
  let si = 0;
  for (let f = startF; f < maxF; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, maxF);
    if (recordRec) recordRec.recordFrame(c);
    const ret = onStep(f + 1, s);
    if (ret) return ret;
  }
  return null;
}

if (process.env.BEAM205_WORKER === "1") {
  const wid = Number(process.env.BEAM_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));

  process.on("message", (msg) => {
    if (msg.stage === 1) {
      // STAGE 1: Pre-CP1 brake/angle setup -> CP1 (<=9.475s, v in [296, 326]) -> High-bowl apex z <= -65 with minV >= 196!
      const nTries = msg.nTries;
      const hits = [];
      for (let i = 0; i < nTries; i++) {
        sim.restore(baseSnap);
        // Pre-CP1 setup: W/WD -> brief brake/drift (WS/WSD/DS/S/D) -> clean full-throttle bank carve (WD/W/WA)
        const f0 = START_FRAME + Math.floor(60 + rng() * 480);
        const f1 = f0 + Math.floor(80 + rng() * 420);
        const f2 = f1 + Math.floor(150 + rng() * 700);
        const f3 = f2 + Math.floor(200 + rng() * 900);
        const segs = [
          { fEnd: f0, mask: rng() < 0.55 ? 1 : 3 },
          { fEnd: f1, mask: [5, 7, 6, 4, 2, 3][Math.floor(rng() * 6)] },
          { fEnd: f2, mask: [3, 1, 2, 6, 7][Math.floor(rng() * 5)] },
          { fEnd: f3, mask: [3, 1, 9][Math.floor(rng() * 3)] },
          { fEnd: 12000, mask: [3, 1, 9][Math.floor(rng() * 3)] },
        ];
        let cp1F = -1, cp1V = 0, minV = 999;
        const done = stepSegs(sim, carId, START_FRAME, 11850, segs, (f, s) => {
          const { x, y, z } = s.position;
          if (y < 0.22 || y > 48 || x < -335 || z < -165) return { ok: false };
          if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
            cp1F = f; cp1V = s.speedKmh;
            if (cp1F > 9485 || cp1V < 294.0 || cp1V > 328.0) return { ok: false };
          }
          if (cp1F > 0 && x < -205 && s.speedKmh < minV) minV = s.speedKmh;
          if (cp1F > 0 && z <= -65.0 && x < -215 && y >= 17.5 && y <= 27.0 && s.speedKmh >= 196.0 && minV >= 194.0) {
            return { ok: true, apexF: f, apexV: s.speedKmh, apexY: y, cp1F, cp1V, minV };
          }
          return null;
        });
        if (done && done.ok) {
          const score = done.apexV * 12 + done.minV * 6 - done.apexF * 0.45 - Math.abs(done.apexY - 22.0) * 6;
          const clipped = segs.filter(s => s.fEnd < done.apexF);
          clipped.push({ fEnd: done.apexF, mask: segs.find(s => s.fEnd >= done.apexF).mask });
          hits.push({ segs: clipped, score, ...done });
        }
      }
      hits.sort((a, b) => b.score - a.score);
      process.send({ stage: 1, hits: hits.slice(0, 40) });
    } else if (msg.stage === 2) {
      // STAGE 2: High-bowl apex z <= -65 -> Left-wall plateau exit (x >= -185, z in [-146.5, -135], v >= 214, minV >= 194)
      const beams = msg.beams;
      const perBeam = msg.perBeam;
      const hits = [];
      for (const b of beams) {
        sim.restore(baseSnap);
        stepSegs(sim, carId, START_FRAME, b.apexF, b.segs, () => null);
        const apexSnap = sim.snapshot();
        for (let i = 0; i < perBeam; i++) {
          sim.restore(apexSnap);
          const f0 = b.apexF + Math.floor(150 + rng() * 850);
          const f1 = f0 + Math.floor(150 + rng() * 850);
          const f2 = f1 + Math.floor(100 + rng() * 750);
          const ext = [
            { fEnd: f0, mask: [3, 1, 9][Math.floor(rng() * 3)] },
            { fEnd: f1, mask: [3, 1, 9, 2][Math.floor(rng() * 4)] },
            { fEnd: f2, mask: [3, 1, 2][Math.floor(rng() * 3)] },
            { fEnd: 13500, mask: [3, 1][Math.floor(rng() * 2)] },
          ];
          let minV = b.minV, leftZ = 0;
          const done = stepSegs(sim, carId, b.apexF, 13400, ext, (f, s) => {
            const { x, y, z } = s.position;
            if (y < 0.22 || y > 48 || x < -335 || z < -165) return { ok: false };
            if (x < -205 && s.speedKmh < minV) minV = s.speedKmh;
            if (x >= -210 && x <= -165 && y < 12.5 && z < leftZ) leftZ = z;
            if (x >= -185 && z <= -132 && z >= -146.5 && y < 12.3) {
              const q = s.quaternion;
              const fx = 2 * (q.x * q.z + q.w * q.y);
              if (fx > 0.65 && s.speedKmh >= 212 && minV >= 192) {
                return { ok: true, exitF: f, exitV: s.speedKmh, exitZ: z, fx, minV, leftZ };
              }
              return { ok: false };
            }
            return null;
          });
          if (done && done.ok) {
            // Target TAS WR: t=12.873s @ 220 km/h, z=-144.8!
            const effExit = done.exitF - (done.exitV - 220) * 6.0 - Math.max(0, -138 - done.exitZ) * 4.0;
            const clipped = ext.filter(s => s.fEnd < done.exitF);
            clipped.push({ fEnd: done.exitF, mask: ext.find(s => s.fEnd >= done.exitF).mask });
            hits.push({
              segs: [...b.segs, ...clipped],
              cp1F: b.cp1F, cp1V: b.cp1V,
              effExit, ...done,
            });
          }
        }
      }
      hits.sort((a, b) => a.effExit - b.effExit);
      process.send({ stage: 2, hits: hits.slice(0, 40) });
    } else if (msg.stage === 3) {
      // STAGE 3: Left-wall exit (x=-185) -> Right-corner CP2 -> Jump-2 lip (z >= -25, y >= 11.5)
      const beams = msg.beams;
      const perBeam = msg.perBeam;
      const hits = [];
      for (const b of beams) {
        const rollF = Math.max(START_FRAME, b.exitF - 250);
        sim.restore(baseSnap);
        const prefixSegs = b.segs.filter(s => s.fEnd < rollF);
        const cover = b.segs.find(s => s.fEnd >= rollF) || b.segs[b.segs.length - 1];
        prefixSegs.push({ fEnd: rollF, mask: cover.mask });
        stepSegs(sim, carId, START_FRAME, rollF, prefixSegs, () => null);
        const rollSnap = sim.snapshot();

        for (let i = 0; i < perBeam; i++) {
          sim.restore(rollSnap);
          const f0 = rollF + Math.floor(30 + rng() * 500);
          const f1 = f0 + Math.floor(50 + rng() * 320);
          const f2 = f1 + Math.floor(600 + rng() * 1900);
          const f3 = f2 + Math.floor(150 + rng() * 900);
          const ext = [
            { fEnd: f0, mask: [3, 1, 2][Math.floor(rng() * 3)] },
            { fEnd: f1, mask: [3, 6, 2, 1][Math.floor(rng() * 4)] },
            { fEnd: f2, mask: [3, 1][Math.floor(rng() * 2)] },
            { fEnd: f3, mask: [3, 1, 9][Math.floor(rng() * 3)] },
            { fEnd: 16000, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          ];
          let cp2F = -1, cp2V = 0, cp2X = 0;
          const done = stepSegs(sim, carId, rollF, 15850, ext, (f, s) => {
            const { x, y, z } = s.position;
            if (y < 0.22 || y > 45 || x > -72) return { ok: false };
            if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f; cp2V = s.speedKmh; cp2X = x; }
            if (cp2F > 0 && z >= -25.0) {
              if (x >= -106.5 && x <= -85.0 && y >= 11.5 && s.speedKmh >= 255) {
                return { ok: true, launchF: f, launchV: s.speedKmh, launchX: x, cp2F, cp2V, cp2X };
              }
              return { ok: false };
            }
            return null;
          });
          if (done && done.ok) {
            const effLaunch = done.launchF - (done.launchV - 267.1) * 7.5;
            hits.push({
              segs: [...prefixSegs, ...ext],
              cp1F: b.cp1F, cp1V: b.cp1V, minV: b.minV, leftZ: b.leftZ,
              effLaunch, ...done,
            });
          }
        }
      }
      hits.sort((a, b) => a.effLaunch - b.effLaunch);
      process.send({ stage: 3, hits: hits.slice(0, 20) });
    } else if (msg.stage === "exit") {
      process.exit(0);
    }
  });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim0.step(car0, ReplayRecorder.getControlsAtFrame(openerT, f), 1);

  const procs = [];
  for (let i = 0; i < N_PROCS; i++) {
    procs.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, BEAM205_WORKER: "1", BEAM_WID: String(i + 1) },
    }));
  }

  function runStage(payloadFn) {
    return new Promise((resolve) => {
      let done = 0;
      const all = [];
      procs.forEach((p, idx) => {
        const onMsg = (m) => {
          p.off("message", onMsg);
          all.push(...m.hits);
          if (++done === procs.length) resolve(all);
        };
        p.on("message", onMsg);
        p.send(payloadFn(idx));
      });
    });
  }

  const t0 = Date.now();
  console.log(`=== 3-Stage High-Bowl 205+ km/h S3 Beam Search (${N_PROCS} OS processes) | Opener=${path.basename(OPENER_PATH)} | f=${START_FRAME} ===`);

  const s1All = await runStage(() => ({ stage: 1, nTries: 2500 }));
  s1All.sort((a, b) => b.score - a.score);
  const s1Beams = [];
  const s1Buckets = new Map();
  for (const h of s1All) {
    const key = `${Math.floor(h.apexY)}_${Math.floor(h.cp1V / 4)}`;
    const cnt = s1Buckets.get(key) || 0;
    if (cnt < 3) { s1Buckets.set(key, cnt + 1); s1Beams.push(h); if (s1Beams.length >= 64) break; }
  }
  console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] STAGE 1 DONE: ${s1All.length} high-bowl (minV>=194) apexes -> kept ${s1Beams.length} beams!`);
  if (s1Beams.length > 0) {
    const b = s1Beams[0];
    console.log(`  Top Apex: apexF=${(b.apexF/1000).toFixed(3)}s @ ${b.apexV.toFixed(1)} km/h (y=${b.apexY.toFixed(1)}) | CP1=${(b.cp1F/1000).toFixed(3)}s@${b.cp1V.toFixed(1)} | minV=${b.minV.toFixed(1)}`);
  }
  if (s1Beams.length === 0) { for (const p of procs) p.send({ stage: "exit" }); process.exit(1); }

  const s2All = await runStage((idx) => ({ stage: 2, beams: s1Beams.filter((_, k) => k % N_PROCS === idx), perBeam: 600 }));
  s2All.sort((a, b) => a.effExit - b.effExit);
  const s2Beams = [];
  const s2Buckets = new Map();
  for (const h of s2All) {
    const key = `${Math.floor(h.exitZ)}_${Math.floor(h.exitF / 25)}`;
    const cnt = s2Buckets.get(key) || 0;
    if (cnt < 3) { s2Buckets.set(key, cnt + 1); s2Beams.push(h); if (s2Beams.length >= 64) break; }
  }
  console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] STAGE 2 DONE: ${s2All.length} fast left-wall exits -> kept ${s2Beams.length} beams!`);
  if (s2Beams.length > 0) {
    const b = s2Beams[0];
    console.log(`  Top Exit: exitF=${(b.exitF/1000).toFixed(3)}s @ ${b.exitV.toFixed(1)} km/h (z=${b.exitZ.toFixed(1)}, fx=${b.fx.toFixed(2)}) | CP1=${(b.cp1F/1000).toFixed(3)}s@${b.cp1V.toFixed(1)} | bankV=${b.minV.toFixed(1)}`);
  }
  if (s2Beams.length === 0) { for (const p of procs) p.send({ stage: "exit" }); process.exit(1); }

  const s3All = await runStage((idx) => ({ stage: 3, beams: s2Beams.filter((_, k) => k % N_PROCS === idx), perBeam: 700 }));
  s3All.sort((a, b) => a.effLaunch - b.effLaunch);
  console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] STAGE 3 DONE: ${s3All.length} CLEAN HIGH-BOWL JUMP-2 LAUNCHES!!`);

  for (let k = 0; k < Math.min(8, s3All.length); k++) {
    const r = s3All[k];
    console.log(`  #${k + 1}: eff=${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)}(x=${r.launchX.toFixed(1)}) | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)}) | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minV.toFixed(1)} | leftZ=${r.leftZ.toFixed(1)}`);
  }

  for (let k = 0; k < Math.min(3, s3All.length); k++) {
    const r = s3All[k];
    sim0.resetCar(car0);
    const rec = new ReplayRecorder();
    for (let f = 0; f < START_FRAME; f++) {
      const c = ReplayRecorder.getControlsAtFrame(openerT, f);
      sim0.step(car0, c, 1); rec.recordFrame(c);
    }
    stepSegs(sim0, car0, START_FRAME, r.launchF + 250, r.segs, () => null, rec);
    const outPath = path.join(OUT_DIR, k === 0 ? "best_beam205.replay" : `top${k + 1}_beam205.replay`);
    fs.writeFileSync(outPath, rec.serialize() + "\n");
  }
  if (s3All.length > 0) console.log(`  💾 Saved top ${Math.min(3, s3All.length)} -> ${OUT_DIR}/best_beam205.replay`);

  for (const p of procs) p.send({ stage: "exit" });
  process.exit(0);
}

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
const START_FRAME = Number(process.argv[3] || 8750);
const N_PROCS = Number(process.argv[4] || 16);
const OUT_DIR = path.join(REPO, "runs/beam_s3_308");

// Masks: W=1, WD=3, WA=9, WS=5, WSD=7, D=2, DS=6, S=4
function maskToCtrl(m) { return { up: !!(m & 1), right: !!(m & 2), down: !!(m & 4), left: !!(m & 8), reset: false }; }

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Replay a sequence of { fEnd, mask } (absolute frame ends) from startF up to maxF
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

if (process.env.BEAM_WORKER === "1") {
  const wid = Number(process.env.BEAM_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const openerT = ReplayRecorder.deserialize(fs.readFileSync(OPENER_PATH, "utf8").trim());
  for (let f = 0; f < START_FRAME; f++) sim.step(carId, ReplayRecorder.getControlsAtFrame(openerT, f), 1);
  const baseSnap = sim.snapshot();
  const rng = makeRng(((Date.now() ^ (wid * 1000003)) >>> 0));

  process.on("message", (msg) => {
    if (msg.stage === 1) {
      // STAGE 1: f=START_FRAME -> Bank Apex (z <= -65, x < -215, y in [12, 34]) with HARD GATE CP1 <= 9.475s & >= 303 km/h!
      const nTries = msg.nTries;
      const hits = [];
      for (let i = 0; i < nTries; i++) {
        sim.restore(baseSnap);
        const f0 = START_FRAME + Math.floor(100 + rng() * 480);
        const f1 = f0 + Math.floor(80 + rng() * 360);
        const f2 = f1 + Math.floor(150 + rng() * 650);
        const f3 = f2 + Math.floor(200 + rng() * 900);
        const segs = [
          { fEnd: f0, mask: rng() < 0.65 ? 1 : 3 },
          { fEnd: f1, mask: [6, 7, 5, 2, 3][Math.floor(rng() * 5)] },
          { fEnd: f2, mask: [3, 6, 2, 1, 9][Math.floor(rng() * 5)] },
          { fEnd: f3, mask: [3, 1, 9, 2][Math.floor(rng() * 4)] },
          { fEnd: 12200, mask: [3, 1, 9][Math.floor(rng() * 3)] },
        ];
        let cp1F = -1, cp1V = 0, minV = 999;
        const done = stepSegs(sim, carId, START_FRAME, 12100, segs, (f, s) => {
          const { x, y, z } = s.position;
          if (y < 0.22 || y > 55 || x < -335 || z < -165) return { ok: false };
          if (cp1F === -1 && s.nextCheckpointIndex >= 2) {
            cp1F = f; cp1V = s.speedKmh;
            if (cp1V < 303.0 || cp1F > 9475) return { ok: false };
          }
          if (cp1F > 0 && x < -205 && s.speedKmh < minV) minV = s.speedKmh;
          // Calibrated high-bowl groove: y in [16.0, 27.5] (21.947s is y=22.69; y>30 flies over the bowl lip!)
          if (cp1F > 0 && z <= -65.0 && x < -215 && y >= 16.0 && y <= 27.5 && s.speedKmh >= 190.0) {
            return { ok: true, apexF: f, apexV: s.speedKmh, apexY: y, cp1F, cp1V, minV };
          }
          return null;
        });
        if (done && done.ok) {
          // Score: high apexV + early apexF + prefer groove y near 21-25
          const score = done.apexV * 10 - done.apexF * 0.35 - Math.abs(done.apexY - 22.5) * 8;
          const clipped = segs.filter(s => s.fEnd < done.apexF);
          clipped.push({ fEnd: done.apexF, mask: segs.find(s => s.fEnd >= done.apexF).mask });
          hits.push({ segs: clipped, score, ...done });
        }
      }
      hits.sort((a, b) => b.score - a.score);
      process.send({ stage: 1, hits: hits.slice(0, 40) });
    } else if (msg.stage === 2) {
      // STAGE 2: Expand Stage-1 apex beams -> Left-wall plateau exit (x >= -170, z in [-146.5, -130], y < 12.3, fx > 0.78)
      const beams = msg.beams;
      const perBeam = msg.perBeam;
      const hits = [];
      for (const b of beams) {
        // Snapshot at b.apexF
        sim.restore(baseSnap);
        stepSegs(sim, carId, START_FRAME, b.apexF, b.segs, () => null);
        const apexSnap = sim.snapshot();
        for (let i = 0; i < perBeam; i++) {
          sim.restore(apexSnap);
          const f0 = b.apexF + Math.floor(150 + rng() * 900);
          const f1 = f0 + Math.floor(150 + rng() * 900);
          const f2 = f1 + Math.floor(100 + rng() * 800);
          const ext = [
            { fEnd: f0, mask: [3, 1, 9, 2][Math.floor(rng() * 4)] },
            { fEnd: f1, mask: [3, 1, 2, 6][Math.floor(rng() * 4)] },
            { fEnd: f2, mask: [3, 1, 6, 2][Math.floor(rng() * 4)] },
            { fEnd: 13800, mask: [3, 1][Math.floor(rng() * 2)] },
          ];
          let minV = b.minV, leftZ = 0;
          const done = stepSegs(sim, carId, b.apexF, 13650, ext, (f, s) => {
            const { x, y, z } = s.position;
            if (y < 0.22 || y > 55 || x < -335 || z < -165) return { ok: false };
            if (x < -205 && s.speedKmh < minV) minV = s.speedKmh;
            if (x >= -210 && x <= -160 && y < 12.5 && z < leftZ) leftZ = z;
            if (x >= -170 && z <= -120 && z >= -146.5 && y < 12.5) {
              const q = s.quaternion;
              const fx = 2 * (q.x * q.z + q.w * q.y);
              if (fx > 0.55 && s.speedKmh >= 198) {
                return { ok: true, exitF: f, exitV: s.speedKmh, exitZ: z, fx, minV, leftZ };
              }
              return { ok: false };
            }
            return null;
          });
          if (done && done.ok) {
            const effExit = done.exitF - (done.exitV - 220) * 5.0;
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
      // STAGE 3: Expand Stage-2 left-wall exits -> Right-corner CP2 -> Jump-2 lip (z >= -25, y >= 11.5)
      const beams = msg.beams;
      const perBeam = msg.perBeam;
      const hits = [];
      for (const b of beams) {
        // Back up 450ms before exitF so rotation pulse can start right as car comes off banked wall!
        const rollF = Math.max(START_FRAME, b.exitF - 450);
        sim.restore(baseSnap);
        const prefixSegs = b.segs.filter(s => s.fEnd < rollF);
        const cover = b.segs.find(s => s.fEnd >= rollF) || b.segs[b.segs.length - 1];
        prefixSegs.push({ fEnd: rollF, mask: cover.mask });
        stepSegs(sim, carId, START_FRAME, rollF, prefixSegs, () => null);
        const rollSnap = sim.snapshot();

        for (let i = 0; i < perBeam; i++) {
          sim.restore(rollSnap);
          const f0 = rollF + Math.floor(20 + rng() * 400);
          const f1 = f0 + Math.floor(40 + rng() * 260);
          const f2 = f1 + Math.floor(600 + rng() * 1900);
          const f3 = f2 + Math.floor(150 + rng() * 900);
          const ext = [
            { fEnd: f0, mask: [3, 1, 2][Math.floor(rng() * 3)] },
            { fEnd: f1, mask: [6, 2, 3, 1][Math.floor(rng() * 4)] },
            { fEnd: f2, mask: [3, 1][Math.floor(rng() * 2)] },
            { fEnd: f3, mask: [3, 1, 9][Math.floor(rng() * 3)] },
            { fEnd: 16200, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          ];
          let cp2F = -1, cp2V = 0, cp2X = 0;
          const done = stepSegs(sim, carId, rollF, 16050, ext, (f, s) => {
            const { x, y, z } = s.position;
            if (y < 0.22 || y > 45 || x > -72) return { ok: false };
            if (cp2F === -1 && s.nextCheckpointIndex >= 3) { cp2F = f; cp2V = s.speedKmh; cp2X = x; }
            if (cp2F > 0 && z >= -25.0) {
              if (x >= -105.5 && x <= -86.0 && y >= 11.5 && s.speedKmh >= 245) {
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
  const baseSnap = sim0.snapshot();

  const procs = [];
  for (let i = 0; i < N_PROCS; i++) {
    procs.push(fork(__filename, process.argv.slice(2), {
      env: { ...process.env, BEAM_WORKER: "1", BEAM_WID: String(i + 1) },
    }));
  }

  function runStage(payloadFn) {
    return new Promise((resolve) => {
      const all = [];
      let done = 0;
      for (let i = 0; i < N_PROCS; i++) {
        const handler = (msg) => {
          procs[i].off("message", handler);
          all.push(...msg.hits);
          done++;
          if (done === N_PROCS) resolve(all);
        };
        procs[i].on("message", handler);
        procs[i].send(payloadFn(i));
      }
    });
  }

  console.log(`=== 3-Stage Parallel Beam Search (${N_PROCS} OS processes) | Opener=${path.basename(OPENER_PATH)} | f=${START_FRAME} ===`);
  const t0 = Date.now();

  // STAGE 1: 32,000 rollouts across 16 processes
  const s1Hits = await runStage(() => ({ stage: 1, nTries: 2000 }));
  s1Hits.sort((a, b) => b.score - a.score);
  // Deduplicate by (cp1F, round(apexV))
  const s1Beams = [];
  const seen1 = new Set();
  for (const h of s1Hits) {
    const k = `${Math.round(h.cp1F / 3)}_${Math.round(h.apexV)}`;
    if (!seen1.has(k)) { seen1.add(k); s1Beams.push(h); }
    if (s1Beams.length >= 64) break;
  }
  console.log(`[${((Date.now() - t0)/1000).toFixed(1)}s] STAGE 1 DONE: ${s1Hits.length} high-speed apexes -> kept ${s1Beams.length} beams!`);
  if (s1Beams.length > 0) {
    const b = s1Beams[0];
    console.log(`  Top Apex: apexF=${(b.apexF/1000).toFixed(3)}s @ ${b.apexV.toFixed(1)} km/h (y=${b.apexY.toFixed(1)}) | CP1=${(b.cp1F/1000).toFixed(3)}s@${b.cp1V.toFixed(1)} | minV=${b.minV.toFixed(1)}`);
  } else {
    console.log("Stage 1 found 0 beams!"); for (const p of procs) p.send({ stage: "exit" }); process.exit(1);
  }

  // STAGE 2: Distribute 64 beams across N_PROCS (4 beams/proc * 500 = 32,000 rollouts!)
  const s2Hits = await runStage((i) => ({
    stage: 2,
    beams: s1Beams.filter((_, idx) => idx % N_PROCS === i),
    perBeam: 500,
  }));
  s2Hits.sort((a, b) => a.effExit - b.effExit);
  const s2Beams = [];
  const seen2 = new Set();
  for (const h of s2Hits) {
    const k = `${Math.round(h.exitF / 5)}_${Math.round(h.exitV)}`;
    if (!seen2.has(k)) { seen2.add(k); s2Beams.push(h); }
    if (s2Beams.length >= 64) break;
  }
  console.log(`[${((Date.now() - t0)/1000).toFixed(1)}s] STAGE 2 DONE: ${s2Hits.length} left-wall exits -> kept ${s2Beams.length} beams!`);
  if (s2Beams.length > 0) {
    const b = s2Beams[0];
    console.log(`  Top Exit: exitF=${(b.exitF/1000).toFixed(3)}s @ ${b.exitV.toFixed(1)} km/h (z=${b.exitZ.toFixed(1)}, fx=${b.fx.toFixed(2)}) | CP1=${(b.cp1F/1000).toFixed(3)}s@${b.cp1V.toFixed(1)} | bankV=${b.minV.toFixed(1)}`);
  } else {
    console.log("Stage 2 found 0 beams!"); for (const p of procs) p.send({ stage: "exit" }); process.exit(1);
  }

  // STAGE 3: Distribute 64 exits across N_PROCS (4 beams/proc * 600 = 38,400 rollouts!)
  const s3Hits = await runStage((i) => ({
    stage: 3,
    beams: s2Beams.filter((_, idx) => idx % N_PROCS === i),
    perBeam: 600,
  }));
  s3Hits.sort((a, b) => a.effLaunch - b.effLaunch);
  console.log(`[${((Date.now() - t0)/1000).toFixed(1)}s] STAGE 3 DONE: ${s3Hits.length} CLEAN TAS-308 JUMP-2 LAUNCHES!!`);
  for (let i = 0; i < Math.min(8, s3Hits.length); i++) {
    const r = s3Hits[i];
    console.log(
      `  #${i + 1}: eff=${r.effLaunch.toFixed(1)} | launch=${(r.launchF/1000).toFixed(3)}s@${r.launchV.toFixed(1)}(x=${r.launchX.toFixed(1)})` +
      ` | CP2=${(r.cp2F/1000).toFixed(3)}s@${r.cp2V.toFixed(1)}(x=${r.cp2X.toFixed(1)})` +
      ` | CP1=${(r.cp1F/1000).toFixed(3)}s@${r.cp1V.toFixed(1)} | bankV=${r.minV.toFixed(1)} | leftZ=${r.leftZ.toFixed(1)}`
    );
    if (i < 3) {
      const rec = new ReplayRecorder();
      sim0.resetCar(car0);
      for (let f = 0; f < START_FRAME; f++) {
        const c = ReplayRecorder.getControlsAtFrame(openerT, f);
        sim0.step(car0, c, 1); rec.recordFrame(c);
      }
      stepSegs(sim0, car0, START_FRAME, r.launchF + 300, r.segs, () => null, rec);
      fs.writeFileSync(path.join(OUT_DIR, `beam308_top${i + 1}_eff${Math.round(r.effLaunch)}.replay`), rec.serialize());
      if (i === 0) fs.writeFileSync(path.join(OUT_DIR, "best_beam308.replay"), rec.serialize());
    }
  }

  for (const p of procs) p.send({ stage: "exit" });
  process.exit(0);
}

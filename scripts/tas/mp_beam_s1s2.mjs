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
const N_PROCS = Number(process.argv[2] || 10);
const S1_TRIES_PER_PROC = Number(process.argv[3] || 3000);
const S2_PER_BEAM = Number(process.argv[4] || 400);
const OUT_DIR = path.join(REPO, "runs/beam_s1s2");

// Masks: W=1, D=2, WD=3, S=4, WS=5, DS=6, WSD=7, A=8, WA=9, WSA=13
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

if (process.env.BEAM_S1S2_WORKER === "1") {
  const wid = Number(process.env.BEAM_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const rng = makeRng(((Date.now() ^ (wid * 2654435761)) >>> 0));

  process.on("message", (msg) => {
    if (msg.stage === 1) {
      // STAGE 1: f=0 -> CP0 (clean smooth zero-chatter opening + curb hook!)
      const nTries = msg.nTries;
      const hits = [];
      for (let i = 0; i < nTries; i++) {
        sim.restore(baseSnap);
        const f0 = Math.floor(150 + rng() * 900);
        const f1 = f0 + Math.floor(120 + rng() * 950);
        const f2 = f1 + Math.floor(150 + rng() * 1100);
        const f3 = f2 + Math.floor(150 + rng() * 1000);
        const f4 = f3 + Math.floor(100 + rng() * 800);
        const segs = [
          { fEnd: f0, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          { fEnd: f1, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          { fEnd: f2, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          { fEnd: f3, mask: [1, 3, 9, 5][Math.floor(rng() * 4)] },
          { fEnd: f4, mask: [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)] },
          { fEnd: 4300, mask: [1, 3, 9, 5][Math.floor(rng() * 4)] },
        ];
        const done = stepSegs(sim, carId, 0, 4220, segs, (f, s) => {
          const { y, z } = s.position;
          if (y < 52.0 || y > 62.0) return { ok: false };
          if (s.nextCheckpointIndex >= 1) {
            if (f <= 4150 && s.speedKmh >= 175.0) {
              return { ok: true, cp0F: f, cp0V: s.speedKmh, cp0Z: z, cp0Y: y };
            }
            return { ok: false };
          }
          return null;
        });
        if (done && done.ok) {
          const score = done.cp0V * 8.0 - done.cp0F * 1.4;
          const clipped = segs.filter(s => s.fEnd < done.cp0F);
          clipped.push({ fEnd: done.cp0F, mask: segs.find(s => s.fEnd >= done.cp0F).mask });
          hits.push({ segs: clipped, score, ...done });
        }
      }
      hits.sort((a, b) => b.score - a.score);
      process.send({ stage: 1, hits: hits.slice(0, 40) });
    } else if (msg.stage === 2) {
      // STAGE 2: CP0 -> early 4-wheel ramp drop -> CP1!
      const beams = msg.beams;
      const perBeam = msg.perBeam;
      const hits = [];
      for (const b of beams) {
        sim.restore(baseSnap);
        stepSegs(sim, carId, 0, b.cp0F, b.segs, () => null);
        const cp0Snap = sim.snapshot();
        for (let i = 0; i < perBeam; i++) {
          sim.restore(cp0Snap);
          const f0 = b.cp0F + Math.floor(40 + rng() * 550);
          const f1 = f0 + Math.floor(80 + rng() * 850);
          const f2 = f1 + Math.floor(200 + rng() * 1400);
          const f3 = f2 + Math.floor(300 + rng() * 1500);
          const f4 = f3 + Math.floor(300 + rng() * 1500);
          const ext = [
            { fEnd: f0, mask: [1, 3, 9, 5, 7, 13, 2, 8][Math.floor(rng() * 8)] },
            { fEnd: f1, mask: [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)] },
            { fEnd: f2, mask: [1, 3, 9][Math.floor(rng() * 3)] },
            { fEnd: f3, mask: [1, 3, 9][Math.floor(rng() * 3)] },
            { fEnd: f4, mask: [1, 3, 9][Math.floor(rng() * 3)] },
            { fEnd: 9650, mask: [1, 3, 9][Math.floor(rng() * 3)] },
          ];
          let minY = 999, v5500 = 0;
          const done = stepSegs(sim, carId, b.cp0F, 9560, ext, (f, s) => {
            const { y } = s.position;
            if (y < minY) minY = y;
            if (y < 0.22 || y > 62.0) return { ok: false };
            if (f === 5500) v5500 = s.speedKmh;
            if (s.nextCheckpointIndex >= 2) {
              if (f <= 9520 && s.speedKmh >= 330.0) {
                return { ok: true, cp1F: f, cp1V: s.speedKmh, minY, v5500 };
              }
              return { ok: false };
            }
            return null;
          });
          if (done && done.ok) {
            const score = -done.cp1F * 12.0 + done.cp1V * 3.0;
            const clipped = ext.filter(s => s.fEnd < done.cp1F);
            clipped.push({ fEnd: done.cp1F, mask: ext.find(s => s.fEnd >= done.cp1F).mask });
            hits.push({
              segs: [...b.segs, ...clipped],
              score,
              cp0F: b.cp0F,
              cp0V: b.cp0V,
              ...done,
            });
          }
        }
      }
      hits.sort((a, b) => b.score - a.score);
      process.send({ stage: 2, hits: hits.slice(0, 30) });
    }
  });
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  console.log(`=== 2-Stage Parallel S1+S2 Beam Search (${N_PROCS} OS processes) ===`);
  const t0 = Date.now();
  const workers = [];
  for (let i = 0; i < N_PROCS; i++) {
    workers.push(fork(__filename, [], { env: { ...process.env, BEAM_S1S2_WORKER: "1", BEAM_WID: String(i) } }));
  }

  function runStage(payloadFn) {
    return new Promise((resolve) => {
      let done = 0;
      const all = [];
      workers.forEach((w, idx) => {
        const onMsg = (m) => {
          w.off("message", onMsg);
          all.push(...m.hits);
          if (++done === workers.length) resolve(all);
        };
        w.on("message", onMsg);
        w.send(payloadFn(idx));
      });
    });
  }

  const s1All = await runStage(() => ({ stage: 1, nTries: S1_TRIES_PER_PROC }));
  s1All.sort((a, b) => b.score - a.score);
  const s1Beams = [];
  const s1Buckets = new Map();
  for (const h of s1All) {
    const key = `${Math.floor(h.cp0F / 8)}_${Math.floor(h.cp0Z)}`;
    const cnt = s1Buckets.get(key) || 0;
    if (cnt < 2) {
      s1Buckets.set(key, cnt + 1);
      s1Beams.push(h);
      if (s1Beams.length >= 64) break;
    }
  }
  console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] STAGE 1 DONE: ${s1All.length} CP0 hits -> kept ${s1Beams.length} beams!`);
  if (s1Beams.length > 0) {
    const b = s1Beams[0];
    console.log(`  Top CP0: ${(b.cp0F / 1000).toFixed(3)}s @ ${b.cp0V.toFixed(1)} km/h (z=${b.cp0Z.toFixed(1)})`);
  }
  if (s1Beams.length === 0) {
    for (const w of workers) w.kill();
    process.exit(1);
  }

  const s2All = await runStage((idx) => ({
    stage: 2,
    beams: s1Beams.filter((_, k) => k % N_PROCS === idx),
    perBeam: S2_PER_BEAM,
  }));
  s2All.sort((a, b) => b.score - a.score);
  console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s] STAGE 2 DONE: ${s2All.length} CP1 hits!`);

  if (s2All.length > 0) {
    const sim = await PolyTrackSim.create(ASSET_DIR);
    const track = sim.loadTrackFile(TRACK_PATH);
    const carId = sim.createCar(track);
    for (let k = 0; k < Math.min(3, s2All.length); k++) {
      const top = s2All[k];
      console.log(`  🏆 #${k + 1} CP1=${(top.cp1F / 1000).toFixed(3)}s @ ${top.cp1V.toFixed(1)} km/h | CP0=${(top.cp0F / 1000).toFixed(3)}s @ ${top.cp0V.toFixed(1)} | v5500=${top.v5500.toFixed(1)} | minY=${top.minY.toFixed(3)}`);
      sim.resetCar(carId);
      const rec = new ReplayRecorder();
      stepSegs(sim, carId, 0, top.cp1F, top.segs, () => null, rec);
      // Extend to 9700 with W so downstream S3 search can cut at 8750 cleanly
      for (let f = top.cp1F; f < 9700; f++) {
        const c = { up: true, right: false, down: false, left: false, reset: false };
        sim.step(carId, c, 1, 9700);
        rec.recordFrame(c);
      }
      const outPath = path.join(OUT_DIR, k === 0 ? "best_s1s2.replay" : `top${k + 1}_s1s2.replay`);
      fs.writeFileSync(outPath, rec.serialize());
    }
    console.log(`  💾 Saved top ${Math.min(3, s2All.length)} -> ${OUT_DIR}/best_s1s2.replay`);
  }

  for (const w of workers) w.kill();
  process.exit(0);
}

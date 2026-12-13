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

// CLI: node scripts/tas/mp_s1_block.mjs <refReplay> <tailReplay> <nProcs> <seconds> [outTag]
// Transplant a faster S1 block into the current PB by scoring the REAL finish frame with the PB's
// tail held fixed. refReplay supplies the opening geometry (e.g. runs/m4_pb_22.334s.replay reaches
// CP1 81ms early); tailReplay supplies the Jump-2 + deck + everything after SPLIT_F.
const REF_PATH = process.argv[2] || path.join(REPO, "runs/m4_pb_22.334s.replay");
const TAIL_PATH = process.argv[3] || path.join(REPO, "replays/summer1_wr_21.904s.replay");
const N_PROCS = Number(process.argv[4] || 10);
const DURATION_SEC = Number(process.argv[5] || 300);
const OUT_TAG = process.argv[6] || "s1block";
const OUT_DIR = path.join(REPO, "runs/mp_s1_block", OUT_TAG);
const SPLIT_F = Number(process.env.SPLIT_F || 4200);
const MAX_LAP_F = 24000;
const BLOCK_MUT = Number(process.env.BLOCK_MUT || 1); // 1 = only mutate f < SPLIT_F
const HYBRID_F = Number(process.env.HYBRID_F || 4200); // splice point for the warm-start hybrid

// reference opening up to HYBRID_F, then the tail replay's own controls for the rest of the block
function hybridSegs(refSegs, tailSegs) {
  const head = refSegs.filter((s) => s.fEnd <= HYBRID_F).map((s) => ({ ...s }));
  const rest = tailSegs.map((s) => ({ ...s }));
  if (!head.length) return rest;
  const cut = head[head.length - 1].fEnd;
  const out = [...head];
  for (const s of rest) {
    if (s.fEnd > cut) out.push(s.fEnd === cut ? { ...s, fEnd: cut } : { ...s });
  }
  const clean = [];
  for (const s of out) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].fEnd = s.fEnd;
    else clean.push(s);
  }
  clean[clean.length - 1].fEnd = SPLIT_F;
  return clean;
}

function ctrlToMask(c) { return (c.up ? 1 : 0) | (c.right ? 2 : 0) | (c.down ? 4 : 0) | (c.left ? 8 : 0); }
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

function extractFrameSegs(toggles, endF) {
  const segs = [];
  let curM = -1;
  for (let f = 0; f < endF; f++) {
    const m = ctrlToMask(ReplayRecorder.getControlsAtFrame(toggles, f));
    if (m !== curM) {
      if (curM !== -1) segs.push({ fEnd: f, mask: curM });
      curM = m;
    }
  }
  segs.push({ fEnd: endF, mask: curM });
  return segs;
}

// Run the candidate opening, then hand off to the fixed tail and score the real finish frame.
function evalBlock(sim, carId, baseSnap, segs, tailToggles, recordRec = null) {
  sim.restore(baseSnap);
  let si = 0;
  let cp0F = -1, cp1F = -1, cp1V = 0, minY = 999, finF = -1, finV = 0, survived = 0;
  for (let f = 0; f < SPLIT_F; f++) {
    while (si < segs.length - 1 && f >= segs[si].fEnd) si++;
    const c = maskToCtrl(segs[si].mask);
    const s = sim.step(carId, c, 1, MAX_LAP_F);
    if (recordRec) recordRec.recordFrame(c);
    survived = f + 1;
    if (s.position.y < minY) minY = s.position.y;
    if (cp0F === -1 && s.nextCheckpointIndex >= 1) cp0F = f + 1;
    if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
    if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
    if (s.position.y < 0.22 || s.position.y > 62.0) break;
  }
  if (finF === -1) {
    for (let f = SPLIT_F; f < MAX_LAP_F; f++) {
      const c = ReplayRecorder.getControlsAtFrame(tailToggles, f);
      const s = sim.step(carId, c, 1, MAX_LAP_F);
      if (recordRec) recordRec.recordFrame(c);
      survived = f + 1;
      if (s.position.y < minY) minY = s.position.y;
      if (cp1F === -1 && s.nextCheckpointIndex >= 2) { cp1F = f + 1; cp1V = s.speedKmh; }
      if (s.hasFinished) { finF = f + 1; finV = s.speedKmh; break; }
    }
  }
  // Unfinished runs must always rank below any real finish (a 22s lap), so the penalty is anchored
  // above the frame cap rather than below it.
  const fitness = finF > 0 && minY >= 0.22 ? finF : 24000 + (MAX_LAP_F - Math.min(survived, MAX_LAP_F));
  return { cp0F, cp1F, cp1V, minY, finF, finV, survived, fitness };
}

function mutateFrameSegs(inSegs, mode, rng) {
  const segs = inSegs.map((s) => ({ ...s }));
  const nOps = mode === "macro" ? 1 + Math.floor(rng() * 3) : 1;
  const hill = BLOCK_MUT === 1 ? SPLIT_F : SPLIT_F * 2;
  for (let op = 0; op < nOps; op++) {
    const r = rng();
    const maxIdx = Math.max(1, segs.findIndex((s) => s.fEnd > hill) > 1 ? segs.findIndex((s) => s.fEnd > hill) : segs.length - 1);
    const idx = Math.floor(rng() * maxIdx);
    if (r < 0.46 && segs.length > 2) {
      const df = Math.round((rng() * 2 - 1) * (mode === "macro" ? 40 : 6));
      const lo = idx === 0 ? 2 : segs[idx - 1].fEnd + 2;
      const hi = segs[idx + 1] ? segs[idx + 1].fEnd - 2 : SPLIT_F - 2;
      if (hi > lo) segs[idx].fEnd = Math.max(lo, Math.min(hi, segs[idx].fEnd + df));
    } else if (r < 0.64 && segs.length > 10) {
      segs.splice(idx, 1);
    } else if (r < 0.84) {
      segs[idx].mask = rng() < 0.75 ? [1, 3, 9][Math.floor(rng() * 3)] : [1, 3, 9, 5, 7, 13][Math.floor(rng() * 6)];
      if (segs[idx].fEnd > SPLIT_F) segs[idx].fEnd = SPLIT_F;
    } else if (segs.length < 160) {
      const prevF = idx === 0 ? 0 : segs[idx - 1].fEnd;
      if (segs[idx].fEnd - prevF > 10) {
        const mid = Math.round(prevF + (segs[idx].fEnd - prevF) * (0.25 + rng() * 0.5));
        segs.splice(idx, 0, { fEnd: mid, mask: [1, 3, 9][Math.floor(rng() * 3)] });
      }
    }
  }
  const clean = [];
  for (const s of segs) {
    if (clean.length && clean[clean.length - 1].mask === s.mask) clean[clean.length - 1].fEnd = s.fEnd;
    else clean.push(s);
  }
  clean[clean.length - 1].fEnd = SPLIT_F;
  return clean;
}

if (process.env.MP_S1B_WORKER === "1") {
  const wid = Number(process.env.MP_S1B_WID);
  const sim = await PolyTrackSim.create(ASSET_DIR);
  const track = sim.loadTrackFile(TRACK_PATH);
  const carId = sim.createCar(track);
  const baseSnap = sim.snapshot();
  const refToggles = ReplayRecorder.deserialize(fs.readFileSync(REF_PATH, "utf8").trim());
  const tailToggles = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());
  const refSegs = extractFrameSegs(refToggles, SPLIT_F);

  const rng = makeRng((Date.now() ^ (wid * 1000003)) >>> 0);
  let pool = [refSegs];
  let bestFit = 99999;
  let bestSurvived = 0;

  process.on("message", (msg) => {
    if (msg.type === "sync") { pool = msg.pool; bestFit = msg.bestFit; bestSurvived = msg.bestSurvived || 0; }
    else if (msg.type === "stop") process.exit(0);
  });

  const endTime = Date.now() + DURATION_SEC * 1000;
  let evals = 0, hits = 0;
  while (Date.now() < endTime) {
    const parent = pool[Math.floor(rng() * pool.length)];
    const cand = mutateFrameSegs(parent, rng() < 0.5 ? "macro" : "fine", rng);
    const res = evalBlock(sim, carId, baseSnap, cand, tailToggles);
    evals++;
    if (res.finF > 0) hits++;
    if (res.fitness < bestFit + 30 || (res.finF <= 0 && res.survived > bestSurvived + 20)) {
      try { process.send({ type: "hit", segs: cand, res }); } catch {}
    }
    if (evals % 40 === 0) {
      try { process.send({ type: "hb", evals: 40, hits }); } catch {}
      hits = 0;
      await new Promise((r) => setImmediate(r));
    }
  }
  process.exit(0);
} else {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const sim0 = await PolyTrackSim.create(ASSET_DIR);
  const track0 = sim0.loadTrackFile(TRACK_PATH);
  const car0 = sim0.createCar(track0);
  const baseSnap = sim0.snapshot();
  const refToggles = ReplayRecorder.deserialize(fs.readFileSync(REF_PATH, "utf8").trim());
  const tailToggles = ReplayRecorder.deserialize(fs.readFileSync(TAIL_PATH, "utf8").trim());
  const refSegs = extractFrameSegs(refToggles, SPLIT_F);
  const tailSegs = extractFrameSegs(tailToggles, SPLIT_F);

  const hybSegs = hybridSegs(refSegs, tailSegs);
  const refRes = evalBlock(sim0, car0, baseSnap, refSegs, tailToggles);
  const tailRes = evalBlock(sim0, car0, baseSnap, tailSegs, tailToggles);
  const hybRes = evalBlock(sim0, car0, baseSnap, hybSegs, tailToggles);

  console.log(`=== S1 block transplant (${N_PROCS} procs) | splitF=${SPLIT_F} | ${DURATION_SEC}s ===`);
  const fmt = (r) =>
    `split=${(r.cp0F / 1000).toFixed(3)}s cp1=${r.cp1F > 0 ? (r.cp1F / 1000).toFixed(3) + "s" : "-"} lap=${r.fitness < 99999 ? (r.fitness / 1000).toFixed(3) + "s" : "DNF"}`;
  console.log(`  ref=${path.basename(REF_PATH)} -> ${fmt(refRes)}`);
  console.log(`  tail=${path.basename(TAIL_PATH)} -> ${fmt(tailRes)}`);
  console.log(`  hybrid(ref<${HYBRID_F}+tail) -> ${fmt(hybRes)}`);

  let bestFit = Math.min(refRes.fitness, tailRes.fitness, hybRes.fitness);
  let bestSurvived = Math.max(refRes.survived, tailRes.survived, hybRes.survived);
  let bestCP1 = tailRes.cp1F;
  let pool = [
    { segs: refSegs, res: refRes },
    { segs: tailSegs, res: tailRes },
    { segs: hybSegs, res: hybRes },
  ];
  if (hybRes.fitness < 99999) saveBest(hybSegs, `hybrid_${(hybRes.fitness / 1000).toFixed(3)}s`);

  function saveBest(segs, tag) {
    const rec = new ReplayRecorder();
    const v = evalBlock(sim0, car0, baseSnap, segs, tailToggles, rec);
    if (v.fitness < 99999) {
      const str = rec.serialize() + "\n";
      fs.writeFileSync(path.join(OUT_DIR, `s1b_${tag}.replay`), str);
      fs.writeFileSync(path.join(OUT_DIR, "best_s1_block.replay"), str);
    }
  }

  function rebuildPool() {
    const valid = pool.filter((e) => e.res.fitness < 99999);
    if (!valid.length) return;
    const all = pool.filter((e) => e.res);
    all.sort((a, b) => a.res.fitness - b.res.fitness);
    const next = all.slice(0, 8);
    const byDepth = [...all].sort((a, b) => b.res.survived - a.res.survived).slice(0, 4);
    const seen = new Set();
    pool = [];
    for (const e of [...next, ...byDepth]) {
      const key = `${Math.round(e.res.fitness)}_${e.res.cp1F}`;
      if (!seen.has(key)) { seen.add(key); pool.push(e); }
    }
  }

  function syncAll() {
    const segsPool = pool.map((e) => e.segs);
    for (const w of workers) { try { w.send({ type: "sync", pool: segsPool, bestFit, bestSurvived }); } catch {} }
  }

  const workers = [];
  let totalEvals = 0, totalHits = 0;
  const t0 = Date.now();

  for (let i = 0; i < N_PROCS; i++) {
    const w = fork(__filename, process.argv.slice(2), {
      env: { ...process.env, MP_S1B_WORKER: "1", MP_S1B_WID: String(i + 1) },
    });
    w.on("error", () => {});
    w.on("message", (msg) => {
      if (msg.type === "hb") { totalEvals += msg.evals; totalHits += msg.hits; }
      else if (msg.type === "hit") {
        pool.push({ segs: msg.segs, res: msg.res });
        if (msg.res.survived > bestSurvived) bestSurvived = msg.res.survived;
        if (msg.res.fitness < bestFit - 0.5) {
          bestFit = msg.res.fitness;
          const dt = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(`🏆 [${dt}s | ${totalEvals} evals] NEW LAP=${(bestFit / 1000).toFixed(3)}s | split=${(msg.res.cp0F / 1000).toFixed(3)}s cp1=${(msg.res.cp1F / 1000).toFixed(3)}s@${msg.res.cp1V.toFixed(1)} | segs=${msg.segs.length}`);
          saveBest(msg.segs, `${(bestFit / 1000).toFixed(3)}s`);
        }
        if (pool.length > 60) rebuildPool();
      }
    });
    workers.push(w);
  }

  const timer = setInterval(() => {
    rebuildPool();
    syncAll();
    const dt = (Date.now() - t0) / 1000;
    const minCP1 = Math.min(...pool.filter((e) => e.res.cp1F > 0).map((e) => e.res.cp1F), 99999);
    console.log(`[${dt.toFixed(0)}s/${DURATION_SEC}s | ${(totalEvals / Math.max(1, dt)).toFixed(0)}/s] evals=${totalEvals} finishes=${totalHits} | bestLap=${bestFit < 99999 ? (bestFit / 1000).toFixed(3) + "s" : "DNF"} | minCP1=${minCP1 < 99999 ? (minCP1 / 1000).toFixed(3) + "s" : "-"}`);
    if (dt >= DURATION_SEC) {
      clearInterval(timer);
      for (const w of workers) { try { w.send({ type: "stop" }); } catch {} }
      console.log(`S1 BLOCK DONE in ${dt.toFixed(1)}s | best lap=${bestFit < 99999 ? (bestFit / 1000).toFixed(3) + "s" : "DNF"}`);
      setTimeout(() => process.exit(0), 200);
    }
  }, 15000);
}

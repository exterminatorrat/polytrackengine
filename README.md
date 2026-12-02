# polytrackengine

Headless PolyTrack simulation engine and Deep RL training framework for optimizing racing lines toward world-record times.

## Architecture

- `scripts/fetch_polytrack.mjs` — Fetches PolyTrack `0.6.3` simulation assets locally into `vendor/` (gitignored) and extracts bit-exact collision meshes (`init_payload.bin`).
- `sim/engine.mjs` — Pure Node.js headless wrapper around PolyTrack's `polytrack_physics.wasm` (1000 Hz deterministic Bullet physics, zero WebGL/browser runtime overhead).
- `sim/track.mjs` — Decodes `PolyTrack2` track export strings (parts, start transform, checkpoints, finishes).
- `sim/replay.mjs` — Records controls and serializes/deserializes PolyTrack-compatible replay strings.
- `sim/benchmark.mjs` — Verifies determinism, replay parity, and single/multi-core simulation throughput.

## Quickstart (Phase 1)

```bash
# 1. Fetch local PolyTrack 0.6.3 assets & extract collision geometry (one-time)
npm run fetch:polytrack

# 2. Run determinism check + throughput benchmark on Summer 1
npm run bench:sim
```

## Roadmap

- [x] **Phase 1:** Repo bootstrap, asset extractor, headless Node.js WASM physics engine, track parser, replay serializer, multi-core benchmark
- [x] **Phase 2:** Python Gymnasium vectorized environment (`env/`), binary IPC bridge, virtual track centerline & wall raycast observations, dense reward shaping
- [ ] **Phase 3:** Deep RL training pipeline (`train/` — PPO baseline → IQN) with automatic PB replay export
- [ ] **Phase 4:** Per-track WR fine-tuning (checkpoint curriculum + trajectory refinement) and multi-track generalization

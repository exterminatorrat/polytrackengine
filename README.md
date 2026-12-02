# polytrackengine

Headless PolyTrack simulation engine and Deep RL training framework for optimizing racing lines toward world-record times.

## Architecture

- `scripts/fetch_polytrack.mjs` — Fetches PolyTrack `0.6.3` simulation assets locally into `vendor/` (gitignored) and extracts bit-exact collision meshes (`init_payload.bin`).
- `sim/engine.mjs` — Pure Node.js headless wrapper around PolyTrack's `polytrack_physics.wasm` (1000 Hz deterministic Bullet physics, zero WebGL/browser runtime overhead).
- `sim/track.mjs` — Decodes `PolyTrack2` track export strings (parts, start transform, checkpoints, finishes).
- `sim/replay.mjs` — Records controls and serializes/deserializes PolyTrack-compatible replay strings.
- `sim/benchmark.mjs` — Verifies determinism, replay parity, and single/multi-core simulation throughput.

## Quickstart

```bash
# 1. Fetch local PolyTrack 0.6.3 assets & extract collision geometry (one-time)
npm run fetch:polytrack

# 2. Run determinism check + multi-core throughput benchmark
npm run bench:sim

# 3. Install Python dependencies and run tests
uv sync --extra dev
uv run pytest -s

# 4. Train Risk-Seeking IQN (or PPO) on Summer 1 (auto-exports PB replays)
uv run python -m train.iqn --num-envs 20 --substeps 20 --wall-impulse-threshold 0 --total-steps 5000000 --run-dir runs/summer1_iqn
# Or PPO:
uv run python -m train.ppo --num-envs 16 --substeps 30 --use-layer-norm --activation silu --total-steps 2000000 --run-dir runs/summer1_ppo

# 5. Segment-by-segment 1ms TAS bruteforce on any finished PB replay
uv run python -m train.bruteforce runs/summer1_iqn/replays/pb_*.replay --output runs/summer1_iqn/pb_tas.replay --workers 10

# 6. Watch replays side-by-side in the standalone 3D WebGL2 viewer (opens in Vivaldi)
npm run viewer -- runs/summer1_iqn/pb_tas.replay
```

## Roadmap

- [x] **Phase 1:** Repo bootstrap, asset extractor, headless Node.js WASM physics engine, track parser, replay serializer, multi-core benchmark
- [x] **Phase 2:** Python Gymnasium vectorized environment (`env/`), binary IPC bridge, virtual track centerline & wall raycast observations, dense reward shaping
- [x] **Phase 3:** Deep RL training pipeline (`train/` — CleanRL-style PPO with running obs normalization, checkpointing, greedy evaluator, and automatic PB replay export)
- [x] **Phase 4–6:** Connected centerline across all 17 official tracks, calibrated border insta-death, prefix curriculum, 91-float driving telemetry (angular velocity + lookahead road widths), Risk-Seeking IQN (`train/iqn.py`), 8/10-core Segment-by-Segment TAS Bruteforce (`train/bruteforce.py`), and standalone 3D WebGL2 Vivaldi viewer (`scripts/viewer.mjs`)

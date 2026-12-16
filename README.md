<div align="center">

# `polytrackengine`

**Headless, bit-exact PolyTrack 0.6.3 physics engine, Deep RL training framework, and multi-process 1 ms TAS optimizer.**

[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A520-339933?style=flat-square&logo=node.js&logoColor=white)](https://nodejs.org/)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Physics](https://img.shields.io/badge/Physics-1000%20Hz%20Bullet%20WASM-111827?style=flat-square)](#1-headless-wasm-physics--sparse-heap-snapshotting)
[![PolyTrack](https://img.shields.io/badge/PolyTrack-0.6.3%20Bit--Exact-0F766E?style=flat-square)](#wire-formats--replay-parity)

<br />

*Zero browser overhead · Deterministic 1000 Hz WASM · Sparse delta heap snapshots · Risk-Seeking IQN & PPO · Sigma-Delta PWM TAS*

</div>

---

## Overview

`polytrackengine` extracts PolyTrack `0.6.3`'s deterministic Bullet physics WebAssembly module (`polytrack_physics.wasm`) and collision geometry (`init_payload.bin`) to run headless in pure Node.js—with bit-exact replay parity against the official browser client.

On top of the headless kernel, the repository implements a full autonomous racing stack:
- **Vectorized Gymnasium Environment (`env/`)** backed by persistent Node.js workers over a compact binary stdio IPC protocol.
- **Deep Reinforcement Learning (`train/`)** featuring Risk-Seeking Dueling IQN, CleanRL-style PPO, prefix curriculum learning, and autonomous Behavioral Cloning pretraining.
- **Multi-Process 1 ms TAS Optimization (`train/bruteforce.py`, `scripts/tas/`)** combining sparse WASM heap snapshotting, multi-stage beam search, frame-based shredding, and **Sigma-Delta PWM continuous steering** to eliminate full-lock tire scrub.
- **Standalone 3D WebGL2 Viewer (`scripts/viewer.mjs`)** for frame-accurate replay inspection and side-by-side `--ghost` telemetry comparison.

### Summer 1 Benchmarks

<img width="1440" height="819" alt="Screenshot 2026-12-13 at 04 32 57" src="https://github.com/user-attachments/assets/4ec2043a-be4c-4d66-a7f1-022191f33f25" />

| Milestone | Split / Time | Key Technique | Artifact |
| :--- | :---: | :--- | :--- |
| **Full Lap PB** | **`21.904s`** (`308.8 km/h` finish, `343.6 km/h` peak) | ΣΔ-PWM Final Deck + Pure-Pursuit Exit-A rollout (`-219 ms` vs human RTA WR) | [`replays/summer1_wr_21.904s.replay`](replays/summer1_wr_21.904s.replay) |
| **CP1 Split PB** | **`9.439s`** (`350.3 km/h`) | Frame-based opening & ramp-drop shredder (`-9 ms` vs the PB lap's own CP1) | [`replays/summer1_cp1_9.439s.replay`](replays/summer1_cp1_9.439s.replay) |

Gate convention: `cp0`, `cp1`, `cp2` are the three checkpoints after the start gate, and all split comparisons use that ordering. Splits of the PB lap, re-simulated from frame 0:

| Gate | Time | Speed |
| :--- | :---: | :---: |
| `cp0` | `4.079s` | `186.0 km/h` |
| `cp1` | `9.448s` | `320.2 km/h` |
| `cp2` | `14.744s` | `248.2 km/h` |
| **Finish** | **`21.904s`** | **`308.8 km/h`** |

`replays/summer1_wr_latest.replay` always mirrors the newest verified PB, and `replays/` keeps the whole rung-by-rung progression back to `22.115s`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Assets["Asset Pipeline"]
        F["scripts/fetch_polytrack.mjs"] --> P["init_payload.bin<br/>186 part meshes + detectors"]
        F --> W["polytrack_physics.wasm<br/>1000 Hz Bullet WASM"]
    end

    subgraph Kernel["Headless Simulation Core (Node.js)"]
        P --> E["sim/engine.mjs<br/>PolyTrackSim + Heap Snapshots"]
        W --> E
        T["sim/track.mjs<br/>PolyTrack2 Base62+zlib"] --> E
        G["sim/geometry.mjs<br/>Spatial Hash Raycaster + Centerline"] --> WS["sim/worker_server.mjs<br/>91-float Obs · 12 Actions"]
        E --> WS
        R["sim/replay.mjs<br/>24-bit Toggle Codec"] <--> WS
    end

    subgraph RL["Deep RL Stack (Python / PyTorch)"]
        WS <== "Binary Stdio IPC<br/>396 B/step" ==> ENV["env/polytrack_env.py<br/>PolyTrackVecEnv"]
        ENV --> IQN["train/iqn.py<br/>Risk-Seeking Dueling IQN"]
        ENV --> PPO["train/ppo.py<br/>CleanRL PPO + LayerNorm/SiLU"]
        R --> BC["train/bc_pretrain.py<br/>Behavioral Cloning"]
        BC -. "init weights" .-> PPO
    end

    subgraph TAS["Multi-Process 1 ms TAS Suite"]
        E --> BF["train/bruteforce.py<br/>sim/bruteforce_worker.mjs"]
        E --> SCRIPTS["scripts/tas/mp_*.mjs<br/>Beam · Frame Shredder · ΣΔ-PWM"]
        BF --> R
        SCRIPTS --> R
    end

    R --> V["scripts/viewer.mjs<br/>3D WebGL2 + Ghost Viewer"]
```

---

## Technical Deep Dive

### 1. Headless WASM Physics & Sparse Heap Snapshotting

[`sim/engine.mjs`](sim/engine.mjs) loads `lib/polytrack_physics.js` and `polytrack_physics.wasm` inside an isolated `node:vm` context with zero DOM or WebGL dependencies:

- **Collision & Detector Registration:** Parses `init_payload.bin` into `Float32Array` buffers and registers the vehicle hull (`initializeCarCollisionShape`) plus all **186 track part collision meshes**, checkpoint/finish detectors, and start offsets via WASM `ccall`.
- **227-Byte Binary Car State (`parseCarState`):** Decodes the raw WASM `updateCarModel()` buffer bit-for-bit, extracting frame counters, speed (`km/h`), start/finish/checkpoint flags, world position, orientation quaternion, per-step collision impulses, 4-wheel contact positions/normals, suspension length/velocity, wheel delta rotation, skid info, steering angle, and input flags.
- **Bit-Exact Heap Snapshotting & Sparse Deltas:**
  - `sim.snapshot()` / `sim.restore(snap)` copies the full WASM linear memory (`HEAPU8`, ~23 MB) for exact state branching.
  - `sim.snapshotDelta(baseSnap)` / `sim.restoreDelta(baseSnap, delta)` computes a sparse 32-bit word diff (`{ indices: Uint32Array, values: Uint32Array }`), shrinking each live physics state to **~36–80 KB** with **~1.5 ms** bit-exact restoration—enabling hundreds of concurrent physics states in RAM for multi-stage beam search and MCTS.

### 2. Spatial Geometry, Binary IPC & Observation Space

[`sim/geometry.mjs`](sim/geometry.mjs) builds two acceleration structures per loaded track:
- **`TrackRaycaster`:** Flattens all transformed track triangles (`[ax, ay, az, e1, e2]`) into a 3D uniform spatial hash grid (`cellSize = 10` m) for fast ray-triangle intersection.
- **`TrackCenterline`:** Constructs a connected centerline across all 17 official tracks, precomputes checkpoint progress meters, and precomputes upcoming left/right road widths via raycasts.

[`env/polytrack_env.py`](env/polytrack_env.py) spawns one persistent `sim/worker_server.mjs` subprocess per vectorized environment and communicates over unbuffered binary stdio (`stdin`/`stdout`):

| Opcode | Command | Request Payload | Response Payload |
| :---: | :--- | :--- | :--- |
| `1` | `RESET` | `<BBH` (4 B) | `91 × float32` (364 B) |
| `2` | `STEP` | `<BBH` (`action`, `substeps`) | `91 × float32` + `<fiifffiI` (364 + 32 = **396 B**) |
| `3` | `EXPORT_REPLAY` | `<BBH` (4 B) | Serialized PolyTrack replay string |
| `5` | `RESET_PREFIX` | `<BBHH` + action bytes | `91 × float32` (364 B) — prefix curriculum replay |
| `6` | `RESET_TOGGLES` | `<BBHI` + JSON toggles | `91 × float32` (364 B) — exact toggle-frame seek |

<details>
<summary><strong>91-Float Observation Vector & 12-Action Discrete Space</strong></summary>

#### Observation Space (`OBS_DIM = 91`, `float32`)

| Slice | Dim | Features | Normalization / Frame |
| :--- | :---: | :--- | :--- |
| Kinematics | 12 | Local velocity `(vx, vy, vz)`, speed (`km/h`), local up vector `(ux, uy, uz)`, steering angle, heading alignment, distance to centerline, max collision impulse, normalized lap progress | Car local frame (`+Z` fwd, `+X` left, `+Y` up) |
| Wheel Telemetry | 12 | 4× wheel contact flags, 4× wheel skid info, 4× suspension length (`× 5.0`) | Per-wheel `[FL, FR, RL, RR]` |
| Raycasts | 11 | 9 horizontal rays (`±90°, ±60°, ±35°, ±18°, 0°`) + 2 pitch rays (`±15°`) from roof origin `(0, +0.6, 0)` | Divided by `100.0 m` max range |
| Centerline Lookahead | 30 | 10 local-frame `(x, y, z)` waypoints at `[5, 10, 18, 28, 40, 55, 75, 100, 130, 165]` m | Divided by `100.0 m` |
| Previous Action | 3 | Throttle−Brake `{-1,0,1}`, Right−Left `{-1,0,1}`, simultaneous Gas+Brake flag | Previous step controls |
| Angular Velocity | 3 | Local `(pitch, yaw, roll)` derived from `inv(prevQ) * curQ` (`2 / dt`) | Scaled by `1 / 5.0`, clipped to `[-5, 5]` |
| Lookahead Road Widths | 20 | Left/right wall distances at all 10 lookahead waypoints | Divided by `30.0 m` |

#### Action Space (`NUM_ACTIONS = 12`)

| ID | Controls | ID | Controls | ID | Controls |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `0` | Coast | `4` | Left | `8` | Brake + Right |
| `1` | Gas | `5` | Right | `9` | Drift Left (Gas + Brake + Left) |
| `2` | Gas + Left | `6` | Brake | `10` | Drift Right (Gas + Brake + Right) |
| `3` | Gas + Right | `7` | Brake + Left | `11` | Gas + Brake |

</details>

### 3. Deep RL Training Pipeline

- **Risk-Seeking Dueling IQN (`train/iqn.py`):** Implicit Quantile Network (`IQNNetwork`) with a 2-layer `LayerNorm + SiLU` state encoder, 64-basis cosine quantile embeddings (`cos(π · i · τ)`), and dueling value/advantage heads. Evaluates upper-tail quantiles (`risk_tau_min = 0.5 .. risk_tau_max = 1.0`) to optimize for PB-chasing tail performance rather than conservative average returns. Supports n-step returns (`n_step = 5`), Polyak target updates (`tau = 0.005`), replay-buffer seeding (`--seed-replays`), margin warmstart, and prefix curriculum resets.
- **CleanRL PPO (`train/ppo.py`):** Clipped surrogate objective with GAE (`γ = 0.995`, `λ = 0.95`), orthogonal weight initialization, optional `LayerNorm + SiLU` (`ActorCritic`), Welford online observation normalization (`RunningMeanStd`), linear entropy annealing, target-KL early stopping, and automatic PB `.replay` export.
- **Autonomous Behavioral Cloning (`train/bc_pretrain.py`):** Clones self-generated elite `.replay` files into a PPO-compatible `ActorCritic` checkpoint (`--init-weights`) to warmstart policy optimization without human demonstrations.

### 4. Multi-Process 1 ms TAS Optimization Suite

Beyond neural policies, the engine includes parallel CPU optimizers operating directly at PolyTrack's native **1000 Hz (1 ms)** input resolution:

- **Segment-by-Segment Bruteforce (`train/bruteforce.py`, `sim/bruteforce_worker.mjs`):** Multi-worker checkpoint-segmented coordinate search over toggle timings (`±150, ±50, ±15, ±4, ±1` ms coarse/fine passes) and pulse injection/pruning.
- **Multi-Process Frame Shredders (`scripts/tas/mp_frame_shredder.mjs`, `mp_full_shredder.mjs`, `mp_s1_opening.mjs`):** `child_process.fork` fleets (scaling linearly across 10–26+ CPU cores) that mutate absolute frame-indexed control segments (`{ fEnd, mask }`) with zero ripple propagation.
- **Multi-Stage Beam Search (`scripts/tas/mp_beam_s3_205.mjs`, `mp_beam_s3_308.mjs`, `mp_beam_s1s2.mjs`):** Uses WASM heap snapshots to explore high-speed banked lines under explicit physical invariants (minimum bowl velocity, curb clearance, and exit alignment).
- **Sigma-Delta PWM Continuous Steering (`scripts/tas/mp_pwm_s3.mjs`, `mp_pwm_s4.mjs`):** Parameterizes steering across a section as continuous duty-cycle knots `u[0..K-1] ∈ [-1, +1]` and modulates them into binary Left/Right key inputs via a 1st-order Sigma-Delta modulator at a configurable quantum (default `15 ms`), producing analog-equivalent steering arcs that eliminate full-lock tire scrub on high-speed decks.
- **CMA-ES Sector Solvers (`scripts/tas/mp_cmaes_*.mjs`):** Treats a sector's 1000 Hz input as a residual/PWM knot vector and evolves it against true finish time or a calibrated lip/landing objective, with sector-specific variants for Jump-2 launch, U-turn, banking, and closed S4 shredding.
- **Closed-Loop Pure-Pursuit Rollouts (`scripts/tas/mp_s3_beam_pp.mjs`):** Seeds beam snapshots from clean entry-brake prefixes, then lets a Pure-Pursuit controller drive the sector at 1000 Hz with 1.1–2.1° micro-PWM steering corrections before handing off to the next sector.
- **Autonomous WR Loop (`scripts/tas/auto_wr_loop.mjs`):** Chains S3 solve → S3/S4 splice → S4 CMA-ES over rotating best seeds and start frames, re-verifies every candidate from frame 0 under a `minY ≥ 0.22` ground-clearance invariant, and only then writes a new `replays/summer1_wr_<time>s.replay`. It terminates at its own sub-`21.824s` target.

### 5. Wire Formats & Replay Parity

- **Track Format (`sim/track.mjs`):** Decodes `PolyTrack2` export strings via custom variable-width Base62 (5/6-bit packing) → `zlib.inflateSync` → inner Base62 → part grid (`PART_SIZE = 5` m) with exact 24-orientation `ROTATION_QUATERNIONS`.
- **Replay Format (`sim/replay.mjs`):** Encodes 5 control channels (`up`, `right`, `down`, `left`, `reset`) as 24-bit little-endian frame toggle arrays, compressed with `zlib.deflateSync(level: 9)` and URL-safe Base64—directly importable into PolyTrack `0.6.3`.
- **3D WebGL2 Viewer (`scripts/viewer.mjs`):** Serves a zero-dependency local WebGL2 visualizer (`http://localhost:4173`) that simulates and renders the track geometry, centerline, car chassis/wheels, and an optional `--ghost` replay side-by-side.

---

## Quickstart

### Prerequisites
- **Node.js** `>= 20.0.0`
- **Python** `>= 3.11` with [`uv`](https://docs.astral.sh/uv/)

### 1. Bootstrap Assets & Verify Determinism

```bash
# Fetch PolyTrack 0.6.3 WASM + official tracks and extract collision meshes into vendor/ (gitignored)
npm run fetch:polytrack

# Verify built-in WASM determinism, bit-exact replay round-trip parity, and multi-core throughput
npm run bench:sim
```

Nothing here runs before step 1: `vendor/` holds the proprietary PolyTrack `0.6.3` build (physics WASM, collision payload, GLB models, and all 17 official `.track` files) pulled from `app-polytrack.kodub.com`, and it is deliberately gitignored instead of redistributed. The fetch needs network access plus a local Chrome/Chromium for the collision-mesh extraction pass (`CHROME_PATH` overrides the lookup).

Reference run on an Apple-silicon laptop: `38 ms` initialization, `66,079 ticks/s` single-worker (`1,322` RL steps/s at 20 Hz), `246,189 ticks/s` across 8 workers, and a bit-exact replay round trip.

### 2. Install Python Dependencies & Run Tests

```bash
uv sync --extra dev
uv run pytest -s
```

### 3. Train Deep RL Agents

```bash
# Risk-Seeking Dueling IQN on Summer 1 (auto-exports PB .replay files)
uv run python -m train.iqn \
  --num-envs 20 \
  --substeps 20 \
  --wall-impulse-threshold 0 \
  --total-steps 5000000 \
  --run-dir runs/summer1_iqn

# CleanRL PPO with LayerNorm + SiLU
uv run python -m train.ppo \
  --num-envs 16 \
  --substeps 30 \
  --use-layer-norm \
  --activation silu \
  --total-steps 2000000 \
  --run-dir runs/summer1_ppo

# Evaluate a trained checkpoint deterministically and export its replay
uv run python -m train.eval runs/summer1_ppo/best.pt --replay-out runs/summer1_ppo/eval.replay
```

### 4. Run 1 ms TAS Optimization

```bash
# Segment-by-segment 1 ms toggle bruteforce on any finished replay
uv run python -m train.bruteforce replays/summer1_wr_latest.replay \
  --output runs/tas/pb_tas.replay \
  --workers 10

# Multi-process zero-ripple frame shredder (seed, startFrame, procs, durationSec)
node scripts/tas/mp_frame_shredder.mjs replays/summer1_wr_latest.replay 9400 16 300

# Sigma-Delta PWM continuous steering optimizer on Final Deck (seed, startFrame, procs, durationSec, knots, quantumMs)
node scripts/tas/mp_pwm_s4.mjs replays/summer1_wr_latest.replay 18480 10 180 16 15
```

### 5. Inspect Replays in the 3D WebGL2 Viewer

```bash
# Watch the current WR replay against an earlier milestone ghost
npm run viewer -- replays/summer1_wr_21.904s.replay --ghost replays/summer1_wr_21.939s.replay --track summer1
```

### 6. Play a Replay in the Real Game on kodub.com

`www.kodub.com/apps/polytrack` just embeds `app-polytrack.kodub.com/0.6.3/`, so a replay can be played by the shipped client itself. [`scripts/tas/kodub_tas_client.js`](scripts/tas/kodub_tas_client.js) does the work: it hands the replay to the game's own simulation worker as the player car's recording and suppresses the live control stream, so the shipped engine steps the run one frame per millisecond in its own worker — frame-locked and independent of animation timing — with the real renderer, camera, HUD, checkpoint timers and finish detection.

**In your everyday browser (Vivaldi, Chrome, Edge, Brave)** — load the client once as an unpacked extension:

```bash
npm run tas:extension     # writes dist/polytrack-tas-extension/
```

Then open `vivaldi://extensions` (`chrome://extensions`, `edge://extensions`, `brave://extensions`), turn on Developer mode, choose **Load unpacked**, and pick `dist/polytrack-tas-extension/`. On `kodub.com/apps/polytrack` a TAS pill appears in the top-right corner of the game: load a replay from the pill (or drop a `.replay` anywhere on the page, or paste one), press `_` then `+` (or `Ctrl+Shift+=`, or the pill) to play and restart it, and `Esc` to hand the car back to manual driving. No server and no separate browser window.

**From a terminal** — the launcher supplies the replay up front and hosts a local replay API so the pill can list everything in `replays/`:

```bash
node scripts/play_polytrack_tas.mjs replays/summer1_wr_21.904s.replay --port 4174
```

- Load a track and the replay plays itself; `_` then `+` restarts it, `Esc` returns to manual driving, and the pill lists every replay in `replays/`.
- The launcher drives its own browser profile (`~/.capy/work/polytrack-tas-chrome`), so personal bests and ghosts recorded for these runs stay out of your normal profile. It defaults to Chrome; pass `--chrome "/Applications/Vivaldi.app/Contents/MacOS/Vivaldi"` to use Vivaldi, and `--manual` to open the site armed only on demand.

---

## Repository Layout

```text
polytrackengine/
├── sim/
│   ├── engine.mjs              # Headless WASM Bullet wrapper, 227 B state parser, heap & delta snapshots
│   ├── geometry.mjs            # 3D uniform spatial hash raycaster + connected track centerline & widths
│   ├── track.mjs               # PolyTrack2 Base62+zlib decoder & 24-orientation rotation quaternions
│   ├── replay.mjs              # Bit-exact 24-bit toggle-array replay recorder & codec
│   ├── worker_server.mjs       # Persistent binary-IPC RL worker (91-float obs, 12 actions)
│   ├── bruteforce_worker.mjs   # Stdio JSON worker for segment-by-segment 1 ms TAS search
│   ├── refine_worker.mjs       # Fine-grained replay refinement worker
│   └── benchmark.mjs           # Determinism, replay round-trip parity, and multi-core throughput suite
├── env/
│   └── polytrack_env.py        # Gymnasium PolyTrackEnv & vectorized PolyTrackVecEnv over binary IPC
├── train/
│   ├── iqn.py                  # Risk-Seeking Dueling IQN (cosine quantiles, n-step, replay seeding)
│   ├── ppo.py                  # CleanRL-style PPO (GAE, LayerNorm/SiLU, prefix curriculum)
│   ├── bc_pretrain.py          # Autonomous Behavioral Cloning pretrainer for PPO ActorCritic
│   ├── model.py                # ActorCritic MLP & Welford RunningMeanStd normalizer
│   ├── eval.py                 # Deterministic checkpoint evaluator & replay exporter
│   ├── bruteforce.py           # Multi-worker 1 ms segment TAS bruteforcer
│   └── refine.py               # Post-training toggle refinement
├── scripts/
│   ├── fetch_polytrack.mjs     # Local PolyTrack 0.6.3 asset fetcher & collision mesh extractor
│   ├── viewer.mjs              # Standalone 3D WebGL2 replay & ghost comparison server
│   ├── play_polytrack_tas.mjs  # 1:1 replay playback inside the real game on kodub.com
│   └── tas/                    # Beam search, frame shredders, ΣΔ-PWM optimizers, live TAS client & extension build
├── replays/                    # Verified WR & split .replay artifacts (up to 21.904s Summer 1)
└── tests/                      # Pytest suite covering env, PPO, IQN, bruteforce, and phases 4–6
```

<div align="center">
  <img src="docs/summer1_21957.svg" alt="Summer 1 autonomous 21.957 s run: racing line coloured by speed beside a speed-over-time profile" width="100%">
</div>

<h1 align="center">polytrackengine</h1>

<p align="center">
  <b>Bit-exact headless PolyTrack 0.6.3 for Deep RL and 1&nbsp;ms tool-assisted speedrunning.</b><br>
  The actual game physics, at 1000&nbsp;Hz, with no browser and no WebGL in the loop.
</p>

<p align="center">
  <a href="https://app-polytrack.kodub.com/0.6.3"><img alt="PolyTrack 0.6.3" src="https://img.shields.io/badge/PolyTrack-0.6.3-5eead4?style=flat-square&labelColor=0b0f14"></a>
  <img alt="Node 20+" src="https://img.shields.io/badge/Node-20%2B-5eead4?style=flat-square&labelColor=0b0f14">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-5eead4?style=flat-square&labelColor=0b0f14">
  <img alt="PyTorch 2.5+" src="https://img.shields.io/badge/PyTorch-2.5%2B-5eead4?style=flat-square&labelColor=0b0f14">
</p>

<p align="center">
  <b>21.957&nbsp;s</b> on Summer 1 — <b>158&nbsp;ms</b> under the published 22.115&nbsp;s human in-game WR,
  <b>134&nbsp;ms</b> off the 21.823&nbsp;s TAS WR.
</p>

---

## Why this exists

PolyTrack's physics is fixed-step and deterministic: the same inputs produce the same trajectory on every
machine. That makes the game a clean substrate for two things a human driver cannot do at scale — millions of
reinforcement-learning episodes, and exhaustive millisecond-level input search.

This repository wraps the real `polytrack_physics.wasm` from the game rather than reimplementing it. The car,
track meshes, collision geometry and update loop are PolyTrack's own, so a run found here is a run the game will
reproduce. Everything else is infrastructure: a binary IPC bridge, a Gymnasium environment, PPO/IQN trainers, a
segment-by-segment TAS optimiser, and a WebGL2 replay viewer.

## Results

Summer 1 (the default track). Every time below is measured by re-simulating the committed replay at 1&nbsp;kHz;
checkpoint splits are game frames, and the speeds are the car's speed through each checkpoint.

| Run | Time | CP1 | CP2 | CP3 | Top speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| **This repo** | **21.957 s** | 4.079 s | 9.489 s | 14.724 s | 337.8 km/h |
| [Human in-game WR](https://nickita.org/polytrack-tas/) | 22.115 s | 4.079 s | 9.600 s | 14.867 s | 321.6 km/h |
| TAS WR ([wjairplane](https://wjairplane.com/projects/polytrack-tas/)) | 21.823 s | — | — | — | — |

The two laps on disk are `replays/summer1_wr_21.957s.replay` and `replays/summer1_wr_22.115s.replay`; the
21.957&nbsp;s lap is 220 input toggles over 21,957 physics ticks.

The lap gains its time after CP1: an identical launch, then 111&nbsp;ms ahead by CP2 and 143&nbsp;ms ahead by
CP3 while carrying 6.4&nbsp;km/h more speed. The remaining gap to the TAS record is 0.134&nbsp;s. Published
records move; these are the figures this repo is measured against as of December 2026.

## Architecture

```mermaid
flowchart TB
  CDN["PolyTrack 0.6.3 CDN"] -->|"npm run fetch:polytrack"| VENDOR["vendor/ · WASM · GLB · collision meshes"]
  VENDOR --> ENGINE["sim/engine.mjs · 1 kHz WASM · snapshots"]
  ENGINE --> CODECS["track · replay · geometry"]
  CODECS -->|"91 observations · 12 actions"| ENV["worker_server.mjs + env/"]
  ENV --> TRAIN["PPO · IQN · BC"]
  TRAIN --> PB["replays/*.replay · exact 1 ms toggles"]
  PB --> TAS["bruteforce.py · segment beam search"]
  TAS -.->|"improved lap"| PB
  PB --> VIEWER["viewer.mjs · WebGL2 + telemetry"]
```

## Quickstart

**Requirements:** Node.js ≥ 20, Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), and Chrome/Chromium for the viewer.

```bash
# 1. Fetch PolyTrack 0.6.3 assets and extract collision meshes (one-time, ~7 MB, gitignored)
npm run fetch:polytrack

# 2. Verify determinism, replay parity and simulation throughput
npm run bench:sim

# 3. Install Python dependencies and run the test suite
uv sync --extra dev
uv run pytest -q

# 4. Train on Summer 1 (auto-exports finished PB replays into runs/<run>/replays/)
uv run python -m train.iqn --num-envs 20 --substeps 20 --wall-impulse-threshold 0 \
  --total-steps 5000000 --run-dir runs/summer1_iqn

uv run python -m train.ppo --num-envs 16 --substeps 30 --use-layer-norm --activation silu \
  --total-steps 2000000 --run-dir runs/summer1_ppo

# 5. Segment-by-segment 1 ms TAS search over a finished replay
uv run python -m train.bruteforce runs/summer1_iqn/replays/pb_*.replay \
  --output runs/summer1_iqn/pb_tas.replay --workers 8

# 6. Watch a replay, with an optional ghost, in the WebGL2 viewer
npm run viewer -- replays/summer1_wr_21.957s.replay \
  --ghost replays/summer1_wr_22.115s.replay
```

The viewer opens a local server on port `4173` and launches a browser; pass `--no-open` on headless machines.
`Space` plays/pauses, `C` cycles cameras, `R` restarts, and arrow keys step 50&nbsp;ms.

## Technical notes

### Physics and determinism

- The game's `polytrack_physics.wasm` is invoked once per millisecond through `updateCarModel`. There is no
  rendering, no `requestAnimationFrame`, and no wall-clock dependence.
- `PolyTrackSim` parses the 227-byte car state emitted by the WASM: position, quaternion, speed, wheel contact,
  suspension, skid, checkpoints, finish frame, and per-frame collision impulses.
- Snapshots are cheap, so the engine can branch from any frame and compare trajectories bit-for-bit. The
  benchmark asserts exact equality after a replay round-trip, not approximate equality.
- Track export strings are decoded locally (`sim/track.mjs`): parts, start transform, checkpoints, and finishes.
  The same decoder handles all 17 official Summer/Winter/Desert tracks; the pipeline is track-agnostic, though
  only Summer 1 has been pushed to record pace.

### Replay format

A replay is five toggle channels — `up`, `right`, `down`, `left`, `reset` — where each channel is a list of
24-bit frame numbers at which the key changes state. The channels are concatenated, zlib-compressed, then
base64url-encoded, which is the format PolyTrack itself stores. A run therefore contains no sampled positions
or floating-point state, only exact input events; physics does the rest. The 21.957&nbsp;s lap is 220 toggles
over 21,957 ticks.

### Environment contract

`env/PolyTrackEnv` is one Node worker; `env/PolyTrackVecEnv` runs N workers, auto-resets finished episodes, and
captures the replay string of every finish. The boundary is a length-prefixed binary protocol over stdio
(364-byte observations, 32-byte step metadata), which keeps IPC out of the training hotspot.

| Observation group | Dims | Contents |
| --- | ---: | --- |
| Kinematics | 12 | local velocity (3), speed, up vector (3), steering, heading alignment, lateral offset, collision impulse, lap progress |
| Wheel telemetry | 12 | contact (4), skid (4), suspension length (4) |
| Raycasts | 11 | 9 horizontal rays spanning ±90°, 2 pitched up/down; 100 m range |
| Lookahead waypoints | 30 | 10 distances from 5 m to 165 m, transformed into the car's local frame |
| Previous action | 3 | throttle axis, steer axis, brake flag |
| Angular velocity | 3 | local pitch, yaw (drift rate), roll |
| Road widths | 20 | left/right width at each of the 10 lookahead distances |
| **Total** | **91** | `float32` |

Actions are 12 discrete combinations of `W/A/S/D`: coast, gas, gas+steer, steer, brake, brake+steer, drift
(gas+brake+steer), and gas+brake. Steering is binary, so the policy learns cadence as well as direction.

The dense reward is:

```text
r_t = 1.0·Δprogress + 0.5·Δmax_progress + 25·Δcheckpoint − time_penalty·Δt

finish:  +200 + finish_time_bonus·(60 s − t_finish)   (+1500 for a clean on-track lap)
crash:   −15        missed checkpoint: −20        stuck / off-track: −10
```

Episodes end on a finish, a wall impulse above the configured threshold near a wall, a rollover, a missed
checkpoint, 4&nbsp;s without progress, leaving the track corridor, or the frame limit. The wall-kill threshold is
calibrated so that border contact is terminal, which prevents the policy from learning to lean on walls.

### Training

Two algorithms share the same environment and replay export:

| | PPO (`train/ppo.py`) | Risk-seeking IQN (`train/iqn.py`) |
| --- | --- | --- |
| Objective | clipped policy gradient, GAE (γ 0.995, λ 0.95), target-KL early stop | distributional Q-learning over sampled quantiles, n-step 5 |
| Network | 2×256 MLP actor/critic, optional LayerNorm + SiLU | 2×256 dueling head, 64 cosine embeddings, 32 quantiles |
| Exploration | entropy annealing 0.02 → 0.002 | ε-greedy 1.0 → 0.02 |
| Extras | prefix curriculum, BC warm start, running observation normalisation | replay-buffer seeding, quantile warm start, prefix curriculum |

The **risk-seeking** part matters: IQN samples τ from U[0.5, 1.0] and acts on the mean of that upper tail, so it
optimises for the fast outcomes of a noisy line rather than the average. Both trainers support a prefix
curriculum: PPO sometimes resets from a 20–85% prefix of its best lap so far, and IQN can start from a fixed
replay prefix, which keeps exploration near the racing line instead of the walls. `train/bc_pretrain.py` clones
elite autonomous replays into a PPO checkpoint so RL starts near 22.4&nbsp;s instead of climbing from
~23.5&nbsp;s.

### TAS search

`train/bruteforce.py` treats a replay as an ordered event list and optimises one checkpoint-bounded segment at a
time:

1. Split the lap at checkpoints: Start→CP0, CP0→CP1, … CPn→Finish.
2. Mutate toggle frames with coarse deltas (−150…+150&nbsp;ms) and fine deltas (−25…+25&nbsp;ms), including
   pulses of 15–160&nbsp;ms and coordinated multi-key shifts.
3. Re-simulate each candidate from the start line to its target checkpoint at 1&nbsp;kHz in a pool of Node
   workers. Keep a beam of the best candidates per segment.
4. Score by `frame − speed_weight·speed` so a candidate cannot buy time by arriving slow, then stitch the
   winning prefixes and verify the full lap.
5. Optional stages: deterministic de-chatter and multi-scale coordinate descent (`--coord-passes`), transition
   repair (`--repair-iters`), and policy-guided rollouts from an exact toggle prefix (`--policy`).

The defaults are deliberately conservative (beam 4, 1500 evaluations per segment). The committed 21.957&nbsp;s
laptime came out of this loop, and every candidate is a legal replay that can be loaded into the game.

`scripts/tas/` contains the one-off per-corner search harnesses used to probe specific sectors (bank entry,
curb bevel, jump launch, late braking). They are research scratchpads with hard-coded targets; the repeatable
pipeline is `train.bruteforce`.

### Throughput

Measured on a 2-core CI sandbox, one Node worker sustains **34.8k physics ticks/s** (34.8× realtime, ~696 policy
steps/s at 20&nbsp;Hz). The vectorised environment moved 21.7k ticks/s across 8 workers on the same 2 cores.
Because each worker is an independent OS process, throughput scales with physical cores; the TAS search saturates
every core it is given.

## CLI reference

| Command | Purpose | Useful flags |
| --- | --- | --- |
| `npm run fetch:polytrack` | Download 0.6.3 assets, extract `init_payload.bin` | `POLYTRACK_VERSION` |
| `npm run bench:sim` | Determinism, replay parity, single/multi-core throughput | `POLYTRACK_ASSET_DIR` |
| `uv run python -m train.ppo` | PPO training + greedy evaluation + replay export | `--num-envs`, `--substeps`, `--prefix-replay`, `--init-weights` |
| `uv run python -m train.iqn` | Risk-seeking IQN training | `--risk-tau-min`, `--seed-replays`, `--warmstart-steps` |
| `uv run python -m train.bc_pretrain` | Behaviour-cloning warm start for PPO | `--replays`, `--out-dir`, `--epochs` |
| `uv run python -m train.bruteforce` | Segment beam search at 1&nbsp;ms resolution | `--workers`, `--beam-width`, `--iters-per-seg`, `--policy` |
| `uv run python -m train.refine` | Parallel local toggle refinement | `--replay`, `--workers`, `--iters` |
| `uv run python -m train.eval` | Greedy checkpoint evaluation and replay export | `--track`, `--replay-out`, `--no-wall-kill` |
| `npm run viewer -- <replay>` | WebGL2 replay viewer with telemetry and ghost | `--ghost`, `--track`, `--port`, `--no-open` |

Every training run writes checkpoints, `metrics.jsonl`, and any finished PB replays to `runs/<run>/`; both
trainers can resume from a checkpoint and export a replay for the viewer or the TAS search.

## Repository layout

```text
sim/                 Node.js engine, track/replay codecs, geometry, IPC server, workers
env/                 Gymnasium single and vectorised environments
train/               PPO, IQN, BC pretraining, TAS bruteforce, refinement, evaluation
scripts/             Asset fetcher, WebGL2 viewer, per-corner TAS experiments
tests/               Physics, env, replay, training and determinism integration tests
replays/             Committed Summer 1 runs, including the 21.957 s PB and 22.115 s human WR
docs/                Generated telemetry artwork
vendor/              Fetched game assets (gitignored, never redistributed)
runs/                Training output (gitignored)
```

## Status

- [x] Headless WASM engine, track decoder, replay codec, multi-core benchmark
- [x] Vectorised Gymnasium environment, binary IPC, 91-float telemetry, dense reward
- [x] PPO, risk-seeking IQN, BC warm start, prefix curriculum, automatic PB export
- [x] 1&nbsp;ms segment beam search, policy-guided stitching, transition repair
- [x] WebGL2 viewer with speed/tyre/input telemetry and ghost comparison
- [ ] Sub-21.823&nbsp;s Summer 1 (TAS WR)
- [ ] Record-pace optimisation on the other 16 official tracks

## Notes

- PolyTrack is made by Kodub. This project is unaffiliated and does not redistribute game assets: `npm run
  fetch:polytrack` downloads the pinned 0.6.3 build from the official CDN into the gitignored `vendor/`
  directory.
- The engine tracks one game version at a time. Changing `POLYTRACK_VERSION` fetches a different build, but
  physics, track formats, and observation geometry may need updates.

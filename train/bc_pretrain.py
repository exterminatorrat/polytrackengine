"""Plan-1 Pure Behavioral Cloning (BC) pretrainer for PolyTrack PPO ActorCritic.

Clones our own autonomous elite replays (zero human replays) into an ActorCritic
checkpoint directly loadable via `python -m train.ppo --init-weights ...`, so RL
starts near ~22.4s instead of burning millions of steps climbing from 23.5s.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from env.polytrack_env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv
from train.model import ActorCritic
from train.ppo import PPOConfig, RunningMeanStd, _decode_replay_toggles, save_checkpoint

# Exact match to sim/worker_server.mjs ACTIONS (0..11):
# (up, right, down, left) -> action_id
_CTRL_TO_ACTION: dict[tuple[bool, bool, bool, bool], int] = {
    (False, False, False, False): 0,
    (True, False, False, False): 1,
    (True, False, False, True): 2,
    (True, True, False, False): 3,
    (False, False, False, True): 4,
    (False, True, False, False): 5,
    (False, False, True, False): 6,
    (False, False, True, True): 7,
    (False, True, True, False): 8,
    (True, False, True, True): 9,
    (True, True, True, False): 10,
    (True, False, True, False): 11,
}


def _channel_active(arr: list[int], frame: int) -> bool:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= frame:
            lo = mid + 1
        else:
            hi = mid
    return (lo & 1) == 1


def _action_at_frame(toggles: dict[str, list[int]], frame: int) -> int:
    up = _channel_active(toggles["up"], frame)
    right = _channel_active(toggles["right"], frame)
    down = _channel_active(toggles["down"], frame)
    left = _channel_active(toggles["left"], frame)
    # Resolve simultaneous left+right (rare) to neutral steer
    if left and right:
        left = False
        right = False
    return _CTRL_TO_ACTION[(up, right, down, left)]


def _majority_action(toggles: dict[str, list[int]], f0: int, substeps: int) -> int:
    counts = np.zeros(NUM_ACTIONS, dtype=np.int32)
    for f in range(f0, f0 + substeps):
        counts[_action_at_frame(toggles, f)] += 1
    return int(np.argmax(counts))


def collect_demonstrations(
    replay_paths: list[Path],
    substeps: int,
    start_frame: int,
    max_frames: int,
    gamma: float,
    reward_scale: float,
    time_penalty: float,
    speed_bonus: float,
    finish_time_bonus: float,
    wall_impulse_threshold: float,
    track: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Use 1ms env stepping during demo collection so 1ms-precise TAS replays finish bit-exactly,
    # then aggregate every `substeps` ms into exact (obs, majority_action, summed_reward) tuples!
    env = PolyTrackEnv(
        track_path=track if track is not None else "vendor/polytrack/0.6.3/tracks/official/summer1.track",
        substeps=1,
        max_frames=max_frames,
        time_penalty=time_penalty,
        speed_bonus=speed_bonus,
        finish_time_bonus=finish_time_bonus,
        wall_impulse_threshold=wall_impulse_threshold,
    )
    all_obs: list[np.ndarray] = []
    all_act: list[int] = []
    all_ret: list[float] = []

    try:
        for rp in replay_paths:
            toggles = _decode_replay_toggles(rp.read_text(encoding="utf-8"))
            if start_frame > 0:
                obs, _ = env.reset_with_toggles(toggles, start_frame)
                cur_f = start_frame
            else:
                obs, _ = env.reset()
                cur_f = 0

            ep_obs: list[np.ndarray] = []
            ep_act: list[int] = []
            ep_rew: list[float] = []

            done = False
            info: dict = {}
            while not done and cur_f < max_frames:
                chunk_obs = obs.copy()
                chunk_act = _majority_action(toggles, cur_f, substeps)
                chunk_rew = 0.0
                for _ in range(substeps):
                    a1 = _action_at_frame(toggles, cur_f)
                    obs, rew, term, trunc, info = env.step(a1)
                    chunk_rew += float(rew)
                    cur_f += 1
                    if term or trunc:
                        done = True
                        break
                ep_obs.append(chunk_obs)
                ep_act.append(chunk_act)
                ep_rew.append(float(np.clip(chunk_rew / reward_scale, -25.0, 25.0)))

            fin = info.get("finish_frames")
            print(
                f"  Collected {rp.name}: steps={len(ep_act)} "
                f"finished={info.get('has_finished')} "
                f"time={f'{fin/1000:.3f}s' if fin else 'DNF'} "
                f"prog={info.get('max_progress_m', 0):.1f}m"
            )

            # Compute discounted returns for critic warm-start
            rets = np.zeros(len(ep_rew), dtype=np.float32)
            running = 0.0
            for t in reversed(range(len(ep_rew))):
                running = ep_rew[t] + gamma * running
                rets[t] = running

            all_obs.extend(ep_obs)
            all_act.extend(ep_act)
            all_ret.extend(rets.tolist())
    finally:
        env.close()

    return (
        np.asarray(all_obs, dtype=np.float32),
        np.asarray(all_act, dtype=np.int64),
        np.asarray(all_ret, dtype=np.float32),
    )


def evaluate_policy(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    prefix_replay: Path | None,
    start_frame: int,
    substeps: int,
    max_frames: int,
    wall_impulse_threshold: float,
    out_dir: Path,
    track: str | None = None,
) -> int | None:
    env = PolyTrackEnv(
        track_path=track if track is not None else "vendor/polytrack/0.6.3/tracks/official/summer1.track",
        substeps=substeps,
        max_frames=max_frames,
        wall_impulse_threshold=wall_impulse_threshold,
    )
    prefix_toggles = (
        _decode_replay_toggles(prefix_replay.read_text(encoding="utf-8"))
        if (prefix_replay and start_frame > 0)
        else None
    )
    best_ff: int | None = None
    model.eval()
    try:
        for temp in [0.0, 0.25, 0.45]:
            trials = 1 if temp == 0.0 else 4
            for tr in range(trials):
                if prefix_toggles is not None:
                    obs, _ = env.reset_with_toggles(prefix_toggles, start_frame)
                else:
                    obs, _ = env.reset()
                done = False
                info: dict = {}
                while not done:
                    n_obs = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        logits = model.actor(n_obs)
                        if temp <= 0.0:
                            act = int(torch.argmax(logits, dim=-1).item())
                        else:
                            probs = torch.softmax(logits / temp, dim=-1)
                            act = int(torch.multinomial(probs, 1).item())
                    obs, _, term, trunc, info = env.step(act)
                    done = term or trunc
                ff = info.get("finish_frames")
                fin = bool(info.get("has_finished"))
                print(
                    f"  Eval temp={temp:.2f} #{tr+1}: finished={fin} "
                    f"time={f'{ff/1000:.3f}s' if ff else 'DNF'} "
                    f"prog={info.get('max_progress_m', 0):.1f}m cp={info.get('checkpoint', 0)}"
                )
                if fin and ff is not None and (best_ff is None or int(ff) < best_ff):
                    best_ff = int(ff)
                    rep_str = env.export_replay()
                    if rep_str:
                        (out_dir / f"bc_eval_{best_ff/1000:.3f}s.replay").write_text(rep_str, encoding="utf-8")
    finally:
        env.close()
    return best_ff


def main() -> None:
    p = argparse.ArgumentParser(description="Plan-1 Pure BC Pretrainer for PolyTrack PPO")
    p.add_argument("--replays", nargs="+", required=True, help="Autonomous elite .replay paths to clone")
    p.add_argument("--track", type=str, default="vendor/polytrack/0.6.3/tracks/official/summer1.track")
    p.add_argument("--out-dir", type=str, default="runs/local_bc_warmstart")
    p.add_argument("--substeps", type=int, default=10)
    p.add_argument("--start-frame", type=int, default=9700)
    p.add_argument("--max-frames", type=int, default=25000)
    p.add_argument("--hidden-dim", type=int, default=384)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--obs-noise", type=float, default=0.03)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--gamma", type=float, default=0.996)
    p.add_argument("--reward-scale", type=float, default=15.0)
    p.add_argument("--time-penalty", type=float, default=18.0)
    p.add_argument("--speed-bonus", type=float, default=4.0)
    p.add_argument("--finish-time-bonus", type=float, default=320.0)
    p.add_argument("--wall-impulse-threshold", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_paths = [Path(r) for r in args.replays]

    print(f"Collecting autonomous demonstrations ({len(replay_paths)} replays, substeps={args.substeps}, start={args.start_frame}ms)...")
    obs_arr, act_arr, ret_arr = collect_demonstrations(
        replay_paths=replay_paths,
        substeps=args.substeps,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        gamma=args.gamma,
        reward_scale=args.reward_scale,
        time_penalty=args.time_penalty,
        speed_bonus=args.speed_bonus,
        finish_time_bonus=args.finish_time_bonus,
        wall_impulse_threshold=args.wall_impulse_threshold,
        track=args.track,
    )
    print(f"Dataset size: {len(obs_arr)} transitions | unique actions: {np.unique(act_arr).tolist()}")

    obs_rms = RunningMeanStd(shape=(OBS_DIM,))
    obs_rms.update(obs_arr)
    ret_rms = RunningMeanStd(shape=())
    ret_rms.update(ret_arr)

    norm_obs = obs_rms.normalize(obs_arr).astype(np.float32)
    x_t = torch.from_numpy(norm_obs)
    y_t = torch.from_numpy(act_arr)
    v_t = torch.from_numpy(ret_arr)

    model = ActorCritic(
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=args.hidden_dim,
        use_layer_norm=True,
        activation="silu",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)

    n = len(obs_arr)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot_pi, tot_v, correct = 0.0, 0.0, 0
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size]
            bx = x_t[idx]
            if args.obs_noise > 0:
                bx = bx + torch.randn_like(bx) * args.obs_noise
            by = y_t[idx]
            bv = v_t[idx]

            logits = model.actor(bx)
            vals = model.critic(bx).squeeze(-1)
            loss_pi = F.cross_entropy(logits, by, label_smoothing=args.label_smoothing)
            loss_v = F.mse_loss(vals, bv)
            loss = loss_pi + 0.05 * loss_v

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_pi += float(loss_pi.item()) * len(idx)
            tot_v += float(loss_v.item()) * len(idx)
            correct += int((logits.argmax(dim=-1) == by).sum().item())
        scheduler.step()
        if ep % 40 == 0 or ep == args.epochs:
            print(
                f"[BC ep {ep:3d}/{args.epochs}] pi_loss={tot_pi/n:.4f} v_loss={tot_v/n:.4f} acc={100.0*correct/n:.1f}%"
            )

    print("Evaluating BC-pretrained policy in live PolyTrackEnv...")
    best_ff = evaluate_policy(
        model=model,
        obs_rms=obs_rms,
        prefix_replay=replay_paths[0],
        start_frame=args.start_frame,
        substeps=args.substeps,
        max_frames=args.max_frames,
        wall_impulse_threshold=args.wall_impulse_threshold,
        out_dir=out_dir,
        track=args.track,
    )

    cfg = PPOConfig(
        track=args.track,
        run_dir=str(out_dir),
        hidden_dim=args.hidden_dim,
        use_layer_norm=True,
        activation="silu",
        substeps=args.substeps,
        max_frames=args.max_frames,
        gamma=args.gamma,
        reward_scale=args.reward_scale,
        time_penalty=args.time_penalty,
        speed_bonus=args.speed_bonus,
        finish_time_bonus=args.finish_time_bonus,
        wall_impulse_threshold=args.wall_impulse_threshold,
    )
    ckpt_path = out_dir / "bc_model.pt"
    save_checkpoint(ckpt_path, model, optimizer, obs_rms, ret_rms, 0, best_ff, 1306.0, cfg)
    print(f"Saved BC checkpoint to {ckpt_path} (eval best: {f'{best_ff/1000:.3f}s' if best_ff else 'DNF'})")


if __name__ == "__main__":
    main()

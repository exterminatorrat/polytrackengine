from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import NUM_ACTIONS, OBS_DIM, PolyTrackVecEnv
from train.model import ActorCritic, RunningMeanStd

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"


@dataclass
class PPOConfig:
    track: str = str(_DEFAULT_TRACK)
    run_dir: str = "runs/summer1_ppo"
    num_envs: int = 8
    substeps: int = 50
    max_frames: int = 60000
    total_steps: int = 500_000
    rollout_steps: int = 256
    update_epochs: int = 8
    num_minibatches: int = 8
    hidden_dim: int = 256
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.02
    ent_coef_end: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42
    device: str = "cpu"
    resume: str | None = None
    save_every: int = 10
    wall_impulse_threshold: float | None = 500.0


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device_str)


def anneal_ent_coef(ent_start: float, ent_end: float, update: int, num_updates: int) -> float:
    """Linearly anneal entropy coefficient from ent_start (update 1) to ent_end (last update)."""
    if num_updates <= 1:
        return ent_start
    t = min(1.0, max(0.0, (update - 1) / (num_updates - 1)))
    return ent_start + (ent_end - ent_start) * t


def save_checkpoint(
    path: Path,
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    obs_rms: RunningMeanStd,
    global_step: int,
    best_finish_frames: int | None,
    best_progress_m: float,
    cfg: PPOConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "global_step": global_step,
            "best_finish_frames": best_finish_frames,
            "best_progress_m": best_progress_m,
            "config": asdict(cfg),
        },
        path,
    )


def train_ppo(cfg: PPOConfig) -> dict[str, object]:
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = _resolve_device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(2)

    run_dir = Path(cfg.run_dir)
    replay_dir = run_dir / "replays"
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    obs_rms = RunningMeanStd((OBS_DIM,))

    global_step = 0
    best_finish_frames: int | None = None
    best_progress_m = 0.0

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        obs_rms.load_state_dict(ckpt["obs_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_finish_frames = ckpt.get("best_finish_frames", None)
        best_progress_m = float(ckpt.get("best_progress_m", 0.0))
        print(
            f"Resumed from {cfg.resume} @ step={global_step:,}, "
            f"best_progress={best_progress_m:.1f}m, best_finish={best_finish_frames}"
        )

    vec = PolyTrackVecEnv(
        num_envs=cfg.num_envs,
        track_path=cfg.track,
        substeps=cfg.substeps,
        max_frames=cfg.max_frames,
        capture_finish_replay=True,
        wall_impulse_threshold=cfg.wall_impulse_threshold,
    )

    batch_size = cfg.num_envs * cfg.rollout_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = max(1, (cfg.total_steps - global_step + batch_size - 1) // batch_size)

    obs_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, OBS_DIM), device=device)
    act_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    done_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)

    raw_obs = vec.reset()
    obs_rms.update(raw_obs)
    next_obs = torch.as_tensor(obs_rms.normalize(raw_obs), device=device)
    next_done = torch.zeros(cfg.num_envs, device=device)

    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    total_finishes = 0
    saved_best_progress_m = best_progress_m
    t_start = time.perf_counter()

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(cfg.lr * frac, 1e-5)
            cur_ent_coef = anneal_ent_coef(cfg.ent_coef, cfg.ent_coef_end, update, num_updates)

            recent_ep_returns: list[float] = []
            recent_max_prog: list[float] = []
            recent_cps: list[int] = []
            update_finishes = 0

            for step in range(cfg.rollout_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = model.get_action_and_value(next_obs)
                    val_buf[step] = value
                act_buf[step] = action
                logp_buf[step] = logprob

                raw_obs, rewards, terms, truncs, infos = vec.step(action.cpu().numpy())
                obs_rms.update(raw_obs)
                rew_buf[step] = torch.as_tensor(rewards, device=device)
                dones = np.logical_or(terms, truncs)
                next_done = torch.as_tensor(dones.astype(np.float32), device=device)
                next_obs = torch.as_tensor(obs_rms.normalize(raw_obs), device=device)

                ep_returns += rewards
                for i in range(cfg.num_envs):
                    info = infos[i]
                    prog = float(info["max_progress_m"])
                    best_progress_m = max(best_progress_m, prog)
                    if dones[i]:
                        recent_ep_returns.append(float(ep_returns[i]))
                        recent_max_prog.append(prog)
                        recent_cps.append(int(info["checkpoint"]))
                        ep_returns[i] = 0.0

                        if info["has_finished"] and info["finish_frames"] is not None:
                            update_finishes += 1
                            total_finishes += 1
                            ff = int(info["finish_frames"])
                            if best_finish_frames is None or ff < best_finish_frames:
                                best_finish_frames = ff
                                replay_str = info.get("replay", "")
                                if replay_str:
                                    rpath = replay_dir / f"pb_{ff / 1000:.3f}s_step{global_step}.replay"
                                    rpath.write_text(replay_str, encoding="utf-8")
                                save_checkpoint(
                                    run_dir / "best_model.pt",
                                    model,
                                    optimizer,
                                    obs_rms,
                                    global_step,
                                    best_finish_frames,
                                    best_progress_m,
                                    cfg,
                                )
                                print(
                                    f"  ★ NEW PB FINISH: {ff / 1000:.3f}s @ step {global_step:,} "
                                    f"(saved replay + best_model.pt)"
                                )

            # GAE advantage estimation
            with torch.no_grad():
                next_value = model.get_value(next_obs)
                advantages = torch.zeros_like(rew_buf)
                lastgaelam = torch.zeros(cfg.num_envs, device=device)
                for t in reversed(range(cfg.rollout_steps)):
                    if t == cfg.rollout_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - done_buf[t + 1]
                        nextvalues = val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * nextvalues * nextnonterminal - val_buf[t]
                    lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + val_buf

            b_obs = obs_buf.reshape((-1, OBS_DIM))
            b_logp = logp_buf.reshape(-1)
            b_act = act_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)

            b_inds = np.arange(batch_size)
            last_entropy = 0.0
            last_kl = 0.0
            last_vloss = 0.0

            for _ in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, newlogp, entropy, newvalue = model.get_action_and_value(
                        b_obs[mb_inds], b_act[mb_inds]
                    )
                    logratio = newlogp - b_logp[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        last_kl = float(((ratio - 1.0) - logratio).mean().item())

                    mb_adv = b_adv[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((newvalue - b_ret[mb_inds]) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss - cur_ent_coef * ent_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    last_entropy = float(ent_loss.item())
                    last_vloss = float(v_loss.item())

            elapsed = time.perf_counter() - t_start
            sps = global_step / max(elapsed, 1e-6)
            mean_ret = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
            mean_prog = float(np.mean(recent_max_prog)) if recent_max_prog else 0.0
            max_cp = max(recent_cps) if recent_cps else 0

            record = {
                "update": update,
                "step": global_step,
                "sps": round(sps, 1),
                "mean_ep_return": round(mean_ret, 2),
                "mean_max_prog_m": round(mean_prog, 1),
                "best_progress_m": round(best_progress_m, 1),
                "max_cp": max_cp,
                "update_finishes": update_finishes,
                "total_finishes": total_finishes,
                "best_finish_s": None if best_finish_frames is None else round(best_finish_frames / 1000, 3),
                "entropy": round(last_entropy, 3),
                "kl": round(last_kl, 4),
                "vloss": round(last_vloss, 3),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            if update == 1 or update % 5 == 0 or update == num_updates:
                pb_str = f"{best_finish_frames / 1000:.3f}s" if best_finish_frames is not None else "--"
                print(
                    f"[upd {update:4d}/{num_updates}] step={global_step:7,d} | sps={sps:6.0f} | "
                    f"ret={mean_ret:7.1f} | prog={mean_prog:6.1f}m (best {best_progress_m:6.1f}m) | "
                    f"cp={max_cp} | fin={total_finishes} (PB {pb_str}) | ent={last_entropy:.2f}"
                )

            if best_finish_frames is None and best_progress_m > saved_best_progress_m:
                saved_best_progress_m = best_progress_m
                save_checkpoint(
                    run_dir / "best_model.pt",
                    model,
                    optimizer,
                    obs_rms,
                    global_step,
                    best_finish_frames,
                    best_progress_m,
                    cfg,
                )

            if update % cfg.save_every == 0 or update == num_updates:
                save_checkpoint(
                    run_dir / "latest_model.pt",
                    model,
                    optimizer,
                    obs_rms,
                    global_step,
                    best_finish_frames,
                    best_progress_m,
                    cfg,
                )

        return {
            "global_step": global_step,
            "best_progress_m": best_progress_m,
            "best_finish_frames": best_finish_frames,
            "total_finishes": total_finishes,
        }
    finally:
        vec.close()


def parse_args() -> PPOConfig:
    p = argparse.ArgumentParser(description="Train a PPO agent on PolyTrack")
    p.add_argument("--track", default=str(_DEFAULT_TRACK))
    p.add_argument("--run-dir", default="runs/summer1_ppo")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--substeps", type=int, default=50)
    p.add_argument("--max-frames", type=int, default=60000)
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--update-epochs", type=int, default=8)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--ent-coef-end", type=float, default=0.002)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "auto"])
    p.add_argument("--resume", default=None)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--wall-impulse-threshold", type=float, default=500.0)
    args = p.parse_args()
    return PPOConfig(**vars(args))


if __name__ == "__main__":
    train_ppo(parse_args())

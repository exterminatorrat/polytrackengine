from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv, PolyTrackVecEnv
from train.model import RunningMeanStd
from train.ppo import _decode_replay_toggles

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACK = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"


@dataclass
class IQNConfig:
    track: str = str(_DEFAULT_TRACK)
    run_dir: str = "runs/summer1_iqn"
    num_envs: int = 16
    substeps: int = 50
    max_frames: int = 60000
    total_steps: int = 500_000
    hidden_dim: int = 256
    num_cosines: int = 64
    num_quantiles: int = 32
    num_target_quantiles: int = 32
    num_eval_quantiles: int = 32
    risk_tau_min: float = 0.5
    risk_tau_max: float = 1.0
    n_step: int = 5
    gamma: float = 0.995
    kappa: float = 1.0
    lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 200_000
    learning_starts: int = 2000
    gradient_steps: int = 1
    tau_polyak: float = 0.005
    max_grad_norm: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 100_000
    seed: int = 42
    device: str = "cpu"
    resume: str | None = None
    log_interval: int = 2000
    save_every: int = 10_000
    wall_impulse_threshold: float | None = 20.0
    time_penalty: float = 1.0
    finish_time_bonus: float = 10.0
    speed_bonus: float = 0.0
    reward_scale: float = 0.05
    prefix_prob: float = 0.5
    prefix_prob_end: float = 0.1
    prefix_replay: str | None = None
    prefix_until_frame: int = 0
    seed_replays: str | None = None
    seed_copies: int = 20
    warmstart_steps: int = 1000
    warmstart_margin: float = 0.8


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device_str)


class IQNNetwork(nn.Module):
    """Implicit Quantile Network with cosine quantile embeddings and dueling head."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 256,
        num_cosines: int = 64,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_cosines = num_cosines

        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.quantile_embed = nn.Sequential(
            nn.Linear(num_cosines, hidden_dim),
            nn.SiLU(),
        )
        self.val_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.register_buffer(
            "pis",
            torch.arange(1, num_cosines + 1, dtype=torch.float32).view(1, 1, num_cosines)
            * math.pi,
            persistent=False,
        )

    def forward(
        self,
        obs: torch.Tensor,
        tau: torch.Tensor | None = None,
        num_quantiles: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        if tau is None:
            tau = torch.rand(batch_size, num_quantiles, device=obs.device, dtype=obs.dtype)
        state_emb = self.state_encoder(obs)  # [B, H]
        cos_in = torch.cos(tau.unsqueeze(-1) * self.pis)  # [B, N_tau, num_cosines]
        tau_emb = self.quantile_embed(cos_in)  # [B, N_tau, H]
        merged = state_emb.unsqueeze(1) * tau_emb  # [B, N_tau, H]

        val = self.val_head(merged)  # [B, N_tau, 1]
        adv = self.adv_head(merged)  # [B, N_tau, A]
        quantiles = val + (adv - adv.mean(dim=-1, keepdim=True))
        return quantiles, tau

    def q_values(
        self,
        obs: torch.Tensor,
        num_quantiles: int = 32,
        tau_min: float = 0.0,
        tau_max: float = 1.0,
    ) -> torch.Tensor:
        batch_size = obs.shape[0]
        tau = tau_min + (tau_max - tau_min) * torch.rand(
            batch_size, num_quantiles, device=obs.device, dtype=obs.dtype
        )
        quantiles, _ = self.forward(obs, tau=tau)
        return quantiles.mean(dim=1)

    def select_action(
        self,
        obs: torch.Tensor,
        num_quantiles: int = 32,
        tau_min: float = 0.5,
        tau_max: float = 1.0,
    ) -> torch.Tensor:
        q = self.q_values(obs, num_quantiles=num_quantiles, tau_min=tau_min, tau_max=tau_max)
        return torch.argmax(q, dim=-1)


def quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    tau: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Compute Quantile Huber Loss (Dabney et al. 2018).

    pred_quantiles: [B, N]
    target_quantiles: [B, N_target]
    tau: [B, N]
    """
    td_error = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)  # [B, N, N_target]
    abs_u = td_error.abs()
    huber = torch.where(
        abs_u <= kappa,
        0.5 * td_error.pow(2),
        kappa * (abs_u - 0.5 * kappa),
    )
    if kappa != 1.0:
        huber = huber / kappa
    weight = torch.abs(tau.unsqueeze(-1) - (td_error.detach() < 0).to(td_error.dtype))
    return (weight * huber).mean(dim=2).sum(dim=1).mean()


class ReplayBuffer:
    """Fast numpy ring-buffer with per-env n-step return accumulation."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        num_envs: int,
        n_step: int = 5,
        gamma: float = 0.995,
    ):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.num_envs = int(num_envs)
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)

        self.obs = np.empty((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.empty((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.dones = np.empty(self.capacity, dtype=np.float32)
        self.gammas = np.empty(self.capacity, dtype=np.float32)

        self._ptr = 0
        self._size = 0
        self._env_queues: list[deque[tuple[np.ndarray, int, float, np.ndarray, bool]]] = [
            deque() for _ in range(self.num_envs)
        ]

    def __len__(self) -> int:
        return self._size

    def _insert(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gamma_n: float,
    ) -> None:
        idx = self._ptr
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = 1.0 if done else 0.0
        self.gammas[idx] = gamma_n
        self._ptr = (idx + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def _emit_nstep(self, queue: deque[tuple[np.ndarray, int, float, np.ndarray, bool]]) -> None:
        ret = 0.0
        gamma_pow = 1.0
        last_next_obs = queue[0][3]
        last_done = False
        for _, _, r, nxt, d in queue:
            ret += gamma_pow * float(r)
            gamma_pow *= self.gamma
            last_next_obs = nxt
            last_done = bool(d)
            if last_done:
                break
        obs_0, act_0, _, _, _ = queue[0]
        self._insert(obs_0, act_0, ret, last_next_obs, last_done, gamma_pow)
        queue.popleft()

    def add_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        for i in range(self.num_envs):
            q = self._env_queues[i]
            q.append(
                (
                    obs[i].copy(),
                    int(actions[i]),
                    float(rewards[i]),
                    next_obs[i].copy(),
                    bool(dones[i]),
                )
            )
            if bool(dones[i]):
                while q:
                    self._emit_nstep(q)
            elif len(q) == self.n_step:
                self._emit_nstep(q)

    def add_episode(
        self, transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool]]
    ) -> None:
        q: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque()
        for obs, act, rew, next_obs, done in transitions:
            q.append((obs.copy(), int(act), float(rew), next_obs.copy(), bool(done)))
            if bool(done):
                while q:
                    self._emit_nstep(q)
            elif len(q) == self.n_step:
                self._emit_nstep(q)
        while q:
            self._emit_nstep(q)

    def sample(
        self, batch_size: int, obs_rms: RunningMeanStd, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inds = np.random.randint(0, self._size, size=batch_size)
        obs_b = torch.as_tensor(obs_rms.normalize(self.obs[inds]), device=device)
        next_obs_b = torch.as_tensor(obs_rms.normalize(self.next_obs[inds]), device=device)
        act_b = torch.as_tensor(self.actions[inds], dtype=torch.long, device=device)
        rew_b = torch.as_tensor(self.rewards[inds], dtype=torch.float32, device=device)
        done_b = torch.as_tensor(self.dones[inds], dtype=torch.float32, device=device)
        gamma_b = torch.as_tensor(self.gammas[inds], dtype=torch.float32, device=device)
        return obs_b, act_b, rew_b, next_obs_b, done_b, gamma_b


def save_iqn_checkpoint(
    path: Path,
    online_net: IQNNetwork,
    target_net: IQNNetwork,
    optimizer: torch.optim.Optimizer,
    obs_rms: RunningMeanStd,
    global_step: int,
    best_finish_frames: int | None,
    best_progress_m: float,
    cfg: IQNConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algo": "iqn",
            "model_state_dict": online_net.state_dict(),
            "target_state_dict": target_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "global_step": global_step,
            "best_finish_frames": best_finish_frames,
            "best_progress_m": best_progress_m,
            "config": asdict(cfg),
        },
        path,
    )


def _linear_epsilon(eps_start: float, eps_end: float, step: int, decay_steps: int) -> float:
    if decay_steps <= 0:
        return eps_end
    frac = min(1.0, max(0.0, step / float(decay_steps)))
    return eps_start + (eps_end - eps_start) * frac


def train_iqn(cfg: IQNConfig) -> dict[str, object]:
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

    online_net = IQNNetwork(
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=cfg.hidden_dim,
        num_cosines=cfg.num_cosines,
    ).to(device)
    target_net = IQNNetwork(
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=cfg.hidden_dim,
        num_cosines=cfg.num_cosines,
    ).to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(online_net.parameters(), lr=cfg.lr)
    obs_rms = RunningMeanStd((OBS_DIM,))
    replay_buffer = ReplayBuffer(
        capacity=cfg.buffer_size,
        obs_dim=OBS_DIM,
        num_envs=cfg.num_envs,
        n_step=cfg.n_step,
        gamma=cfg.gamma,
    )

    global_step = 0
    best_finish_frames: int | None = None
    best_progress_m = 0.0

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        online_net.load_state_dict(ckpt["model_state_dict"])
        if "target_state_dict" in ckpt:
            target_net.load_state_dict(ckpt["target_state_dict"])
        else:
            target_net.load_state_dict(online_net.state_dict())
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        obs_rms.load_state_dict(ckpt["obs_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_finish_frames = ckpt.get("best_finish_frames", None)
        best_progress_m = float(ckpt.get("best_progress_m", 0.0))
        print(
            f"Resumed IQN from {cfg.resume} @ step={global_step:,}, "
            f"best_progress={best_progress_m:.1f}m, best_finish={best_finish_frames}"
        )

    fixed_prefix: tuple[dict[str, list[int]], int] | None = None
    if cfg.prefix_replay and cfg.prefix_until_frame > 0:
        r_str = Path(cfg.prefix_replay).read_text(encoding="utf-8").strip()
        fixed_prefix = (_decode_replay_toggles(r_str), int(cfg.prefix_until_frame))
        print(
            f"Fixed 1ms TAS prefix loaded for IQN: {cfg.prefix_replay} "
            f"(frames 0..{cfg.prefix_until_frame}ms)"
        )

    vec = PolyTrackVecEnv(
        num_envs=cfg.num_envs,
        track_path=cfg.track,
        substeps=cfg.substeps,
        max_frames=cfg.max_frames,
        capture_finish_replay=True,
        wall_impulse_threshold=cfg.wall_impulse_threshold,
        time_penalty=cfg.time_penalty,
        finish_time_bonus=cfg.finish_time_bonus,
        speed_bonus=cfg.speed_bonus,
        fixed_prefix_toggles=fixed_prefix,
    )

    raw_obs = vec.reset()
    obs_rms.update(raw_obs)

    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    env_actions: list[list[int]] = [[] for _ in range(cfg.num_envs)]
    best_full_actions: list[int] = []
    best_full_progress_m = best_progress_m

    if cfg.seed_replays and not cfg.resume:
        from train.bc_pretrain import _action_at_frame, _majority_action

        seed_paths = [Path(s.strip()) for s in cfg.seed_replays.split(",") if s.strip()]
        seed_env = PolyTrackEnv(
            track_path=cfg.track,
            substeps=1,
            max_frames=cfg.max_frames,
            wall_impulse_threshold=cfg.wall_impulse_threshold,
            time_penalty=cfg.time_penalty,
            finish_time_bonus=cfg.finish_time_bonus,
            speed_bonus=cfg.speed_bonus,
        )
        try:
            total_seed_trans = 0
            for sp in seed_paths:
                toggles = _decode_replay_toggles(sp.read_text(encoding="utf-8").strip())
                obs_cur, _ = seed_env.reset()
                if cfg.prefix_until_frame > 0:
                    for f in range(cfg.prefix_until_frame):
                        obs_cur, _, term, trunc, _ = seed_env.step(_action_at_frame(toggles, f))
                        if term or trunc:
                            break
                ep_trans: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []
                ep_acts: list[int] = []
                f_cur = max(0, int(cfg.prefix_until_frame))
                fin_frames = None
                while f_cur < cfg.max_frames:
                    start_obs = obs_cur.copy()
                    maj_act = _majority_action(toggles, f_cur, cfg.substeps)
                    rew_sum = 0.0
                    done_step = False
                    for _ in range(cfg.substeps):
                        a1 = _action_at_frame(toggles, f_cur)
                        obs_cur, r1, term, trunc, info1 = seed_env.step(a1)
                        rew_sum += float(r1)
                        f_cur += 1
                        if term or trunc:
                            done_step = True
                            if info1.get("has_finished"):
                                fin_frames = info1.get("finish_frames")
                            break
                    ep_trans.append(
                        (start_obs, maj_act, rew_sum * cfg.reward_scale, obs_cur.copy(), done_step)
                    )
                    ep_acts.append(maj_act)
                    if done_step:
                        break
                if ep_trans:
                    obs_arr = np.stack([t[0] for t in ep_trans], axis=0)
                    obs_rms.update(obs_arr)
                    for _ in range(max(1, int(cfg.seed_copies))):
                        replay_buffer.add_episode(ep_trans)
                    total_seed_trans += len(ep_trans) * max(1, int(cfg.seed_copies))
                    if not best_full_actions:
                        best_full_actions = ep_acts
                    fin_str = f"{fin_frames / 1000:.3f}s" if fin_frames else "DNF"
                    print(
                        f"  Seeded IQN buffer from {sp.name}: {len(ep_trans)} steps "
                        f"({fin_str}) x {cfg.seed_copies} copies"
                    )
        finally:
            seed_env.close()

        if cfg.warmstart_steps > 0 and len(replay_buffer) >= cfg.batch_size:
            ws_losses: list[float] = []
            for ws in range(cfg.warmstart_steps):
                obs_b, act_b, rew_b, next_obs_b, done_b, gamma_b = replay_buffer.sample(
                    cfg.batch_size, obs_rms, device
                )
                with torch.no_grad():
                    next_q_online = online_net.q_values(
                        next_obs_b,
                        num_quantiles=cfg.num_eval_quantiles,
                        tau_min=cfg.risk_tau_min,
                        tau_max=cfg.risk_tau_max,
                    )
                    next_actions = next_q_online.argmax(dim=-1)
                    target_q, _ = target_net(
                        next_obs_b, num_quantiles=cfg.num_target_quantiles
                    )
                    target_z = target_q.gather(
                        2,
                        next_actions.view(cfg.batch_size, 1, 1).expand(
                            cfg.batch_size, cfg.num_target_quantiles, 1
                        ),
                    ).squeeze(2)
                    targets = rew_b.unsqueeze(1) + (
                        1.0 - done_b.unsqueeze(1)
                    ) * gamma_b.unsqueeze(1) * target_z

                pred_all, tau = online_net(obs_b, num_quantiles=cfg.num_quantiles)
                pred_z = pred_all.gather(
                    2,
                    act_b.view(cfg.batch_size, 1, 1).expand(
                        cfg.batch_size, cfg.num_quantiles, 1
                    ),
                ).squeeze(2)
                td_loss = quantile_huber_loss(pred_z, targets, tau, kappa=cfg.kappa)

                # DQfD large-margin supervised loss so greedy policy immediately finishes
                q_mean = pred_all.mean(dim=1)  # [B, A]
                margin = torch.full_like(q_mean, cfg.warmstart_margin)
                margin.scatter_(1, act_b.unsqueeze(1), 0.0)
                q_demo = q_mean.gather(1, act_b.unsqueeze(1)).squeeze(1)
                margin_loss = ((q_mean + margin).max(dim=1).values - q_demo).mean()

                loss = td_loss + margin_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online_net.parameters(), cfg.max_grad_norm)
                optimizer.step()
                ws_losses.append(float(loss.item()))

                if (ws + 1) % 20 == 0:
                    with torch.no_grad():
                        for p, tp in zip(online_net.parameters(), target_net.parameters()):
                            tp.data.mul_(0.95).add_(p.data, alpha=0.05)

            target_net.load_state_dict(online_net.state_dict())
            print(
                f"  IQN warmstart done ({cfg.warmstart_steps} steps, "
                f"buf={len(replay_buffer):,}, final_loss={np.mean(ws_losses[-50:]):.4f})"
            )
    total_finishes = 0
    prefix_finishes = 0
    saved_best_progress_m = best_progress_m
    recent_ep_returns: list[float] = []
    recent_max_prog: list[float] = []
    recent_cps: list[int] = []
    recent_losses: list[float] = []
    interval_finishes = 0

    next_log_step = global_step + cfg.log_interval
    next_save_step = global_step + cfg.save_every
    t_start = time.perf_counter()

    def _sample_prefix(_env_idx: int) -> list[int] | None:
        if len(best_full_actions) < 10:
            return None
        if total_finishes >= 10:
            cur_prob = cfg.prefix_prob_end
        else:
            cur_prob = cfg.prefix_prob - (cfg.prefix_prob - cfg.prefix_prob_end) * (
                total_finishes / 10.0
            )
        if np.random.random() >= cur_prob:
            return None
        lo = max(1, int(0.20 * len(best_full_actions)))
        hi = max(lo, int(0.85 * len(best_full_actions)))
        k = int(np.random.randint(lo, hi + 1))
        return best_full_actions[:k]

    try:
        while global_step < cfg.total_steps:
            eps = _linear_epsilon(cfg.eps_start, cfg.eps_end, global_step, cfg.eps_decay_steps)
            if global_step < cfg.learning_starts and len(replay_buffer) < cfg.batch_size:
                act_np = np.random.randint(0, NUM_ACTIONS, size=cfg.num_envs, dtype=np.int64)
            else:
                norm_obs = torch.as_tensor(obs_rms.normalize(raw_obs), device=device)
                with torch.no_grad():
                    act_t = online_net.select_action(
                        norm_obs,
                        num_quantiles=cfg.num_eval_quantiles,
                        tau_min=cfg.risk_tau_min,
                        tau_max=cfg.risk_tau_max,
                    )
                act_np = act_t.cpu().numpy()
                rand_mask = np.random.random(cfg.num_envs) < eps
                if np.any(rand_mask):
                    act_np[rand_mask] = np.random.randint(
                        0, NUM_ACTIONS, size=int(np.sum(rand_mask)), dtype=np.int64
                    )

            for i in range(cfg.num_envs):
                if not vec.is_prefix[i]:
                    env_actions[i].append(int(act_np[i]))

            next_raw_obs, rewards, terms, truncs, infos = vec.step(
                act_np, prefix_sampler=_sample_prefix
            )
            obs_rms.update(next_raw_obs)
            dones = np.logical_or(terms, truncs)
            replay_buffer.add_batch(
                raw_obs, act_np, rewards * cfg.reward_scale, next_raw_obs, dones
            )

            raw_obs = next_raw_obs
            global_step += cfg.num_envs
            ep_returns += rewards

            for i in range(cfg.num_envs):
                info = infos[i]
                is_pref = bool(info.get("is_prefix", False))
                prog = float(info["max_progress_m"])
                if not is_pref:
                    best_progress_m = max(best_progress_m, prog)
                if dones[i]:
                    recent_ep_returns.append(float(ep_returns[i]))
                    recent_max_prog.append(prog)
                    recent_cps.append(int(info["checkpoint"]))
                    ep_returns[i] = 0.0

                    if not is_pref:
                        if prog > best_full_progress_m:
                            best_full_progress_m = prog
                            best_full_actions = list(env_actions[i])

                        if info["has_finished"] and info["finish_frames"] is not None:
                            interval_finishes += 1
                            total_finishes += 1
                            ff = int(info["finish_frames"])
                            if best_finish_frames is None or ff < best_finish_frames:
                                best_finish_frames = ff
                                best_full_actions = list(env_actions[i])
                                replay_str = info.get("replay", "")
                                if replay_str:
                                    rpath = (
                                        replay_dir / f"pb_{ff / 1000:.3f}s_step{global_step}.replay"
                                    )
                                    rpath.write_text(replay_str, encoding="utf-8")
                                save_iqn_checkpoint(
                                    run_dir / "best_model.pt",
                                    online_net,
                                    target_net,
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
                    elif info["has_finished"]:
                        prefix_finishes += 1

                    env_actions[i] = []

            if global_step >= cfg.learning_starts and len(replay_buffer) >= cfg.batch_size:
                for _ in range(cfg.gradient_steps):
                    obs_b, act_b, rew_b, next_obs_b, done_b, gamma_b = replay_buffer.sample(
                        cfg.batch_size, obs_rms, device
                    )
                    with torch.no_grad():
                        next_q_online = online_net.q_values(
                            next_obs_b,
                            num_quantiles=cfg.num_eval_quantiles,
                            tau_min=cfg.risk_tau_min,
                            tau_max=cfg.risk_tau_max,
                        )
                        next_actions = next_q_online.argmax(dim=-1)
                        target_q, _ = target_net(
                            next_obs_b, num_quantiles=cfg.num_target_quantiles
                        )
                        target_z = target_q.gather(
                            2,
                            next_actions.view(cfg.batch_size, 1, 1).expand(
                                cfg.batch_size, cfg.num_target_quantiles, 1
                            ),
                        ).squeeze(2)
                        targets = rew_b.unsqueeze(1) + (
                            1.0 - done_b.unsqueeze(1)
                        ) * gamma_b.unsqueeze(1) * target_z

                    pred_all, tau = online_net(obs_b, num_quantiles=cfg.num_quantiles)
                    pred_z = pred_all.gather(
                        2,
                        act_b.view(cfg.batch_size, 1, 1).expand(
                            cfg.batch_size, cfg.num_quantiles, 1
                        ),
                    ).squeeze(2)

                    loss = quantile_huber_loss(pred_z, targets, tau, kappa=cfg.kappa)
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(online_net.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    for p, tp in zip(online_net.parameters(), target_net.parameters()):
                        tp.data.lerp_(p.data, cfg.tau_polyak)

                    recent_losses.append(float(loss.item()))

            if best_finish_frames is None and best_progress_m > saved_best_progress_m:
                saved_best_progress_m = best_progress_m
                save_iqn_checkpoint(
                    run_dir / "best_model.pt",
                    online_net,
                    target_net,
                    optimizer,
                    obs_rms,
                    global_step,
                    best_finish_frames,
                    best_progress_m,
                    cfg,
                )

            if global_step >= next_log_step or global_step >= cfg.total_steps:
                elapsed = time.perf_counter() - t_start
                sps = global_step / max(elapsed, 1e-6)
                mean_ret = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
                mean_prog = float(np.mean(recent_max_prog)) if recent_max_prog else 0.0
                max_cp = max(recent_cps) if recent_cps else 0
                mean_loss = float(np.mean(recent_losses)) if recent_losses else 0.0

                record = {
                    "step": global_step,
                    "sps": round(sps, 1),
                    "eps": round(eps, 4),
                    "loss": round(mean_loss, 4),
                    "mean_ep_return": round(mean_ret, 2),
                    "mean_max_prog_m": round(mean_prog, 1),
                    "best_progress_m": round(best_progress_m, 1),
                    "max_cp": max_cp,
                    "interval_finishes": interval_finishes,
                    "total_finishes": total_finishes,
                    "prefix_finishes": prefix_finishes,
                    "best_finish_s": (
                        None if best_finish_frames is None else round(best_finish_frames / 1000, 3)
                    ),
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                pb_str = (
                    f"{best_finish_frames / 1000:.3f}s" if best_finish_frames is not None else "--"
                )
                print(
                    f"[step {global_step:7,d}/{cfg.total_steps:,}] sps={sps:5.0f} | eps={eps:.3f} | "
                    f"loss={mean_loss:6.3f} | ret={mean_ret:7.1f} | "
                    f"prog={mean_prog:6.1f}m (best {best_progress_m:6.1f}m) | "
                    f"cp={max_cp} | fin={total_finishes}(+{prefix_finishes}p) (PB {pb_str})"
                )
                recent_ep_returns.clear()
                recent_max_prog.clear()
                recent_cps.clear()
                recent_losses.clear()
                interval_finishes = 0
                next_log_step += cfg.log_interval

            if global_step >= next_save_step or global_step >= cfg.total_steps:
                save_iqn_checkpoint(
                    run_dir / "latest_model.pt",
                    online_net,
                    target_net,
                    optimizer,
                    obs_rms,
                    global_step,
                    best_finish_frames,
                    best_progress_m,
                    cfg,
                )
                next_save_step += cfg.save_every

        return {
            "global_step": global_step,
            "best_progress_m": best_progress_m,
            "best_finish_frames": best_finish_frames,
            "total_finishes": total_finishes,
        }
    finally:
        vec.close()


def evaluate_iqn_checkpoint(
    checkpoint_path: str | Path,
    track_path: str | Path | None = None,
    replay_out: str | Path | None = None,
    substeps: int | None = None,
    max_frames: int | None = None,
    wall_impulse_threshold: float | None = None,
    no_wall_kill: bool = False,
    risk_tau_min: float | None = None,
    risk_tau_max: float | None = None,
    num_eval_quantiles: int | None = None,
) -> dict[str, object]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    hidden_dim = int(cfg.get("hidden_dim", 256))
    num_cosines = int(cfg.get("num_cosines", 64))
    resolved_track = track_path or cfg.get("track")
    resolved_substeps = substeps or int(cfg.get("substeps", 50))
    resolved_max_frames = max_frames or int(cfg.get("max_frames", 60000))
    resolved_tau_min = float(cfg.get("risk_tau_min", 0.5) if risk_tau_min is None else risk_tau_min)
    resolved_tau_max = float(cfg.get("risk_tau_max", 1.0) if risk_tau_max is None else risk_tau_max)
    resolved_n_quantiles = int(
        cfg.get("num_eval_quantiles", 32) if num_eval_quantiles is None else num_eval_quantiles
    )

    if no_wall_kill:
        resolved_wall_thresh: float | None = None
    elif wall_impulse_threshold is not None:
        resolved_wall_thresh = wall_impulse_threshold
    else:
        cfg_thresh = cfg.get("wall_impulse_threshold", 20.0)
        resolved_wall_thresh = float(cfg_thresh) if cfg_thresh is not None else 20.0

    model = IQNNetwork(
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=hidden_dim,
        num_cosines=num_cosines,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    obs_rms = RunningMeanStd((OBS_DIM,))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    env = PolyTrackEnv(
        track_path=resolved_track,
        substeps=resolved_substeps,
        max_frames=resolved_max_frames,
        wall_impulse_threshold=resolved_wall_thresh,
    )
    try:
        raw_obs, _ = env.reset()
        total_reward = 0.0
        max_speed = 0.0
        steps = 0
        last_info: dict[str, object] = {}

        while True:
            norm_obs = torch.as_tensor(obs_rms.normalize(raw_obs)).unsqueeze(0)
            with torch.no_grad():
                action = int(
                    model.select_action(
                        norm_obs,
                        num_quantiles=resolved_n_quantiles,
                        tau_min=resolved_tau_min,
                        tau_max=resolved_tau_max,
                    ).item()
                )
            raw_obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            max_speed = max(max_speed, float(info["speed_kmh"]))
            steps += 1
            last_info = info
            if term or trunc:
                break

        replay_str = env.export_replay()
        if replay_out:
            out_path = Path(replay_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(replay_str, encoding="utf-8")

        return {
            "steps": steps,
            "frames": last_info.get("frames", 0),
            "has_finished": bool(last_info.get("has_finished", False)),
            "finish_frames": last_info.get("finish_frames", None),
            "max_progress_m": float(last_info.get("max_progress_m", 0.0)),
            "checkpoint": int(last_info.get("checkpoint", 0)),
            "max_speed_kmh": max_speed,
            "total_reward": total_reward,
            "replay": replay_str,
        }
    finally:
        env.close()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or evaluate a Risk-Seeking IQN agent on PolyTrack")
    p.add_argument("--track", default=str(_DEFAULT_TRACK))
    p.add_argument("--run-dir", default="runs/summer1_iqn")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--substeps", type=int, default=50)
    p.add_argument("--max-frames", type=int, default=60000)
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-cosines", type=int, default=64)
    p.add_argument("--num-quantiles", type=int, default=32)
    p.add_argument("--num-target-quantiles", type=int, default=32)
    p.add_argument("--num-eval-quantiles", type=int, default=32)
    p.add_argument("--risk-tau-min", type=float, default=0.5)
    p.add_argument("--risk-tau-max", type=float, default=1.0)
    p.add_argument("--n-step", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=200_000)
    p.add_argument("--learning-starts", type=int, default=2000)
    p.add_argument("--gradient-steps", type=int, default=1)
    p.add_argument("--tau-polyak", type=float, default=0.005)
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.02)
    p.add_argument("--eps-decay-steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "auto"])
    p.add_argument("--resume", default=None)
    p.add_argument("--log-interval", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--wall-impulse-threshold", type=float, default=20.0)
    p.add_argument("--time-penalty", type=float, default=1.0)
    p.add_argument("--finish-time-bonus", type=float, default=10.0)
    p.add_argument("--speed-bonus", type=float, default=0.0)
    p.add_argument("--reward-scale", type=float, default=0.05)
    p.add_argument("--prefix-prob", type=float, default=0.5)
    p.add_argument("--prefix-prob-end", type=float, default=0.1)
    p.add_argument("--prefix-replay", default=None)
    p.add_argument("--prefix-until-frame", type=int, default=0)
    p.add_argument("--seed-replays", default=None, help="Comma-separated autonomous replays for IQN buffer seeding")
    p.add_argument("--seed-copies", type=int, default=20)
    p.add_argument("--warmstart-steps", type=int, default=1000)
    p.add_argument("--warmstart-margin", type=float, default=0.8)

    p.add_argument("--eval-only", default=None, help="Path to IQN checkpoint to evaluate greedily")
    p.add_argument("--replay-out", default=None, help="Output .replay path for --eval-only")
    p.add_argument("--no-wall-kill", action="store_true", help="Disable wall-kill during --eval-only")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    if args.eval_only:
        res = evaluate_iqn_checkpoint(
            args.eval_only,
            track_path=args.track if args.track != str(_DEFAULT_TRACK) else None,
            replay_out=args.replay_out,
            no_wall_kill=args.no_wall_kill,
            risk_tau_min=args.risk_tau_min,
            risk_tau_max=args.risk_tau_max,
            num_eval_quantiles=args.num_eval_quantiles,
        )
        fin = f"{res['finish_frames'] / 1000:.3f}s" if res["finish_frames"] is not None else "DNF"
        print(
            f"IQN Eval: finish={fin} | max_prog={res['max_progress_m']:.1f}m | "
            f"cp={res['checkpoint']} | max_speed={res['max_speed_kmh']:.1f} km/h | "
            f"return={res['total_reward']:.1f} | replay_len={len(res['replay'])}"
        )
        return

    d = vars(args)
    d.pop("eval_only")
    d.pop("replay_out")
    d.pop("no_wall_kill")
    train_iqn(IQNConfig(**d))


if __name__ == "__main__":
    main()

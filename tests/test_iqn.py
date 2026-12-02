from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from env import NUM_ACTIONS, OBS_DIM
from train.iqn import (
    IQNConfig,
    IQNNetwork,
    ReplayBuffer,
    evaluate_iqn_checkpoint,
    quantile_huber_loss,
    train_iqn,
)
from train.model import RunningMeanStd


def test_iqn_network_shapes_and_risk_selection():
    net = IQNNetwork(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_cosines=16)
    obs = torch.randn(4, OBS_DIM)

    quantiles, tau = net(obs, num_quantiles=12)
    assert quantiles.shape == (4, 12, NUM_ACTIONS)
    assert tau.shape == (4, 12)
    assert torch.all(tau >= 0.0) and torch.all(tau <= 1.0)

    q = net.q_values(obs, num_quantiles=16, tau_min=0.5, tau_max=1.0)
    assert q.shape == (4, NUM_ACTIONS)

    actions = net.select_action(obs, num_quantiles=16, tau_min=0.75, tau_max=1.0)
    assert actions.shape == (4,)
    assert actions.dtype == torch.int64
    assert torch.all((actions >= 0) & (actions < NUM_ACTIONS))


def test_replay_buffer_nstep_returns():
    gamma = 0.9
    buf = ReplayBuffer(capacity=100, obs_dim=3, num_envs=2, n_step=3, gamma=gamma)

    # Env 0: rewards [1, 2, 3, 4], done=False at all steps -> first emitted at step 2 (0-indexed)
    # Env 1: rewards [10, 20], done=True at step 1 -> flushes 2 transitions immediately
    for t in range(3):
        obs = np.array([[t, 0, 0], [t, 1, 0]], dtype=np.float32)
        next_obs = np.array([[t + 1, 0, 0], [t + 1, 1, 0]], dtype=np.float32)
        acts = np.array([t % 4, (t + 1) % 4], dtype=np.int64)
        rews = np.array([float(t + 1), float((t + 1) * 10)], dtype=np.float32)
        dones = np.array([False, t == 1], dtype=np.bool_)
        buf.add_batch(obs, acts, rews, next_obs, dones)

    # At t=1: env 1 had done=True, so 2 transitions flushed from env 1:
    #   idx 0: R = 10 + 0.9 * 20 = 28.0, done=1.0, gamma_n = 0.9^2 = 0.81
    #   idx 1: R = 20.0, done=1.0, gamma_n = 0.9^1 = 0.9
    # At t=2: env 0 reached len=3 -> 1 transition emitted:
    #   idx 2: R = 1 + 0.9*2 + 0.81*3 = 1 + 1.8 + 2.43 = 5.23, done=0.0, gamma_n = 0.9^3 = 0.729
    # At t=2: env 1 started fresh episode with rew=30, done=False (not emitted yet)
    assert len(buf) == 3
    assert np.isclose(buf.rewards[0], 28.0)
    assert buf.dones[0] == 1.0
    assert np.isclose(buf.gammas[0], 0.81)

    assert np.isclose(buf.rewards[1], 20.0)
    assert buf.dones[1] == 1.0
    assert np.isclose(buf.gammas[1], 0.9)

    assert np.isclose(buf.rewards[2], 5.23)
    assert buf.dones[2] == 0.0
    assert np.isclose(buf.gammas[2], 0.729)

    rms = RunningMeanStd((3,))
    b_obs, b_act, b_rew, b_next, b_done, b_gam = buf.sample(4, rms, torch.device("cpu"))
    assert b_obs.shape == (4, 3)
    assert b_act.shape == (4,)
    assert b_rew.shape == (4,)
    assert b_next.shape == (4, 3)
    assert b_done.shape == (4,)
    assert b_gam.shape == (4,)


def test_quantile_huber_loss_backward():
    net = IQNNetwork(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_cosines=16)
    obs = torch.randn(8, OBS_DIM)
    actions = torch.randint(0, NUM_ACTIONS, (8,))
    targets = torch.randn(8, 16)

    pred_all, tau = net(obs, num_quantiles=16)
    pred_z = pred_all.gather(2, actions.view(8, 1, 1).expand(8, 16, 1)).squeeze(2)
    loss = quantile_huber_loss(pred_z, targets, tau, kappa=1.0)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    net.zero_grad()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0


def test_iqn_smoke_train_resume_and_eval_cli(tmp_path: Path):
    run_dir = tmp_path / "smoke_iqn"
    cfg = IQNConfig(
        run_dir=str(run_dir),
        num_envs=2,
        substeps=50,
        max_frames=3000,
        total_steps=64,
        hidden_dim=64,
        num_cosines=16,
        num_quantiles=8,
        num_target_quantiles=8,
        num_eval_quantiles=8,
        n_step=3,
        batch_size=8,
        buffer_size=256,
        learning_starts=16,
        gradient_steps=1,
        log_interval=32,
        save_every=32,
    )
    summary = train_iqn(cfg)
    assert summary["global_step"] == 64

    ckpt_path = run_dir / "latest_model.pt"
    assert ckpt_path.exists()
    assert (run_dir / "metrics.jsonl").exists()

    # Resume for another 32 steps
    resumed_cfg = IQNConfig(
        run_dir=str(run_dir),
        num_envs=2,
        substeps=50,
        max_frames=3000,
        total_steps=96,
        hidden_dim=64,
        num_cosines=16,
        num_quantiles=8,
        num_target_quantiles=8,
        num_eval_quantiles=8,
        n_step=3,
        batch_size=8,
        buffer_size=256,
        learning_starts=16,
        gradient_steps=1,
        log_interval=32,
        save_every=32,
        resume=str(ckpt_path),
    )
    resumed_summary = train_iqn(resumed_cfg)
    assert resumed_summary["global_step"] == 96

    # Direct helper evaluation
    replay_path = run_dir / "eval.replay"
    res = evaluate_iqn_checkpoint(ckpt_path, replay_out=replay_path)
    assert res["steps"] > 0
    assert replay_path.exists()
    assert len(replay_path.read_text(encoding="utf-8")) > 10

    # CLI --eval-only --replay-out
    cli_replay_path = run_dir / "cli_eval.replay"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.iqn",
            "--eval-only",
            str(ckpt_path),
            "--replay-out",
            str(cli_replay_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IQN Eval:" in proc.stdout
    assert cli_replay_path.exists()
    assert len(cli_replay_path.read_text(encoding="utf-8")) > 10

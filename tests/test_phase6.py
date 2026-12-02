from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv
from train.model import ActorCritic, RunningMeanStd
from train.ppo import PPOConfig, save_checkpoint, train_ppo
from train.refine import _mutate_toggles, refine_replay

_SUMMER1_REPLAY = Path("runs/summer1_wr/eval_refined.replay")


def test_configurable_wr_rewards() -> None:
    env_base = PolyTrackEnv(
        substeps=50, max_frames=10000, time_penalty=1.0, finish_time_bonus=10.0, speed_bonus=0.0
    )
    env_wr = PolyTrackEnv(
        substeps=50, max_frames=10000, time_penalty=6.0, finish_time_bonus=120.0, speed_bonus=0.5
    )
    try:
        env_base.reset()
        env_wr.reset()
        rew_base_total = 0.0
        rew_wr_total = 0.0
        for _ in range(10):
            _, rb, tb, trb, _ = env_base.step(1)
            _, rw, tw, trw, _ = env_wr.step(1)
            assert not tb and not trb and not tw and not trw
            rew_base_total += rb
            rew_wr_total += rw
        # Higher time_penalty (6.0 vs 1.0) over 0.5s deducts 2.5 more than speed_bonus adds at low start speed
        assert rew_wr_total < rew_base_total
    finally:
        env_base.close()
        env_wr.close()


def test_ppo_init_weights_resets_step_and_optimizer(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "pretrained.pt"
    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_dim=64, use_layer_norm=True, activation="silu")
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.05)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    obs_rms = RunningMeanStd((OBS_DIM,))
    obs_rms.mean[:] = 2.5
    obs_rms.var[:] = 4.0
    obs_rms.count = 10000.0
    ret_rms = RunningMeanStd(())
    ret_rms.var = 999.0

    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        obs_rms=obs_rms,
        ret_rms=ret_rms,
        global_step=50000,
        best_finish_frames=25000,
        best_progress_m=500.0,
        cfg=PPOConfig(hidden_dim=64, use_layer_norm=True, activation="silu"),
    )

    run_dir = tmp_path / "ft_run"
    res = train_ppo(
        PPOConfig(
            run_dir=str(run_dir),
            num_envs=2,
            substeps=50,
            max_frames=2000,
            total_steps=64,
            rollout_steps=32,
            update_epochs=1,
            num_minibatches=2,
            hidden_dim=64,
            use_layer_norm=True,
            activation="silu",
            init_weights=str(ckpt_path),
            time_penalty=6.0,
            finish_time_bonus=120.0,
            speed_bonus=0.2,
            save_every=1,
        )
    )
    assert res["global_step"] == 64
    ft_ckpt = torch.load(run_dir / "latest_model.pt", map_location="cpu", weights_only=False)
    assert ft_ckpt["global_step"] == 64
    assert np.allclose(ft_ckpt["obs_rms"]["mean"], 2.5, atol=0.5)
    # ret_rms was reset rather than carrying 999.0 from pretrained
    assert ft_ckpt["ret_rms"]["var"] < 500.0


def test_parallel_refine_workers_and_mutations(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    base_toggles = {
        "up": [0, 4900],
        "right": [400, 900, 2000, 2600],
        "down": [],
        "left": [1200, 1700],
        "reset": [],
    }
    for _ in range(30):
        cand = _mutate_toggles(base_toggles, max_frame=5000, rng=rng)
        for ch in ("up", "right", "down", "left", "reset"):
            assert cand[ch] == sorted(cand[ch])
            assert all(0 <= f < 5000 for f in cand[ch])

    if _SUMMER1_REPLAY.exists():
        out_path = tmp_path / "refined.replay"
        res = refine_replay(
            replay_path=_SUMMER1_REPLAY,
            output_path=out_path,
            iterations=2,
            workers=2,
            seed=7,
        )
        assert res["initial_finish_frames"] > 0
        assert res["best_finish_frames"] <= res["initial_finish_frames"]
        assert out_path.exists()

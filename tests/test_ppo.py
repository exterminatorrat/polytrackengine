from pathlib import Path

from train.eval import evaluate_checkpoint
from train.ppo import PPOConfig, train_ppo


def test_ppo_smoke_train_and_eval(tmp_path: Path):
    run_dir = tmp_path / "smoke_ppo"
    cfg = PPOConfig(
        run_dir=str(run_dir),
        num_envs=2,
        substeps=50,
        max_frames=5000,
        total_steps=256,
        rollout_steps=64,
        update_epochs=2,
        num_minibatches=2,
        hidden_dim=64,
        save_every=1,
    )
    summary = train_ppo(cfg)
    assert summary["global_step"] == 256
    ckpt_path = run_dir / "latest_model.pt"
    assert ckpt_path.exists()
    assert (run_dir / "metrics.jsonl").exists()

    replay_path = run_dir / "eval.replay"
    res = evaluate_checkpoint(ckpt_path, replay_out=replay_path)
    assert res["steps"] > 0
    assert replay_path.exists()
    assert len(replay_path.read_text(encoding="utf-8")) > 10

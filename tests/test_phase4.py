from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from env import PolyTrackEnv
from env.polytrack_env import _find_node
from train.ppo import PPOConfig, anneal_ent_coef, train_ppo
from train.refine import _RefineWorker, refine_replay

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_centerline_connectivity_official_tracks() -> None:
    node_bin = _find_node()
    script = """
    import("./sim/engine.mjs").then(async ({ PolyTrackSim }) => {
      const { TrackCenterline } = await import("./sim/geometry.mjs");
      const sim = await PolyTrackSim.create();
      const tracks = ["summer1.track", "summer2.track", "winter1.track"];
      const out = {};
      for (const name of tracks) {
        const track = sim.loadTrackFile("vendor/polytrack/0.6.3/tracks/official/" + name);
        const cl = new TrackCenterline(track, sim.partMetaById);
        out[name] = {
          totalLength: cl.totalLength,
          segmentStats: cl.segmentStats,
        };
      }
      sim.dispose();
      console.log(JSON.stringify(out));
    });
    """
    proc = subprocess.run(
        [node_bin, "-e", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    for name in ("summer1.track", "summer2.track", "winter1.track"):
        stats = data[name]["segmentStats"]
        assert len(stats) >= 2, f"{name} missing segments"
        for seg in stats:
            assert seg["connected"] is True, f"{name} segment {seg['segment']} disconnected"
            assert seg["nodeCount"] >= 2, f"{name} segment {seg['segment']} too short"
    assert data["summer1.track"]["totalLength"] > 1100.0


def test_entropy_annealing_and_progress_checkpoint(tmp_path: Path) -> None:
    assert anneal_ent_coef(0.02, 0.002, 1, 10) == pytest.approx(0.02)
    assert anneal_ent_coef(0.02, 0.002, 10, 10) == pytest.approx(0.002)
    assert anneal_ent_coef(0.02, 0.002, 5, 9) == pytest.approx(0.011)

    cfg = PPOConfig(
        run_dir=str(tmp_path / "ppo_run"),
        num_envs=2,
        rollout_steps=64,
        total_steps=256,
        update_epochs=2,
        num_minibatches=2,
        ent_coef=0.02,
        ent_coef_end=0.002,
    )
    res = train_ppo(cfg)
    assert res["global_step"] == 256
    assert (tmp_path / "ppo_run" / "best_model.pt").exists()
    assert (tmp_path / "ppo_run" / "latest_model.pt").exists()


def test_refine_worker_and_unfinished_replay(tmp_path: Path) -> None:
    track_path = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
    worker = _RefineWorker(track_path)
    try:
        toggles = {"up": [0], "right": [], "down": [], "left": [], "reset": []}
        encoded = worker.encode(toggles)
        decoded = worker.decode(encoded)
        assert decoded["up"] == [0]
        res = worker.eval_toggles(decoded, max_frames=500)
        assert res["hasFinished"] is False
    finally:
        worker.close()

    replay_file = tmp_path / "unfinished.replay"
    replay_file.write_text(encoded, encoding="utf-8")
    with pytest.raises(ValueError, match="does not finish"):
        refine_replay(replay_file, track_path=track_path, iterations=5, max_frames=500)


def test_wall_impulse_threshold_truncates_on_crash() -> None:
    track_path = _REPO_ROOT / "vendor/polytrack/0.6.3/tracks/official/summer1.track"
    env = PolyTrackEnv(track_path=track_path, substeps=50, max_frames=10000, wall_impulse_threshold=500.0)
    try:
        env.reset()
        crashed = False
        for _ in range(100):
            # Action 1 = straight gas into the first turn wall (~1790ms)
            _, rew, term, trunc, info = env.step(1)
            if trunc:
                crashed = True
                assert info["frames"] < 3000
                assert rew < -10.0
                break
            assert not term
        assert crashed, "Expected straight-into-wall run to truncate on wall impulse"
    finally:
        env.close()

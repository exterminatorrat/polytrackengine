import numpy as np
import torch

from env import NUM_ACTIONS, OBS_DIM, PolyTrackEnv, PolyTrackVecEnv
from train.model import ActorCritic, RunningMeanStd


def test_calibrated_border_insta_death() -> None:
    env = PolyTrackEnv(substeps=50, max_frames=10000)
    try:
        # 1. Clean straight driving on the start straight (first 15 steps = 750ms) survives
        env.reset()
        for _ in range(15):
            obs, reward, term, trunc, info = env.step(1)  # gas
            assert obs.shape == (OBS_DIM,)
            assert not term
            assert not trunc, f"Clean straight driving died early at frame {info['frames']}"

        # 2. Turning into the side border dies immediately on border touch
        env.reset()
        died = False
        death_reward = 0.0
        death_frames = 0
        for step_idx in range(60):
            act = 1 if step_idx < 4 else 3  # gas then gas+right into side border
            _, reward, term, trunc, info = env.step(act)
            if trunc:
                died = True
                death_reward = reward
                death_frames = int(info["frames"])
                assert not term
                break
        assert died, "Expected border hit to truncate episode immediately"
        assert death_reward <= -10.0, f"Expected border crash penalty, got {death_reward}"
        assert death_frames < 3000, f"Border death took too long: {death_frames} frames"
    finally:
        env.close()


def test_cmd_reset_prefix_parity() -> None:
    actions = [1, 1, 1, 1, 3, 3, 1, 2, 1, 1]
    env = PolyTrackEnv(substeps=50, max_frames=20000)
    try:
        env.reset()
        obs_stepped = None
        for act in actions:
            obs_stepped, _, term, trunc, _ = env.step(act)
            assert not term and not trunc

        obs_prefix, info = env.reset_with_prefix(actions)
        assert info["is_prefix"] is True
        assert obs_stepped is not None
        assert np.allclose(obs_stepped, obs_prefix, atol=1e-5), (
            f"Max diff {np.max(np.abs(obs_stepped - obs_prefix))}"
        )

        # Next step from prefix should match continuing from stepped
        obs_stepped_next, rew_s, term_s, trunc_s, info_s = env.step(1)
        assert info_s["is_prefix"] is True

        env.reset()
        for act in actions:
            env.step(act)
        obs_orig_next, rew_o, term_o, trunc_o, info_o = env.step(1)
        assert info_o["is_prefix"] is False
        assert np.allclose(obs_orig_next, obs_stepped_next, atol=1e-5)
        assert abs(rew_o - rew_s) < 1e-4
        assert term_o == term_s and trunc_o == trunc_s
        assert info_o["frames"] == info_s["frames"]
    finally:
        env.close()


def test_vec_env_prefix_tracking() -> None:
    vec = PolyTrackVecEnv(num_envs=2, substeps=50, max_frames=10000)
    try:
        vec.reset()
        assert not vec.is_prefix.any()
        vec.reset_with_prefix(1, [1, 1, 1, 1])
        assert not vec.is_prefix[0]
        assert vec.is_prefix[1]
        _, _, _, _, infos = vec.step([1, 1])
        assert infos[0]["is_prefix"] is False
        assert infos[1]["is_prefix"] is True
    finally:
        vec.close()


def test_model_layernorm_silu_and_scalar_rms() -> None:
    model = ActorCritic(
        OBS_DIM, NUM_ACTIONS, hidden_dim=384, use_layer_norm=True, activation="silu"
    )
    x = torch.randn(4, OBS_DIM)
    act, logp, ent, val = model.get_action_and_value(x)
    assert act.shape == (4,)
    assert logp.shape == (4,)
    assert ent.shape == (4,)
    assert val.shape == (4,)

    ret_rms = RunningMeanStd(())
    ret_rms.update(np.array([1.0, 2.0, 3.0, 4.0]))
    assert ret_rms.var > 0

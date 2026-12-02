import time

import numpy as np

from env import OBS_DIM, PolyTrackEnv, PolyTrackVecEnv


def test_single_env_reset_step_and_replay():
    env = PolyTrackEnv(substeps=50, max_frames=10000)
    try:
        obs, info = env.reset()
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))

        total_reward = 0.0
        for _ in range(30):  # 1.5s straight throttle
            obs, reward, term, trunc, info = env.step(1)  # action 1 = gas
            assert obs.shape == (OBS_DIM,)
            assert np.all(np.isfinite(obs))
            total_reward += reward
            assert not term and not trunc

        assert info["speed_kmh"] > 80.0
        assert info["progress_m"] > 15.0
        assert total_reward > 10.0

        replay = env.export_replay()
        assert isinstance(replay, str) and len(replay) > 10
    finally:
        env.close()


def test_vec_env_parallel_throughput():
    num_envs = 8
    vec = PolyTrackVecEnv(num_envs=num_envs, substeps=50, max_frames=5000)
    try:
        obs = vec.reset()
        assert obs.shape == (num_envs, OBS_DIM)
        assert np.all(np.isfinite(obs))

        steps = 200  # 200 * 8 = 1,600 RL steps = 80,000 physics ticks
        t0 = time.perf_counter()
        actions = np.ones(num_envs, dtype=np.int64)
        for _ in range(steps):
            obs, rewards, _terms, _truncs, _infos = vec.step(actions)
            assert obs.shape == (num_envs, OBS_DIM)
            assert rewards.shape == (num_envs,)
            assert np.all(np.isfinite(obs))
        dt = time.perf_counter() - t0
        rl_sps = (steps * num_envs) / dt
        print(f"\nPolyTrackVecEnv ({num_envs} envs): {rl_sps:,.0f} RL steps/s ({rl_sps * 50:,.0f} physics ticks/s)")
        assert rl_sps > 500
    finally:
        vec.close()

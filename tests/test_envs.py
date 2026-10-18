import numpy as np
from dqn_ablation.envs import MinAtarEnv


def test_breakout_obs_shape_is_channels_first():
    env = MinAtarEnv("breakout", seed=1)
    obs = env.reset()
    assert obs.shape == env.obs_shape
    assert obs.shape[1:] == (10, 10)
    assert obs.shape[0] == 4           # breakout has 4 channels
    assert obs.dtype == np.float32


def test_space_invaders_has_six_channels():
    env = MinAtarEnv("space_invaders", seed=1)
    assert env.obs_shape[0] == 6


def test_step_returns_obs_reward_done():
    env = MinAtarEnv("breakout", seed=1)
    env.reset()
    obs, reward, done = env.step(0)
    assert obs.shape == env.obs_shape
    assert isinstance(reward, float)
    assert isinstance(done, bool)


def test_num_actions_positive():
    env = MinAtarEnv("breakout", seed=1)
    assert env.num_actions > 0


def test_same_seed_gives_same_trajectory():
    def rollout(seed):
        env = MinAtarEnv("breakout", seed=seed)
        env.reset()
        out = []
        for i in range(200):
            _, r, done = env.step(i % env.num_actions)
            out.append(r)
            if done:
                env.reset()
        return out

    assert rollout(7) == rollout(7)

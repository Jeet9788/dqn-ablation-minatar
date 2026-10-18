"""Thin wrapper over MinAtar's raw Environment API.

MinAtar returns observations as (10, 10, C) boolean arrays. PyTorch conv
layers want channels-first float, so the wrapper transposes once here and
nothing downstream has to think about it.
"""
from __future__ import annotations

import numpy as np
from minatar import Environment


class MinAtarEnv:
    def __init__(self, game: str, seed: int, sticky_action_prob: float = 0.1):
        self.game = game
        self._env = Environment(game, sticky_action_prob=sticky_action_prob)
        # MinAtar 1.0.15 seeds through seed() rather than the constructor.
        self._env.seed(seed)
        h, w, c = self._env.state_shape()
        self.obs_shape = (c, h, w)
        self.num_actions = self._env.num_actions()

    def _obs(self) -> np.ndarray:
        return np.transpose(self._env.state(), (2, 0, 1)).astype(np.float32)

    def reset(self) -> np.ndarray:
        self._env.reset()
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        reward, done = self._env.act(int(action))
        return self._obs(), float(reward), bool(done)

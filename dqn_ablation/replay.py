"""Replay buffers and the n-step transition wrapper.

Uniform and prioritized replay share one interface so the training loop
never branches on which one it holds. update_priorities() is a no-op on the
uniform buffer for the same reason.
"""
from __future__ import annotations

from collections import deque
from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool


class Batch(NamedTuple):
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray
    weights: np.ndarray
    indices: np.ndarray


class NStepBuffer:
    """Accumulates transitions and emits n-step versions.

    On termination, flush() emits the remaining partial horizons with
    done=True so the training loop never bootstraps across an episode
    boundary -- doing so would inflate returns and masquerade as faster
    learning.
    """

    def __init__(self, n: int, gamma: float):
        self.n = n
        self.gamma = gamma
        self._queue: deque = deque(maxlen=n)

    def _make(self, length: int, next_obs: np.ndarray, done: bool) -> Transition:
        reward = 0.0
        for i in range(length):
            reward += (self.gamma ** i) * self._queue[i][2]
        first_obs, first_action = self._queue[0][0], self._queue[0][1]
        return Transition(first_obs, first_action, reward, next_obs, done)

    def push(self, obs, action, reward, next_obs, done) -> list[Transition]:
        self._queue.append((obs, action, reward, next_obs, done))
        if done:
            return []                      # caller follows with flush()
        if len(self._queue) < self.n:
            return []
        return [self._make(self.n, next_obs, False)]

    def flush(self) -> list[Transition]:
        out = []
        while self._queue:
            final_next_obs = self._queue[-1][3]
            out.append(self._make(len(self._queue), final_next_obs, True))
            self._queue.popleft()
        return out


class UniformReplay:
    def __init__(self, capacity: int, obs_shape: tuple, rng: np.random.Generator):
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.rng = rng
        # MinAtar observations are boolean planes, so uint8 storage is lossless
        # and uses a quarter of the memory of float32. At 100K capacity that is
        # 80 MB per run instead of 320 MB, which matters both for the 7.8 GB
        # laptop and for the checkpoint size written every 50K steps.
        self._obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self._next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self._pos
        self._obs[i] = obs.astype(np.uint8)
        self._next_obs[i] = next_obs.astype(np.uint8)
        self._actions[i] = action
        self._rewards[i] = reward
        self._dones[i] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _gather(self, indices: np.ndarray, weights: np.ndarray) -> Batch:
        # Cast back to float32 here so the network never sees uint8 and
        # nothing downstream has to know about the storage format.
        return Batch(
            obs=self._obs[indices].astype(np.float32),
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_obs=self._next_obs[indices].astype(np.float32),
            dones=self._dones[indices],
            weights=weights,
            indices=indices,
        )

    def sample(self, batch_size: int) -> Batch:
        if self._size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        indices = self.rng.integers(0, self._size, size=batch_size)
        return self._gather(indices, np.ones(batch_size, dtype=np.float32))

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Uniform replay has no priorities; accepting the call keeps the
        training loop free of buffer-type branching."""
        return None

    def state_dict(self) -> dict:
        return {
            "obs": self._obs, "next_obs": self._next_obs,
            "actions": self._actions, "rewards": self._rewards,
            "dones": self._dones, "pos": self._pos, "size": self._size,
        }

    def load_state_dict(self, d: dict) -> None:
        self._obs = d["obs"]
        self._next_obs = d["next_obs"]
        self._actions = d["actions"]
        self._rewards = d["rewards"]
        self._dones = d["dones"]
        self._pos = int(d["pos"])
        self._size = int(d["size"])

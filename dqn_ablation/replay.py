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


class SumTree:
    """Binary tree whose internal nodes hold the sum of their children,
    giving O(log n) proportional sampling and priority updates.

    Leaves are padded to a power of two so that a left-to-right descent
    visits leaves in index order; with an unpadded heap of, say, 100,000
    leaves the descent order is a rotation of the indices, and find() no
    longer means "the leaf whose cumulative priority covers this prefix".
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._offset = 1
        while self._offset < capacity:
            self._offset *= 2
        self._nodes = np.zeros(2 * self._offset, dtype=np.float64)

    def set(self, index: int, priority: float) -> None:
        i = index + self._offset
        self._nodes[i] = priority
        i //= 2
        while i >= 1:
            self._nodes[i] = self._nodes[2 * i] + self._nodes[2 * i + 1]
            i //= 2

    def get(self, index: int) -> float:
        return float(self._nodes[index + self._offset])

    def total(self) -> float:
        return float(self._nodes[1])

    def max_priority(self) -> float:
        return float(self._nodes[self._offset:self._offset + self.capacity].max())

    def find(self, prefix_sum: float) -> int:
        """Smallest leaf index whose cumulative priority exceeds prefix_sum."""
        i = 1
        while i < self._offset:
            left = 2 * i
            if prefix_sum < self._nodes[left]:
                i = left
            else:
                prefix_sum -= self._nodes[left]
                i = left + 1
        return i - self._offset


class PrioritizedReplay(UniformReplay):
    """Proportional prioritized replay (Schaul et al., 2016).

    Priority is (|td_error| + eps) ** alpha. The eps floor matters for more
    than smoothing: without it a batch of exactly-zero TD errors drives the
    tree total to zero and sampling divides by zero.
    """

    def __init__(self, capacity, obs_shape, rng, alpha: float = 0.5, eps: float = 1e-6):
        super().__init__(capacity, obs_shape, rng)
        self.alpha = alpha
        self.eps = eps
        self.beta = 1.0
        self.tree = SumTree(capacity)

    def set_beta(self, beta: float) -> None:
        self.beta = beta

    def add(self, obs, action, reward, next_obs, done) -> None:
        index = self._pos
        super().add(obs, action, reward, next_obs, done)
        # Enter at maximum priority so every new transition is seen at least
        # once before its real TD error is known.
        initial = max(self.tree.max_priority(), self.eps ** self.alpha)
        self.tree.set(index, initial)

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        for index, priority in zip(np.asarray(indices), np.asarray(priorities)):
            self.tree.set(int(index), float(priority))

    def sample(self, batch_size: int) -> Batch:
        if self._size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        total = self.tree.total()
        # Stratified sampling: one draw per equal-width segment reduces
        # variance relative to batch_size independent draws.
        segment = total / batch_size
        offsets = (np.arange(batch_size) + self.rng.random(batch_size)) * segment
        indices = np.array([self.tree.find(float(o)) for o in offsets], dtype=np.int64)
        # Float rounding at the very top of the range can step into the
        # zero-priority padding; clamp back into the filled region.
        indices = np.clip(indices, 0, self._size - 1)

        leaf_priorities = np.array([self.tree.get(int(i)) for i in indices], dtype=np.float64)
        probabilities = leaf_priorities / total
        weights = (self._size * probabilities) ** (-self.beta)
        weights = (weights / weights.max()).astype(np.float32)
        return self._gather(indices, weights)

    def state_dict(self) -> dict:
        d = super().state_dict()
        d["tree_nodes"] = self.tree._nodes
        d["beta"] = self.beta
        return d

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.tree._nodes = d["tree_nodes"]
        self.beta = float(d["beta"])

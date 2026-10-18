"""Greedy evaluation.

Evaluation uses a separate environment instance seeded independently of
training, so evaluation never perturbs the training environment's trajectory.
"""
from __future__ import annotations

import numpy as np

from .agent import DQNAgent
from .envs import MinAtarEnv


def evaluate(agent: DQNAgent, game: str, seed: int, episodes: int,
             max_steps: int = 10_000) -> float:
    env = MinAtarEnv(game, seed=seed)
    was_training = agent.online.training
    agent.online.eval()          # NoisyLinear runs at its mean weights here
    returns = []
    try:
        for _ in range(episodes):
            obs = env.reset()
            total, done, steps = 0.0, False, 0
            while not done and steps < max_steps:
                action = agent.act(obs, epsilon=0.0)
                obs, reward, done = env.step(action)
                total += reward
                steps += 1
            returns.append(total)
    finally:
        if was_training:
            agent.online.train()
    return float(np.mean(returns))

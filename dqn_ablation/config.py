"""The seven ablation configurations.

Shared hyperparameters live on the dataclass with defaults, so every config
inherits identical values and only the component flags differ. That is what
makes this a one-factor-at-a-time ablation rather than seven unrelated runs.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AblationConfig:
    name: str

    # Component flags under ablation.
    double: bool = False
    dueling: bool = False
    per: bool = False
    nstep: int = 1
    noisy: bool = False

    # Shared hyperparameters. Identical across every config by construction.
    gamma: float = 0.99
    lr: float = 2.5e-4
    batch_size: int = 32
    buffer_capacity: int = 100_000
    learn_start: int = 5_000
    target_sync: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 100_000
    per_alpha: float = 0.5
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    eval_every: int = 10_000
    eval_episodes: int = 10
    checkpoint_every: int = 50_000

    @property
    def uses_epsilon(self) -> bool:
        """NoisyNets replaces epsilon-greedy; running both would confound
        the exploration comparison this project exists to make."""
        return not self.noisy


CONFIGS: dict[str, AblationConfig] = {
    "base": AblationConfig(name="base"),
    "double": AblationConfig(name="double", double=True),
    "dueling": AblationConfig(name="dueling", dueling=True),
    "per": AblationConfig(name="per", per=True),
    "nstep": AblationConfig(name="nstep", nstep=3),
    "noisy": AblationConfig(name="noisy", noisy=True),
    "all": AblationConfig(
        name="all", double=True, dueling=True, per=True, nstep=3, noisy=True
    ),
}

# Budget-Constrained Rainbow Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single configurable DQN agent that can be ablated across five Rainbow components, run it on two MinAtar games at a 500K-step budget, and produce the figures and tables for a course technical paper.

**Architecture:** One `QNetwork` whose structure is switched by boolean flags (dueling head, noisy layers), one replay interface with uniform and prioritized implementations, one n-step transition wrapper, and one training loop that reads a config dataclass. Every configuration therefore shares a single code path, so measured differences come from the component under test rather than from incidental implementation differences. Runs checkpoint to disk every 50K steps and log append-only CSV, so an interrupted Kaggle session resumes without data loss.

**Tech Stack:** Python 3.12, PyTorch (CPU locally, CUDA on Kaggle), MinAtar, NumPy, Matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-10-04-dqn-ablation-design.md`

## Global Constraints

- Python 3.12; PyTorch CPU build for local development, CUDA on Kaggle.
- MinAtar raw `Environment` API (`from minatar import Environment`), not a Gymnasium wrapper — avoids version churn across Kaggle/local.
- Games: `breakout` and `space_invaders` only.
- Budget: 500_000 environment steps per run (subject to Task 8's timing probe).
- Seeds: 1, 2, 3.
- Shared hyperparameters, identical across all configs: gamma 0.99, Adam lr 2.5e-4, batch 32, replay capacity 100_000, learning starts 5_000, target sync 1_000, train every 1 step, epsilon 1.0 to 0.01 annealed over 100_000 steps, n 3 for n-step, PER alpha 0.5, PER beta 0.4 to 1.0 annealed over the full budget.
- Network: `Conv2d(C, 16, 3, stride=1)` to ReLU to flatten to `Linear(1024, 128)` to ReLU to head.
- MinAtar defaults retained and recorded: `sticky_action_prob=0.1`, `difficulty_ramping=True`.
- Evaluation: 10 greedy episodes every 10_000 steps; noisy layers in eval mode; epsilon 0.
- All device-placement code must work unchanged on CPU and CUDA.
- Every reported number must come from a run the author executed. Code must never synthesize, interpolate, or placeholder a result.

## Review Focus

These five failure modes would silently invalidate the paper rather than crash. Each has a test assigned to the task owning the code.

1. **Resume must continue the same experiment, not a new one.** A checkpoint that omits RNG state, epsilon progress, or replay contents produces a run that is statistically a different experiment while looking fine in the logs. Tested in Task 6.
2. **PER sampling with an under-filled or all-zero-priority buffer.** A sum-tree whose total priority is zero divides by zero or loops forever; this happens at step 0 and after a cold resume. Tested in Task 4.
3. **n-step must not bootstrap across an episode boundary.** A transition within n steps of termination that bootstraps from the next episode's first state inflates returns in a way that looks like faster learning. Tested in Task 3.
4. **NoisyNets configs must disable epsilon-greedy.** Running both gives the `noisy` and `all` configs double exploration, confounding exactly the comparison the project exists to make. Tested in Task 1.
5. **CSV append after resume must not duplicate or interleave step rows.** Duplicated rows corrupt learning curves and silently bias the AUC metric. Tested in Task 6.

---

### Task 1: Scaffold, environment wrapper, and configurations

**Files:**
- Create: `requirements.txt`, `dqn_ablation/__init__.py`, `dqn_ablation/envs.py`, `dqn_ablation/config.py`
- Test: `tests/test_config.py`, `tests/test_envs.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `MinAtarEnv(game: str, seed: int, sticky_action_prob: float = 0.1)` with `.reset() -> np.ndarray`, `.step(action: int) -> tuple[np.ndarray, float, bool]`, `.num_actions -> int`, `.obs_shape -> tuple[int, int, int]` returning channels-first `(C, 10, 10)` float32.
  - `AblationConfig` frozen dataclass with fields: `name: str`, `double: bool`, `dueling: bool`, `per: bool`, `nstep: int`, `noisy: bool`, plus shared hyperparameters `gamma`, `lr`, `batch_size`, `buffer_capacity`, `learn_start`, `target_sync`, `eps_start`, `eps_end`, `eps_decay_steps`, `per_alpha`, `per_beta_start`, `per_beta_end`, `eval_every`, `eval_episodes`, `checkpoint_every`.
  - `CONFIGS: dict[str, AblationConfig]` with exactly the keys `base`, `double`, `dueling`, `per`, `nstep`, `noisy`, `all`.
  - `AblationConfig.uses_epsilon -> bool` property, which is `not self.noisy`.

- [ ] **Step 1: Create the virtual environment and install dependencies**

```bash
cd "C:/Users/HP/OneDrive/Desktop/College/fall 2026/DRL_project"
python -m venv .venv
.venv/Scripts/python.exe -m pip install --quiet --upgrade pip
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install minatar numpy matplotlib pytest
```

Write `requirements.txt`:

```
torch
minatar
numpy
matplotlib
pytest
```

Verify: `.venv/Scripts/python.exe -c "import torch, minatar, numpy; print(torch.__version__)"`

- [ ] **Step 2: Write the failing tests**

`tests/test_config.py`:

```python
import pytest
from dqn_ablation.config import CONFIGS, AblationConfig


def test_exactly_seven_configs():
    assert set(CONFIGS) == {"base", "double", "dueling", "per", "nstep", "noisy", "all"}


def test_base_has_no_components():
    base = CONFIGS["base"]
    assert not base.double and not base.dueling and not base.per and not base.noisy
    assert base.nstep == 1


def test_each_single_config_enables_exactly_one_component():
    # Each named config differs from base in exactly one component.
    for name, flag in [("double", "double"), ("dueling", "dueling"),
                       ("per", "per"), ("noisy", "noisy")]:
        cfg = CONFIGS[name]
        enabled = [cfg.double, cfg.dueling, cfg.per, cfg.noisy]
        assert sum(enabled) == 1, f"{name} enables {sum(enabled)} components"
        assert getattr(cfg, flag) is True
        assert cfg.nstep == 1


def test_nstep_config_only_changes_n():
    cfg = CONFIGS["nstep"]
    assert cfg.nstep == 3
    assert not cfg.double and not cfg.dueling and not cfg.per and not cfg.noisy


def test_all_config_enables_everything():
    cfg = CONFIGS["all"]
    assert cfg.double and cfg.dueling and cfg.per and cfg.noisy
    assert cfg.nstep == 3


def test_shared_hyperparameters_identical_across_configs():
    # The ablation is only valid if every config shares these exactly.
    shared = ["gamma", "lr", "batch_size", "buffer_capacity", "learn_start",
              "target_sync", "eval_every", "eval_episodes"]
    reference = CONFIGS["base"]
    for name, cfg in CONFIGS.items():
        for field in shared:
            assert getattr(cfg, field) == getattr(reference, field), \
                f"{name}.{field} differs from base"


# Review Focus item 4: noisy configs must not also use epsilon-greedy.
@pytest.mark.parametrize("name", ["base", "double", "dueling", "per", "nstep"])
def test_non_noisy_configs_use_epsilon(name):
    assert CONFIGS[name].uses_epsilon is True


@pytest.mark.parametrize("name", ["noisy", "all"])
def test_noisy_configs_do_not_use_epsilon(name):
    assert CONFIGS[name].uses_epsilon is False


def test_config_is_frozen():
    with pytest.raises(Exception):
        CONFIGS["base"].gamma = 0.5
```

`tests/test_envs.py`:

```python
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
        return [env.step(i % env.num_actions)[1] for i in range(200)]

    assert rollout(7) == rollout(7)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py tests/test_envs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dqn_ablation'`

- [ ] **Step 4: Write `dqn_ablation/envs.py`**

```python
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
        self._env = Environment(
            game,
            sticky_action_prob=sticky_action_prob,
            random_seed=seed,
        )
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
```

- [ ] **Step 5: Write `dqn_ablation/config.py`**

```python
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
```

Also create an empty `dqn_ablation/__init__.py`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py tests/test_envs.py -v`
Expected: PASS (15 tests)

- [ ] **Step 7: Commit**

```bash
git add requirements.txt dqn_ablation/ tests/
git commit -m "feat: add MinAtar env wrapper and seven ablation configs"
```

---

### Task 2: Q-network with optional dueling head and noisy layers

**Files:**
- Create: `dqn_ablation/networks.py`
- Test: `tests/test_networks.py`

**Interfaces:**
- Consumes: `AblationConfig` from Task 1.
- Produces:
  - `NoisyLinear(in_features: int, out_features: int, sigma_init: float = 0.5)`, an `nn.Module` with `.reset_noise()` and standard `.forward(x)`. Deterministic (mean weights only) when `self.training is False`.
  - `QNetwork(obs_shape: tuple[int, int, int], num_actions: int, dueling: bool, noisy: bool)`, an `nn.Module` with `.forward(x) -> Tensor[batch, num_actions]` and `.reset_noise()` (a no-op when `noisy=False`).

- [ ] **Step 1: Write the failing tests**

`tests/test_networks.py`:

```python
import torch
from dqn_ablation.networks import NoisyLinear, QNetwork

OBS = (4, 10, 10)
NA = 6


def test_qnetwork_output_shape():
    net = QNetwork(OBS, NA, dueling=False, noisy=False)
    out = net(torch.zeros(8, *OBS))
    assert out.shape == (8, NA)


def test_dueling_network_output_shape():
    net = QNetwork(OBS, NA, dueling=True, noisy=False)
    out = net(torch.zeros(8, *OBS))
    assert out.shape == (8, NA)


def test_dueling_head_reduces_to_value_when_advantages_constant():
    """With A(s, .) identical for every action, Q(s, a) must equal V(s)
    for all a, because the mean-subtraction cancels the advantage."""
    net = QNetwork(OBS, NA, dueling=True, noisy=False)
    with torch.no_grad():
        net.advantage[-1].weight.zero_()
        net.advantage[-1].bias.fill_(3.0)    # constant advantage
        net.value[-1].weight.zero_()
        net.value[-1].bias.fill_(1.5)        # V(s) = 1.5
    out = net(torch.zeros(2, *OBS))
    assert torch.allclose(out, torch.full((2, NA), 1.5), atol=1e-5)


def test_noisy_linear_is_deterministic_in_eval_mode():
    layer = NoisyLinear(16, 8)
    layer.eval()
    x = torch.randn(4, 16)
    assert torch.allclose(layer(x), layer(x))


def test_noisy_linear_varies_in_train_mode_after_reset_noise():
    layer = NoisyLinear(16, 8)
    layer.train()
    x = torch.randn(4, 16)
    a = layer(x)
    layer.reset_noise()
    b = layer(x)
    assert not torch.allclose(a, b)


def test_noisy_linear_eval_equals_mean_weights():
    layer = NoisyLinear(16, 8)
    layer.eval()
    x = torch.randn(4, 16)
    expected = torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu)
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_noisy_sigma_parameters_receive_gradient():
    layer = NoisyLinear(16, 8)
    layer.train()
    layer(torch.randn(4, 16)).sum().backward()
    assert layer.weight_sigma.grad is not None
    assert layer.weight_sigma.grad.abs().sum() > 0


def test_noisy_qnetwork_reset_noise_changes_output():
    net = QNetwork(OBS, NA, noisy=True, dueling=False)
    net.train()
    x = torch.zeros(2, *OBS)
    a = net(x)
    net.reset_noise()
    assert not torch.allclose(a, net(x))


def test_non_noisy_qnetwork_reset_noise_is_noop():
    net = QNetwork(OBS, NA, noisy=False, dueling=False)
    net.train()
    x = torch.zeros(2, *OBS)
    a = net(x)
    net.reset_noise()
    assert torch.allclose(a, net(x))


def test_six_channel_input_works():
    net = QNetwork((6, 10, 10), NA, dueling=True, noisy=True)
    assert net(torch.zeros(3, 6, 10, 10)).shape == (3, NA)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_networks.py -v`
Expected: FAIL — `No module named 'dqn_ablation.networks'`

- [ ] **Step 3: Write `dqn_ablation/networks.py`**

```python
"""Q-network whose structure is switched by the ablation flags.

One class covers all four structural combinations (plain/dueling x
plain/noisy) so that no configuration gets its own code path.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy layer (Fortunato et al., 2018).

    Factorised rather than independent noise: it needs p + q noise samples
    instead of p * q, which matters because reset_noise() is called every
    training step.
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        self.register_buffer("eps_in", torch.zeros(in_features))
        self.register_buffer("eps_out", torch.zeros(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-bound, bound)
        self.bias_mu.data.uniform_(-bound, bound)
        self.weight_sigma.data.fill_(self.sigma_init * bound)
        self.bias_sigma.data.fill_(self.sigma_init * bound)

    @staticmethod
    def _scale(size: int, device: torch.device) -> torch.Tensor:
        x = torch.randn(size, device=device)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self) -> None:
        device = self.weight_mu.device
        self.eps_in.copy_(self._scale(self.in_features, device))
        self.eps_out.copy_(self._scale(self.out_features, device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return F.linear(x, self.weight_mu, self.bias_mu)
        weight = self.weight_mu + self.weight_sigma * torch.outer(self.eps_out, self.eps_in)
        bias = self.bias_mu + self.bias_sigma * self.eps_out
        return F.linear(x, weight, bias)


class QNetwork(nn.Module):
    """MinAtar reference architecture: one 3x3 conv with 16 filters, then a
    128-unit hidden layer, then either a single Q head or a dueling pair."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        num_actions: int,
        dueling: bool = False,
        noisy: bool = False,
    ):
        super().__init__()
        channels, height, width = obs_shape
        self.dueling = dueling
        self.noisy = noisy

        self.conv = nn.Conv2d(channels, 16, kernel_size=3, stride=1)
        conv_out = 16 * (height - 2) * (width - 2)

        linear = (lambda i, o: NoisyLinear(i, o)) if noisy else (lambda i, o: nn.Linear(i, o))

        if dueling:
            self.advantage = nn.Sequential(linear(conv_out, 128), nn.ReLU(),
                                           linear(128, num_actions))
            self.value = nn.Sequential(linear(conv_out, 128), nn.ReLU(),
                                       linear(128, 1))
        else:
            self.head = nn.Sequential(linear(conv_out, 128), nn.ReLU(),
                                      linear(128, num_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = F.relu(self.conv(x)).flatten(start_dim=1)
        if not self.dueling:
            return self.head(features)
        advantage = self.advantage(features)
        value = self.value(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def reset_noise(self) -> None:
        if not self.noisy:
            return
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_networks.py -v`
Expected: PASS (10 tests)

- [ ] **Step 5: Commit**

```bash
git add dqn_ablation/networks.py tests/test_networks.py
git commit -m "feat: add Q-network with optional dueling head and noisy layers"
```

---

### Task 3: Uniform replay buffer and n-step transition wrapper

**Files:**
- Create: `dqn_ablation/replay.py`
- Test: `tests/test_replay.py`, `tests/test_nstep.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `Transition` NamedTuple: `obs, action, reward, next_obs, done` (numpy scalars/arrays).
  - `Batch` NamedTuple: `obs, actions, rewards, next_obs, dones, weights, indices` (numpy arrays; `weights` is all-ones and `indices` is the sampled index array for uniform replay).
  - `UniformReplay(capacity: int, obs_shape: tuple, rng: np.random.Generator)` with `.add(obs, action, reward, next_obs, done)`, `.sample(batch_size) -> Batch`, `.update_priorities(indices, td_errors)` (a no-op), `__len__`, and `.state_dict()` / `.load_state_dict(d)`.
  - `NStepBuffer(n: int, gamma: float)` with `.push(obs, action, reward, next_obs, done) -> list[Transition]` returning zero or more ready n-step transitions, and `.flush() -> list[Transition]` for episode end.

- [ ] **Step 1: Write the failing tests**

`tests/test_nstep.py`:

```python
import numpy as np
from dqn_ablation.replay import NStepBuffer

GAMMA = 0.9


def obs(i):
    return np.full((1, 2, 2), float(i), dtype=np.float32)


def test_emits_nothing_until_n_transitions_seen():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    assert buf.push(obs(0), 0, 1.0, obs(1), False) == []
    assert buf.push(obs(1), 1, 1.0, obs(2), False) == []
    out = buf.push(obs(2), 2, 1.0, obs(3), False)
    assert len(out) == 1


def test_three_step_return_is_discounted_sum():
    """Hand-computed: r = 1 + 0.9*2 + 0.81*3 = 1 + 1.8 + 2.43 = 5.23"""
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), False)
    buf.push(obs(1), 1, 2.0, obs(2), False)
    out = buf.push(obs(2), 2, 3.0, obs(3), False)
    assert len(out) == 1
    t = out[0]
    assert np.isclose(t.reward, 5.23)
    assert t.action == 0                       # action of the FIRST transition
    assert np.allclose(t.obs, obs(0))
    assert np.allclose(t.next_obs, obs(3))     # state n steps later
    assert t.done is False


def test_n_equals_one_passes_transitions_through_unchanged():
    buf = NStepBuffer(n=1, gamma=GAMMA)
    out = buf.push(obs(0), 2, 1.5, obs(1), False)
    assert len(out) == 1
    assert np.isclose(out[0].reward, 1.5)
    assert out[0].action == 2


# Review Focus item 3: n-step must not bootstrap across an episode boundary.
def test_terminal_flush_emits_shorter_horizons_marked_done():
    """Episode ends after 2 transitions with n=3. Both must be emitted with
    done=True so the training loop does not bootstrap past termination."""
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), False)
    out = buf.push(obs(1), 1, 2.0, obs(2), True)
    out = out + buf.flush()
    assert len(out) == 2
    assert all(t.done is True for t in out)
    # First: 1 + 0.9*2 = 2.8   Second: 2.0
    assert np.isclose(out[0].reward, 2.8)
    assert np.isclose(out[1].reward, 2.0)


def test_buffer_is_empty_after_flush():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), True)
    buf.flush()
    assert buf.flush() == []


def test_new_episode_after_flush_does_not_mix_states():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 5.0, obs(1), True)
    buf.flush()
    buf.push(obs(10), 0, 1.0, obs(11), False)
    buf.push(obs(11), 1, 1.0, obs(12), False)
    out = buf.push(obs(12), 2, 1.0, obs(13), False)
    assert np.allclose(out[0].obs, obs(10))    # not obs(0) from the old episode
```

`tests/test_replay.py`:

```python
import numpy as np
import pytest
from dqn_ablation.replay import UniformReplay

OBS_SHAPE = (1, 2, 2)


def make_buffer(capacity=10, seed=0):
    return UniformReplay(capacity, OBS_SHAPE, np.random.default_rng(seed))


def obs(i):
    return np.full(OBS_SHAPE, float(i), dtype=np.float32)


def fill(buf, n, start=0):
    for i in range(start, start + n):
        buf.add(obs(i), i % 3, float(i), obs(i + 1), False)


def test_length_tracks_additions():
    buf = make_buffer()
    assert len(buf) == 0
    fill(buf, 4)
    assert len(buf) == 4


def test_capacity_caps_length_at_wraparound():
    buf = make_buffer(capacity=5)
    fill(buf, 12)
    assert len(buf) == 5


def test_wraparound_overwrites_oldest_first():
    buf = make_buffer(capacity=3)
    fill(buf, 5)                       # obs 0..4, keeps 2, 3, 4
    batch = buf.sample(3)
    kept = sorted(float(o.flat[0]) for o in batch.obs)
    assert kept == [2.0, 3.0, 4.0]


def test_sample_shapes():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    batch = buf.sample(8)
    assert batch.obs.shape == (8, *OBS_SHAPE)
    assert batch.next_obs.shape == (8, *OBS_SHAPE)
    assert batch.actions.shape == (8,)
    assert batch.rewards.shape == (8,)
    assert batch.dones.shape == (8,)
    assert batch.weights.shape == (8,)
    assert batch.indices.shape == (8,)


def test_uniform_weights_are_all_ones():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    assert np.allclose(buf.sample(8).weights, 1.0)


def test_update_priorities_is_a_noop_for_uniform():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    batch = buf.sample(4)
    buf.update_priorities(batch.indices, np.ones(4))   # must not raise


def test_transitions_stay_aligned():
    """obs i must always arrive alongside reward i and next_obs i+1."""
    buf = make_buffer(capacity=50)
    fill(buf, 50)
    batch = buf.sample(16)
    for o, r, n in zip(batch.obs, batch.rewards, batch.next_obs):
        i = float(o.flat[0])
        assert np.isclose(r, i)
        assert np.isclose(float(n.flat[0]), i + 1)


def test_state_dict_roundtrip_preserves_contents():
    buf = make_buffer(capacity=10, seed=1)
    fill(buf, 7)
    restored = make_buffer(capacity=10, seed=1)
    restored.load_state_dict(buf.state_dict())
    assert len(restored) == len(buf)
    a, b = buf.sample(5), restored.sample(5)
    assert np.allclose(a.obs, b.obs)


def test_sampling_from_empty_buffer_raises():
    with pytest.raises(ValueError):
        make_buffer().sample(4)


def test_storage_is_uint8_but_samples_are_float32():
    """uint8 storage keeps a 100K buffer at 80 MB instead of 320 MB, which
    is what makes checkpoints small enough to move between Kaggle sessions.
    The network must still receive float32."""
    buf = make_buffer(capacity=8)
    fill(buf, 8)
    assert buf._obs.dtype == np.uint8
    batch = buf.sample(4)
    assert batch.obs.dtype == np.float32
    assert batch.next_obs.dtype == np.float32


def test_binary_observations_survive_the_uint8_roundtrip():
    """MinAtar states are boolean planes, so uint8 storage must be lossless."""
    buf = make_buffer(capacity=4)
    original = np.zeros(OBS_SHAPE, dtype=np.float32)
    original[0, 0, 1] = 1.0
    original[0, 1, 0] = 1.0
    buf.add(original, 0, 0.0, original, False)
    assert np.array_equal(buf.sample(1).obs[0], original)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_replay.py tests/test_nstep.py -v`
Expected: FAIL — `No module named 'dqn_ablation.replay'`

- [ ] **Step 3: Write `dqn_ablation/replay.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_replay.py tests/test_nstep.py -v`
Expected: PASS (18 tests)

- [ ] **Step 5: Commit**

```bash
git add dqn_ablation/replay.py tests/test_replay.py tests/test_nstep.py
git commit -m "feat: add uniform replay buffer and n-step transition wrapper"
```

---

### Task 4: Prioritized experience replay

**Files:**
- Modify: `dqn_ablation/replay.py` (append `SumTree` and `PrioritizedReplay`)
- Test: `tests/test_per.py`

**Interfaces:**
- Consumes: `Batch`, `UniformReplay` from Task 3.
- Produces:
  - `SumTree(capacity: int)` with `.set(index, priority)`, `.total() -> float`, `.find(prefix_sum) -> int`, `.max_priority() -> float`.
  - `PrioritizedReplay(capacity, obs_shape, rng, alpha: float = 0.5, eps: float = 1e-6)` — same interface as `UniformReplay` plus `.set_beta(beta: float)`. Subclasses `UniformReplay`.

- [ ] **Step 1: Write the failing tests**

`tests/test_per.py`:

```python
import numpy as np
import pytest
from dqn_ablation.replay import PrioritizedReplay, SumTree

OBS_SHAPE = (1, 2, 2)


def obs(i):
    return np.full(OBS_SHAPE, float(i), dtype=np.float32)


def make_buffer(capacity=16, seed=0, alpha=0.5):
    return PrioritizedReplay(capacity, OBS_SHAPE, np.random.default_rng(seed), alpha=alpha)


def fill(buf, n):
    for i in range(n):
        buf.add(obs(i), i % 3, float(i), obs(i + 1), False)


# --- SumTree -------------------------------------------------------------

def test_sumtree_total_is_sum_of_priorities():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        tree.set(i, p)
    assert np.isclose(tree.total(), 10.0)


def test_sumtree_find_returns_correct_interval():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        tree.set(i, p)
    # Cumulative boundaries: [0,1) -> 0, [1,3) -> 1, [3,6) -> 2, [6,10) -> 3
    assert tree.find(0.5) == 0
    assert tree.find(2.0) == 1
    assert tree.find(4.0) == 2
    assert tree.find(9.9) == 3


def test_sumtree_set_updates_total():
    tree = SumTree(4)
    tree.set(0, 5.0)
    tree.set(0, 2.0)
    assert np.isclose(tree.total(), 2.0)


def test_sumtree_max_priority():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 7.0, 3.0, 2.0]):
        tree.set(i, p)
    assert np.isclose(tree.max_priority(), 7.0)


# --- Sampling distribution ----------------------------------------------

def test_sampling_follows_priorities():
    """Index 0 gets priority 9, index 1 gets priority 1 (alpha=1), so index 0
    should be drawn roughly 9x as often."""
    buf = make_buffer(capacity=2, alpha=1.0)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    buf.add(obs(1), 0, 0.0, obs(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([9.0, 1.0]))

    counts = np.zeros(2)
    for _ in range(400):
        for idx in buf.sample(8).indices:
            counts[idx] += 1
    ratio = counts[0] / counts[1]
    assert 6.0 < ratio < 13.0, f"ratio {ratio} not near 9"


def test_new_transitions_get_max_priority():
    """Unseen transitions must be sampled at least once, so they enter with
    the current maximum priority rather than zero."""
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 4)
    buf.update_priorities(np.array([0, 1, 2, 3]), np.array([0.1, 0.1, 0.1, 0.1]))
    buf.add(obs(99), 0, 0.0, obs(100), False)
    seen = set()
    for _ in range(100):
        seen.update(buf.sample(4).indices.tolist())
    assert 4 in seen


# --- Importance sampling weights ----------------------------------------

def test_is_weights_are_positive_and_normalized_to_one_max():
    buf = make_buffer(capacity=16, alpha=1.0)
    fill(buf, 16)
    buf.update_priorities(np.arange(16), np.linspace(0.1, 5.0, 16))
    buf.set_beta(0.6)
    weights = buf.sample(16).weights
    assert np.all(weights > 0)
    assert np.isclose(weights.max(), 1.0)


def test_higher_priority_gets_lower_is_weight():
    """IS weights correct for the bias that priority sampling introduces, so
    the most-sampled transition must be down-weighted the most."""
    buf = make_buffer(capacity=2, alpha=1.0)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    buf.add(obs(1), 0, 0.0, obs(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([9.0, 1.0]))
    buf.set_beta(1.0)
    batch = buf.sample(64)
    w_high = batch.weights[batch.indices == 0]
    w_low = batch.weights[batch.indices == 1]
    assert w_high.max() < w_low.max()


def test_beta_zero_gives_uniform_weights():
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.linspace(0.1, 5.0, 8))
    buf.set_beta(0.0)
    assert np.allclose(buf.sample(8).weights, 1.0)


# --- Review Focus item 2: degenerate buffer states ----------------------

def test_sampling_with_single_transition_does_not_crash():
    buf = make_buffer(capacity=8)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    batch = buf.sample(4)
    assert batch.obs.shape == (4, *OBS_SHAPE)
    assert np.all(batch.indices == 0)


def test_all_zero_td_errors_do_not_produce_zero_total_priority():
    """A zero-priority tree would divide by zero when sampling. The epsilon
    floor must keep every priority strictly positive."""
    buf = make_buffer(capacity=8)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.zeros(8))
    assert buf.tree.total() > 0
    batch = buf.sample(4)              # must not raise or hang
    assert np.all(np.isfinite(batch.weights))


def test_sampling_from_empty_prioritized_buffer_raises():
    with pytest.raises(ValueError):
        make_buffer().sample(4)


def test_sampled_indices_always_within_current_size():
    buf = make_buffer(capacity=64)
    fill(buf, 5)
    for _ in range(50):
        assert np.all(buf.sample(8).indices < 5)


def test_negative_td_errors_are_handled_as_magnitudes():
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.full(8, -4.0))
    assert buf.tree.total() > 0
    assert np.all(np.isfinite(buf.sample(4).weights))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_per.py -v`
Expected: FAIL — `cannot import name 'SumTree'`

- [ ] **Step 3: Append `SumTree` and `PrioritizedReplay` to `dqn_ablation/replay.py`**

```python
class SumTree:
    """Fixed-size binary tree whose internal nodes hold the sum of their
    children, giving O(log n) proportional sampling and priority updates.

    Leaves occupy indices [capacity, 2*capacity) of a flat array.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._nodes = np.zeros(2 * capacity, dtype=np.float64)

    def set(self, index: int, priority: float) -> None:
        i = index + self.capacity
        self._nodes[i] = priority
        i //= 2
        while i >= 1:
            self._nodes[i] = self._nodes[2 * i] + self._nodes[2 * i + 1]
            i //= 2

    def total(self) -> float:
        return float(self._nodes[1])

    def max_priority(self) -> float:
        return float(self._nodes[self.capacity:].max())

    def find(self, prefix_sum: float) -> int:
        """Smallest leaf index whose cumulative priority exceeds prefix_sum."""
        i = 1
        while i < self.capacity:
            left = 2 * i
            if prefix_sum < self._nodes[left]:
                i = left
            else:
                prefix_sum -= self._nodes[left]
                i = left + 1
        return i - self.capacity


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
        indices = np.clip(indices, 0, self._size - 1)

        leaf_priorities = np.array(
            [self.tree._nodes[i + self.tree.capacity] for i in indices], dtype=np.float64
        )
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_per.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Run the whole suite to check nothing regressed**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (all tests from Tasks 1-4)

- [ ] **Step 6: Commit**

```bash
git add dqn_ablation/replay.py tests/test_per.py
git commit -m "feat: add prioritized experience replay with sum tree"
```

---

### Task 5: Agent — action selection and loss computation

**Files:**
- Create: `dqn_ablation/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `AblationConfig` (Task 1), `QNetwork` (Task 2), `Batch`/buffer classes (Tasks 3-4).
- Produces:
  - `DQNAgent(config: AblationConfig, obs_shape: tuple, num_actions: int, device: torch.device, rng: np.random.Generator)`.
  - `.act(obs: np.ndarray, epsilon: float) -> int`
  - `.compute_loss(batch: Batch) -> tuple[torch.Tensor, np.ndarray]` returning scalar loss and per-sample absolute TD errors.
  - `.learn(batch: Batch) -> tuple[float, np.ndarray]` — loss backward plus optimizer step; returns loss value and TD errors.
  - `.sync_target() -> None`
  - `.state_dict()` / `.load_state_dict(d)` covering online net, target net, and optimizer.
  - `.make_buffer() -> UniformReplay | PrioritizedReplay` — chooses by `config.per`.

- [ ] **Step 1: Write the failing tests**

`tests/test_agent.py`:

```python
import numpy as np
import torch
from dqn_ablation.agent import DQNAgent
from dqn_ablation.config import CONFIGS
from dqn_ablation.replay import Batch, PrioritizedReplay, UniformReplay

OBS = (4, 10, 10)
NA = 6
DEVICE = torch.device("cpu")


def make_agent(name="base"):
    return DQNAgent(CONFIGS[name], OBS, NA, DEVICE, np.random.default_rng(0))


def make_batch(size=8, reward=1.0, done=0.0):
    return Batch(
        obs=np.zeros((size, *OBS), dtype=np.float32),
        actions=np.zeros(size, dtype=np.int64),
        rewards=np.full(size, reward, dtype=np.float32),
        next_obs=np.zeros((size, *OBS), dtype=np.float32),
        dones=np.full(size, done, dtype=np.float32),
        weights=np.ones(size, dtype=np.float32),
        indices=np.arange(size, dtype=np.int64),
    )


def test_act_returns_valid_action():
    agent = make_agent()
    action = agent.act(np.zeros(OBS, dtype=np.float32), epsilon=0.0)
    assert 0 <= action < NA


def test_epsilon_one_explores_more_than_one_action():
    agent = make_agent()
    obs = np.zeros(OBS, dtype=np.float32)
    actions = {agent.act(obs, epsilon=1.0) for _ in range(200)}
    assert len(actions) > 1


def test_epsilon_zero_is_deterministic():
    agent = make_agent()
    obs = np.zeros(OBS, dtype=np.float32)
    assert len({agent.act(obs, epsilon=0.0) for _ in range(20)}) == 1


def test_per_config_builds_prioritized_buffer():
    assert isinstance(make_agent("per").make_buffer(), PrioritizedReplay)


def test_base_config_builds_uniform_buffer():
    buf = make_agent("base").make_buffer()
    assert isinstance(buf, UniformReplay)
    assert not isinstance(buf, PrioritizedReplay)


def test_loss_is_scalar_and_td_errors_are_per_sample():
    agent = make_agent()
    loss, td = agent.compute_loss(make_batch(8))
    assert loss.shape == ()
    assert td.shape == (8,)
    assert np.all(td >= 0)


def test_terminal_transitions_do_not_bootstrap():
    """With done=1 the target is exactly the reward, so a zero-reward
    terminal batch against a zeroed network gives zero loss."""
    agent = make_agent()
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
    loss, td = agent.compute_loss(make_batch(4, reward=0.0, done=1.0))
    assert np.allclose(td, 0.0, atol=1e-6)
    assert loss.item() < 1e-6


def test_nonterminal_target_includes_discounted_bootstrap():
    """Zeroed network means Q = 0 everywhere, so target = reward + gamma*0,
    and the TD error equals the reward."""
    agent = make_agent()
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
    _, td = agent.compute_loss(make_batch(4, reward=2.0, done=0.0))
    assert np.allclose(td, 2.0, atol=1e-5)


def test_nstep_config_discounts_by_gamma_to_the_n():
    """n=3 must bootstrap with gamma**3. With a target net that outputs a
    constant c, target = r + gamma**3 * c."""
    agent = make_agent("nstep")
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
        # Bias the target net's final layer to output 10 for every action.
        agent.target.head[-1].bias.fill_(10.0)
    _, td = agent.compute_loss(make_batch(4, reward=1.0, done=0.0))
    expected = 1.0 + (0.99 ** 3) * 10.0
    assert np.allclose(td, expected, atol=1e-4)


def test_learn_changes_parameters():
    agent = make_agent()
    before = agent.online.head[-1].weight.detach().clone()
    agent.learn(make_batch(16, reward=5.0))
    assert not torch.allclose(before, agent.online.head[-1].weight)


def test_learn_does_not_change_target_network():
    agent = make_agent()
    before = agent.target.head[-1].weight.detach().clone()
    agent.learn(make_batch(16, reward=5.0))
    assert torch.allclose(before, agent.target.head[-1].weight)


def test_sync_target_copies_online_weights():
    agent = make_agent()
    agent.learn(make_batch(16, reward=5.0))
    agent.sync_target()
    for online, target in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.allclose(online, target)


def test_is_weights_scale_the_loss():
    """Halving every importance-sampling weight must halve the loss."""
    agent = make_agent("per")
    batch = make_batch(8, reward=3.0)
    full, _ = agent.compute_loss(batch)
    halved, _ = agent.compute_loss(batch._replace(weights=batch.weights * 0.5))
    assert np.isclose(halved.item(), full.item() * 0.5, rtol=1e-4)


def test_state_dict_roundtrip_preserves_predictions():
    a, b = make_agent(), make_agent()
    a.learn(make_batch(16, reward=5.0))
    b.load_state_dict(a.state_dict())
    obs = torch.zeros(1, *OBS)
    a.online.eval(); b.online.eval()
    with torch.no_grad():
        assert torch.allclose(a.online(obs), b.online(obs))


def test_all_seven_configs_construct_and_compute_loss():
    for name in CONFIGS:
        agent = make_agent(name)
        loss, td = agent.compute_loss(make_batch(8))
        assert np.isfinite(loss.item()), name
        assert np.all(np.isfinite(td)), name
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_agent.py -v`
Expected: FAIL — `No module named 'dqn_ablation.agent'`

- [ ] **Step 3: Write `dqn_ablation/agent.py`**

```python
"""The agent: action selection, target computation, and the update step.

Every ablation flag is consumed here or in networks.py, and nowhere else.
`double` and `nstep` change how the target is formed; `per` changes how the
loss is weighted and feeds TD errors back as priorities.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import AblationConfig
from .networks import QNetwork
from .replay import Batch, PrioritizedReplay, UniformReplay


class DQNAgent:
    def __init__(
        self,
        config: AblationConfig,
        obs_shape: tuple[int, int, int],
        num_actions: int,
        device: torch.device,
        rng: np.random.Generator,
    ):
        self.config = config
        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.device = device
        self.rng = rng

        def build() -> QNetwork:
            return QNetwork(obs_shape, num_actions,
                            dueling=config.dueling, noisy=config.noisy).to(device)

        self.online = build()
        self.target = build()
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr)

    def make_buffer(self) -> UniformReplay | PrioritizedReplay:
        if self.config.per:
            return PrioritizedReplay(
                self.config.buffer_capacity, self.obs_shape, self.rng,
                alpha=self.config.per_alpha,
            )
        return UniformReplay(self.config.buffer_capacity, self.obs_shape, self.rng)

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.config.uses_epsilon and self.rng.random() < epsilon:
            return int(self.rng.integers(self.num_actions))
        self.online.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            action = int(self.online(x).argmax(dim=1).item())
        self.online.train()
        return action

    def _targets(self, batch: Batch) -> torch.Tensor:
        rewards = torch.as_tensor(batch.rewards, device=self.device)
        dones = torch.as_tensor(batch.dones, device=self.device)
        next_obs = torch.as_tensor(batch.next_obs, device=self.device)

        with torch.no_grad():
            next_q_target = self.target(next_obs)
            if self.config.double:
                # Select with the online net, evaluate with the target net.
                best = self.online(next_obs).argmax(dim=1, keepdim=True)
                bootstrap = next_q_target.gather(1, best).squeeze(1)
            else:
                bootstrap = next_q_target.max(dim=1).values
        # n-step returns already carry gamma^0..gamma^(n-1); the bootstrap
        # therefore lands n steps away and discounts by gamma**n.
        discount = self.config.gamma ** self.config.nstep
        return rewards + discount * bootstrap * (1.0 - dones)

    def compute_loss(self, batch: Batch) -> tuple[torch.Tensor, np.ndarray]:
        obs = torch.as_tensor(batch.obs, device=self.device)
        actions = torch.as_tensor(batch.actions, device=self.device).unsqueeze(1)
        weights = torch.as_tensor(batch.weights, device=self.device)

        predicted = self.online(obs).gather(1, actions).squeeze(1)
        targets = self._targets(batch)

        td_errors = targets - predicted
        # Huber on the per-sample error, then weighted by the IS weights.
        elementwise = F.smooth_l1_loss(predicted, targets, reduction="none")
        loss = (elementwise * weights).mean()
        return loss, td_errors.detach().abs().cpu().numpy()

    def learn(self, batch: Batch) -> tuple[float, np.ndarray]:
        if self.config.noisy:
            self.online.reset_noise()
            self.target.reset_noise()
        loss, td_errors = self.compute_loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.item()), td_errors

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

    def state_dict(self) -> dict:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, d: dict) -> None:
        self.online.load_state_dict(d["online"])
        self.target.load_state_dict(d["target"])
        self.optimizer.load_state_dict(d["optimizer"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_agent.py -v`
Expected: PASS (15 tests)

Note: `test_nstep_config_discounts_by_gamma_to_the_n` reaches into `agent.target.head[-1]`, which exists only for non-dueling configs. The `nstep` config is non-dueling, so this is correct — do not generalize it.

- [ ] **Step 5: Commit**

```bash
git add dqn_ablation/agent.py tests/test_agent.py
git commit -m "feat: add DQN agent with double, dueling, PER, and n-step support"
```

---

### Task 6: Training loop with checkpoint, resume, and CSV logging

**Files:**
- Create: `dqn_ablation/evaluate.py`, `dqn_ablation/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5.
- Produces:
  - `evaluate(agent: DQNAgent, game: str, seed: int, episodes: int) -> float` — mean undiscounted return over greedy episodes.
  - `run_id(config_name: str, game: str, seed: int) -> str` returning `f"{config_name}__{game}__seed{seed}"`.
  - `train(config, game, seed, budget, outdir: Path, device, session_limit: int | None = None) -> Path` returning the path to the run's CSV. Resumes automatically if a checkpoint exists. `session_limit` caps how many steps this invocation performs; the run checkpoints and returns without a `DONE` marker, so the next invocation resumes. This is how a Kaggle session stops cleanly before its 12-hour cutoff, and how the resume tests simulate interruption.
  - CSV schema, written to `outdir/<run_id>/log.csv`: `step,eval_return,loss,epsilon,elapsed_seconds`.
  - On completion, `DONE` is written and `checkpoint.pt` is deleted.

- [ ] **Step 1: Write the failing tests**

`tests/test_train.py`:

```python
import csv
from pathlib import Path

import numpy as np
import torch
from dqn_ablation.config import CONFIGS, AblationConfig
from dqn_ablation.train import run_id, train

DEVICE = torch.device("cpu")


def tiny(name="base", **kw):
    """A config small enough to train in seconds."""
    base = CONFIGS[name]
    return AblationConfig(
        name=base.name, double=base.double, dueling=base.dueling,
        per=base.per, nstep=base.nstep, noisy=base.noisy,
        buffer_capacity=2_000, learn_start=100, target_sync=50,
        eval_every=250, eval_episodes=2, checkpoint_every=500,
        eps_decay_steps=500, **kw,
    )


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_run_id_format():
    assert run_id("base", "breakout", 1) == "base__breakout__seed1"


def test_train_writes_csv_with_expected_columns(tmp_path):
    csv_path = train(tiny(), "breakout", seed=1, budget=600,
                     outdir=tmp_path, device=DEVICE)
    rows = read_csv(csv_path)
    assert rows
    assert set(rows[0]) == {"step", "eval_return", "loss", "epsilon", "elapsed_seconds"}


def test_eval_rows_appear_at_eval_interval(tmp_path):
    csv_path = train(tiny(), "breakout", seed=1, budget=1000,
                     outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(csv_path)]
    assert steps == [250, 500, 750, 1000]


def test_session_limit_leaves_a_checkpoint_and_no_done_marker(tmp_path):
    """An interrupted run must be resumable: checkpoint present, DONE absent."""
    train(tiny(), "breakout", seed=1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    run_dir = tmp_path / run_id("base", "breakout", 1)
    assert (run_dir / "checkpoint.pt").exists()
    assert not (run_dir / "DONE").exists()


def test_completed_run_is_marked_done_and_checkpoint_removed(tmp_path):
    """The CSV is the deliverable; the checkpoint is scratch space. Leaving
    42 of them behind would be gigabytes of dead weight between sessions."""
    train(tiny(), "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    run_dir = tmp_path / run_id("base", "breakout", 1)
    assert (run_dir / "DONE").exists()
    assert not (run_dir / "checkpoint.pt").exists()


def test_rerunning_a_finished_run_is_a_noop(tmp_path):
    cfg = tiny()
    path = train(cfg, "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    first = read_csv(path)
    train(cfg, "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    assert read_csv(path) == first


# Review Focus item 1: resume must continue the same experiment.
def test_resume_continues_from_checkpoint_step(tmp_path):
    cfg = tiny()
    train(cfg, "breakout", seed=1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    path = train(cfg, "breakout", seed=1, budget=1000, outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(path)]
    assert steps == [250, 500, 750, 1000]


def test_resume_restores_rng_and_training_state(tmp_path):
    """An uninterrupted run and a run interrupted at the halfway point must
    produce identical logs. If they diverge, resume has lost state and every
    interrupted run is silently a different experiment -- which would be
    invisible in the results and fatal to the paper."""
    cfg = tiny()
    whole = read_csv(train(cfg, "breakout", 1, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    split_dir = tmp_path / "split"
    train(cfg, "breakout", 1, budget=1000, session_limit=500,
          outdir=split_dir, device=DEVICE)
    resumed = read_csv(train(cfg, "breakout", 1, budget=1000,
                             outdir=split_dir, device=DEVICE))
    assert [r["step"] for r in whole] == [r["step"] for r in resumed]
    for a, b in zip(whole, resumed):
        assert np.isclose(float(a["eval_return"]), float(b["eval_return"])), \
            f"divergence at step {a['step']}"


def test_resume_across_many_short_sessions_matches_one_long_run(tmp_path):
    """Kaggle may interrupt a run repeatedly. Four resumes must still equal
    one uninterrupted run."""
    cfg = tiny()
    whole = read_csv(train(cfg, "breakout", 1, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    chopped = tmp_path / "chopped"
    for _ in range(4):
        path = train(cfg, "breakout", 1, budget=1000, session_limit=250,
                     outdir=chopped, device=DEVICE)
    resumed = read_csv(path)
    for a, b in zip(whole, resumed):
        assert np.isclose(float(a["eval_return"]), float(b["eval_return"])), \
            f"divergence at step {a['step']}"


# Review Focus item 5: CSV must not duplicate rows after resume.
def test_resume_does_not_duplicate_csv_rows(tmp_path):
    cfg = tiny()
    train(cfg, "breakout", 1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    path = train(cfg, "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(path)]
    assert len(steps) == len(set(steps)), f"duplicate steps: {steps}"


def test_epsilon_decays_and_is_logged(tmp_path):
    path = train(tiny(), "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    eps = [float(r["epsilon"]) for r in read_csv(path)]
    assert eps[0] > eps[-1]
    assert eps[-1] >= CONFIGS["base"].eps_end - 1e-9


def test_noisy_config_logs_zero_epsilon(tmp_path):
    path = train(tiny("noisy"), "breakout", 1, budget=500,
                 outdir=tmp_path, device=DEVICE)
    assert all(float(r["epsilon"]) == 0.0 for r in read_csv(path))


def test_all_seven_configs_run_without_error(tmp_path):
    """Smoke test: every config must survive a short run on both games."""
    for name in CONFIGS:
        for game in ("breakout", "space_invaders"):
            path = train(tiny(name), game, seed=1, budget=300,
                         outdir=tmp_path / f"{name}_{game}", device=DEVICE)
            rows = read_csv(path)
            assert rows, f"{name} on {game} produced no rows"
            assert all(np.isfinite(float(r["eval_return"])) for r in rows)


def test_elapsed_seconds_is_monotonic(tmp_path):
    path = train(tiny(), "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    elapsed = [float(r["elapsed_seconds"]) for r in read_csv(path)]
    assert elapsed == sorted(elapsed)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_train.py -v`
Expected: FAIL — `No module named 'dqn_ablation.train'`

- [ ] **Step 3: Write `dqn_ablation/evaluate.py`**

```python
"""Greedy evaluation.

Evaluation uses a separate environment instance seeded independently of
training, so evaluation never perturbs the training trajectory.
"""
from __future__ import annotations

import numpy as np

from .agent import DQNAgent
from .envs import MinAtarEnv


def evaluate(agent: DQNAgent, game: str, seed: int, episodes: int,
             max_steps: int = 10_000) -> float:
    env = MinAtarEnv(game, seed=seed)
    was_training = agent.online.training
    agent.online.eval()          # NoisyLinear becomes deterministic here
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
```

- [ ] **Step 4: Write `dqn_ablation/train.py`**

```python
"""Training loop with crash-safe checkpointing.

Kaggle and Colab terminate sessions without warning, so a run must be
resumable. The checkpoint carries the agent, the replay buffer, and both RNG
states, which is what makes a resumed run statistically identical to an
uninterrupted one rather than merely similar.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .config import AblationConfig
from .envs import MinAtarEnv
from .evaluate import evaluate
from .replay import NStepBuffer

CSV_COLUMNS = ["step", "eval_return", "loss", "epsilon", "elapsed_seconds"]


def run_id(config_name: str, game: str, seed: int) -> str:
    return f"{config_name}__{game}__seed{seed}"


def _epsilon(config: AblationConfig, step: int) -> float:
    if not config.uses_epsilon:
        return 0.0
    fraction = min(1.0, step / config.eps_decay_steps)
    return config.eps_start + fraction * (config.eps_end - config.eps_start)


def _truncate_csv_after(path: Path, last_step: int) -> None:
    """Drop rows logged after the checkpoint.

    A session can die between a CSV flush and the next checkpoint, leaving
    rows for steps the checkpoint never reached. Replaying those steps would
    duplicate them, so the tail is removed before resuming.
    """
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= last_step]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(
    config: AblationConfig,
    game: str,
    seed: int,
    budget: int,
    outdir: Path,
    device: torch.device,
    session_limit: int | None = None,
) -> Path:
    run_dir = Path(outdir) / run_id(config.name, game, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "log.csv"
    ckpt_path = run_dir / "checkpoint.pt"
    done_path = run_dir / "DONE"

    if done_path.exists():
        return csv_path

    env = MinAtarEnv(game, seed=seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    agent = DQNAgent(config, env.obs_shape, env.num_actions, device, rng)
    buffer = agent.make_buffer()
    nstep = NStepBuffer(config.nstep, config.gamma)

    start_step = 0
    elapsed_offset = 0.0

    if ckpt_path.exists():
        # weights_only=False is required: the checkpoint carries the live
        # MinAtar env, the n-step queue, and RNG state, none of which are
        # tensors. That makes a checkpoint a pickle, so it is only ever safe
        # to load one this pipeline wrote. Never load a checkpoint from an
        # untrusted source, including a Kaggle Dataset someone else shared.
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["agent"])
        buffer.load_state_dict(ckpt["buffer"])
        rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        start_step = int(ckpt["step"])
        elapsed_offset = float(ckpt["elapsed_seconds"])
        env = ckpt["env"]
        obs = ckpt["obs"]
        nstep = ckpt["nstep"]
        _truncate_csv_after(csv_path, start_step)
    else:
        obs = env.reset()

    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()

    def save_checkpoint(step: int, elapsed: float) -> None:
        torch.save({
            "agent": agent.state_dict(),
            "buffer": buffer.state_dict(),
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "step": step,
            "elapsed_seconds": elapsed,
            "env": env,
            "obs": obs,
            "nstep": nstep,
        }, ckpt_path)

    started = time.monotonic()

    def elapsed_now() -> float:
        return elapsed_offset + (time.monotonic() - started)

    recent_losses: list[float] = []

    stop_at = budget
    if session_limit is not None:
        stop_at = min(budget, start_step + session_limit)

    for step in range(start_step + 1, stop_at + 1):
        epsilon = _epsilon(config, step)
        action = agent.act(obs, epsilon)
        next_obs, reward, done = env.step(action)

        ready = nstep.push(obs, action, reward, next_obs, done)
        if done:
            ready = ready + nstep.flush()
        for t in ready:
            buffer.add(t.obs, t.action, t.reward, t.next_obs, t.done)

        obs = env.reset() if done else next_obs

        if step >= config.learn_start and len(buffer) >= config.batch_size:
            if config.per:
                fraction = min(1.0, step / budget)
                buffer.set_beta(
                    config.per_beta_start
                    + fraction * (config.per_beta_end - config.per_beta_start)
                )
            batch = buffer.sample(config.batch_size)
            loss, td_errors = agent.learn(batch)
            buffer.update_priorities(batch.indices, td_errors)
            recent_losses.append(loss)

        if step % config.target_sync == 0:
            agent.sync_target()

        if step % config.eval_every == 0:
            mean_return = evaluate(agent, game, seed + 10_000, config.eval_episodes)
            mean_loss = float(np.mean(recent_losses)) if recent_losses else float("nan")
            recent_losses.clear()
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerow({
                    "step": step,
                    "eval_return": mean_return,
                    "loss": mean_loss,
                    "epsilon": epsilon,
                    "elapsed_seconds": round(elapsed_now(), 2),
                })

        if step % config.checkpoint_every == 0:
            save_checkpoint(step, elapsed_now())

    save_checkpoint(stop_at, elapsed_now())

    if stop_at >= budget:
        done_path.write_text("ok\n")
        # The CSV is the deliverable; the checkpoint only existed to survive
        # interruption. Deleting it on completion keeps the whole 42-run grid
        # small enough to carry between Kaggle sessions as a Dataset.
        ckpt_path.unlink(missing_ok=True)
    return csv_path
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_train.py -v`
Expected: PASS (14 tests). The smoke test over 7 configs x 2 games takes a few minutes on CPU.

- [ ] **Step 6: Run the whole suite**

Run: `.venv/Scripts/python.exe -m pytest tests/ -q`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add dqn_ablation/train.py dqn_ablation/evaluate.py tests/test_train.py
git commit -m "feat: add training loop with crash-safe checkpoint and resume"
```

---

### Task 7: Run manifest and command-line interface

**Files:**
- Create: `dqn_ablation/manifest.py`, `dqn_ablation/cli.py`
- Test: `tests/test_manifest.py`

**Interfaces:**
- Consumes: `CONFIGS` (Task 1), `run_id`/`train` (Task 6).
- Produces:
  - `GAMES: tuple[str, ...] = ("breakout", "space_invaders")`, `SEEDS: tuple[int, ...] = (1, 2, 3)`.
  - `RunSpec` NamedTuple: `config_name: str`, `game: str`, `seed: int`.
  - `all_runs() -> list[RunSpec]` — exactly 42, ordered seed-major so a partial sweep covers every config at seed 1 before starting seed 2.
  - `pending_runs(outdir: Path) -> list[RunSpec]` — those without a `DONE` marker.
  - `summarize(outdir: Path) -> dict[str, int]` with keys `total`, `done`, `pending`.
  - CLI: `python -m dqn_ablation.cli sweep --outdir runs --budget 500000`, `... probe`, `... status --outdir runs`.

- [ ] **Step 1: Write the failing tests**

`tests/test_manifest.py`:

```python
from dqn_ablation.manifest import GAMES, SEEDS, all_runs, pending_runs, summarize
from dqn_ablation.train import run_id


def test_forty_two_runs():
    assert len(all_runs()) == 42


def test_runs_are_unique():
    runs = all_runs()
    assert len({(r.config_name, r.game, r.seed) for r in runs}) == 42


def test_covers_every_config_game_seed_combination():
    runs = {(r.config_name, r.game, r.seed) for r in all_runs()}
    from dqn_ablation.config import CONFIGS
    for name in CONFIGS:
        for game in GAMES:
            for seed in SEEDS:
                assert (name, game, seed) in runs


def test_ordering_is_seed_major():
    """A partial sweep should finish all configs at seed 1 before touching
    seed 2, so an incomplete grid still has full coverage at one seed."""
    runs = all_runs()
    assert all(r.seed == 1 for r in runs[:14])


def test_all_runs_pending_when_outdir_empty(tmp_path):
    assert len(pending_runs(tmp_path)) == 42


def test_done_marker_removes_run_from_pending(tmp_path):
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok\n")
    pending = pending_runs(tmp_path)
    assert len(pending) == 41
    assert target not in pending


def test_summarize_counts(tmp_path):
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok\n")
    assert summarize(tmp_path) == {"total": 42, "done": 1, "pending": 41}


def test_checkpoint_without_done_marker_stays_pending(tmp_path):
    """A half-finished run must be resumed, not skipped."""
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "checkpoint.pt").write_bytes(b"x")
    assert target in pending_runs(tmp_path)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_manifest.py -v`
Expected: FAIL — `No module named 'dqn_ablation.manifest'`

- [ ] **Step 3: Write `dqn_ablation/manifest.py`**

```python
"""The 42-run grid and its completion state.

State lives in the filesystem rather than a database: a run is done when its
DONE marker exists. That survives a session being killed, and it means a new
Kaggle session can work out what is left without coordination.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from .config import CONFIGS
from .train import run_id

GAMES: tuple[str, ...] = ("breakout", "space_invaders")
SEEDS: tuple[int, ...] = (1, 2, 3)


class RunSpec(NamedTuple):
    config_name: str
    game: str
    seed: int


def all_runs() -> list[RunSpec]:
    # Seed-major so that an interrupted sweep still has every config covered
    # at seed 1, which is enough for a preliminary figure.
    return [
        RunSpec(name, game, seed)
        for seed in SEEDS
        for game in GAMES
        for name in CONFIGS
    ]


def is_done(outdir: Path, spec: RunSpec) -> bool:
    marker = Path(outdir) / run_id(spec.config_name, spec.game, spec.seed) / "DONE"
    return marker.exists()


def pending_runs(outdir: Path) -> list[RunSpec]:
    return [spec for spec in all_runs() if not is_done(outdir, spec)]


def summarize(outdir: Path) -> dict[str, int]:
    runs = all_runs()
    done = sum(1 for spec in runs if is_done(outdir, spec))
    return {"total": len(runs), "done": done, "pending": len(runs) - done}
```

- [ ] **Step 4: Write `dqn_ablation/cli.py`**

```python
"""Command-line entry point.

`sweep` is written to be run repeatedly: each invocation picks up whatever is
still pending, so a killed Kaggle session is recovered by running the same
command again.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import CONFIGS
from .manifest import pending_runs, summarize
from .train import train


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_sweep(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    device = _device()
    print(f"device={device}  budget={args.budget}")
    pending = pending_runs(outdir)
    print(f"{len(pending)} runs pending")
    session_started = time.monotonic()
    for i, spec in enumerate(pending, start=1):
        # Stop launching new runs once the session budget is spent, so the
        # notebook exits cleanly instead of being killed by Kaggle's 12-hour
        # cutoff mid-run. Whatever is unfinished stays pending for next time.
        if args.max_hours and (time.monotonic() - session_started) > args.max_hours * 3600:
            print(f"session budget of {args.max_hours}h reached; stopping", flush=True)
            break
        started = time.monotonic()
        print(f"[{i}/{len(pending)}] {spec.config_name} {spec.game} seed{spec.seed}",
              flush=True)
        train(CONFIGS[spec.config_name], spec.game, spec.seed,
              args.budget, outdir, device)
        print(f"    done in {time.monotonic() - started:.0f}s", flush=True)
    print(summarize(outdir))


def cmd_probe(args: argparse.Namespace) -> None:
    """Measure throughput so the grid can be sized from a real number."""
    from .config import AblationConfig

    device = _device()
    print(f"device={device}")
    outdir = Path(args.outdir)
    for name in ("base", "all"):
        base = CONFIGS[name]
        cfg = AblationConfig(
            name=f"probe_{name}", double=base.double, dueling=base.dueling,
            per=base.per, nstep=base.nstep, noisy=base.noisy,
            learn_start=500, eval_every=args.steps, eval_episodes=3,
            checkpoint_every=args.steps, buffer_capacity=20_000,
        )
        started = time.monotonic()
        train(cfg, "breakout", 1, args.steps, outdir, device)
        duration = time.monotonic() - started
        sps = args.steps / duration
        print(f"{name:>6}: {sps:7.1f} steps/sec  "
              f"-> 500K steps = {500_000 / sps / 60:5.1f} min/run  "
              f"-> 42 runs = {42 * 500_000 / sps / 3600:5.1f} h", flush=True)


def cmd_status(args: argparse.Namespace) -> None:
    print(summarize(Path(args.outdir)))


def main() -> None:
    parser = argparse.ArgumentParser(prog="dqn_ablation")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sweep", help="run all pending runs in the grid")
    p.add_argument("--outdir", default="runs")
    p.add_argument("--budget", type=int, default=500_000)
    p.add_argument("--max-hours", type=float, default=None,
                   help="stop launching new runs after this many hours")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("probe", help="measure throughput")
    p.add_argument("--outdir", default="probe_runs")
    p.add_argument("--steps", type=int, default=5_000)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("status", help="show grid completion")
    p.add_argument("--outdir", default="runs")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_manifest.py -v`
Expected: PASS (8 tests)

- [ ] **Step 6: Verify the CLI responds**

Run: `.venv/Scripts/python.exe -m dqn_ablation.cli status --outdir runs`
Expected: `{'total': 42, 'done': 0, 'pending': 42}`

- [ ] **Step 7: Commit**

```bash
git add dqn_ablation/manifest.py dqn_ablation/cli.py tests/test_manifest.py
git commit -m "feat: add run manifest and CLI with sweep, probe, and status"
```

---

### Task 8: Timing probe and grid sizing decision

**Files:**
- Create: `docs/timing-probe.md`

**Interfaces:**
- Consumes: `cmd_probe` (Task 7).
- Produces: a recorded throughput measurement and a confirmed or revised budget. No code.

- [ ] **Step 1: Run the probe locally**

```bash
.venv/Scripts/python.exe -m dqn_ablation.cli probe --steps 5000 --outdir probe_runs
```

Record the reported steps/sec for `base` and `all`.

- [ ] **Step 2: Record the measurement in `docs/timing-probe.md`**

Write a table with columns: platform, config, steps/sec, projected minutes per 500K run, projected hours for 42 runs. Include the local CPU result. Leave a clearly marked empty row for the Kaggle result, to be filled in when the sweep's first session reports its numbers.

- [ ] **Step 3: Apply the sizing rule**

Using the projected total for 42 runs:

- Under 20 hours on Kaggle: keep budget at 500K. No change.
- 20 to 35 hours: keep 500K but run seeds 1 and 2 first; seed 3 only if quota allows. Record that the paper may report 2 seeds.
- Over 35 hours: reduce budget to 250K steps and halve `eps_decay_steps` to 50_000. Record the change in the spec and the probe document.

Write the decision and its justification into `docs/timing-probe.md`.

- [ ] **Step 4: Commit**

```bash
git add docs/timing-probe.md
git commit -m "docs: record timing probe results and grid sizing decision"
```

---

### Task 9: Kaggle sweep notebook

**Files:**
- Create: `notebooks/kaggle_sweep.ipynb`, `README.md`

**Interfaces:**
- Consumes: the CLI (Task 7).
- Produces: a notebook whose cells run top to bottom with no editing, and a README documenting setup, usage, and the AI disclosure the course requires.

- [ ] **Step 1: Write the notebook**

Five cells, in order:

1. **Install.** `!pip install -q minatar` (Kaggle images already carry torch, numpy, matplotlib).
2. **Fetch the code.** `!git clone <repo-url> /kaggle/working/code` with a fallback comment explaining how to upload the folder as a Kaggle Dataset if the repo is private. Then `%cd /kaggle/working/code`.
3. **Restore previous progress.** Copy any `runs/` directory from an attached input dataset into the working directory, so a new session continues rather than restarts. Print `status` output before and after.
4. **Sweep.** `!python -m dqn_ablation.cli sweep --outdir /kaggle/working/runs --budget 500000 --max-hours 11` — the 11-hour cap stops the sweep cleanly before Kaggle's 12-hour session cutoff, so the output is saveable rather than lost.
5. **Report.** Print `status` and list the run directories, so the session output shows exactly what completed.

Add a markdown cell at the top stating: save the session output as a Kaggle Dataset and attach it to the next session as input, which is what makes progress cumulative across sessions.

- [ ] **Step 2: Write `README.md`**

Cover: what the project investigates (one paragraph), setup for local development, how to run the tests, how to run the probe, how to run the sweep locally and on Kaggle, the directory layout, and the AI use disclosure copied verbatim from spec section 10.

- [ ] **Step 3: Verify the notebook is valid JSON and has the expected cells**

Run: `.venv/Scripts/python.exe -c "import json; nb=json.load(open('notebooks/kaggle_sweep.ipynb')); print(len(nb['cells']), 'cells')"`
Expected: prints the cell count without error

- [ ] **Step 4: Commit**

```bash
git add notebooks/kaggle_sweep.ipynb README.md
git commit -m "feat: add Kaggle sweep notebook and README"
```

---

### Task 10: Analysis — figures and tables

**Files:**
- Create: `dqn_ablation/analyze.py`
- Test: `tests/test_analyze.py`

**Interfaces:**
- Consumes: run CSVs produced by Task 6, `all_runs` (Task 7).
- Produces:
  - `load_runs(outdir: Path) -> dict[tuple[str, str, int], np.ndarray]` mapping `(config, game, seed)` to a `(n_evals, 2)` array of `[step, eval_return]`.
  - `normalized_auc(curve: np.ndarray) -> float` — trapezoidal area divided by the step range.
  - `final_score(curve: np.ndarray, tail_fraction: float = 0.1) -> float`
  - `aggregate(runs) -> dict[tuple[str, str], dict]` with keys `auc_mean`, `auc_std`, `final_mean`, `final_std`, `n_seeds`.
  - `component_deltas(agg, game) -> dict[str, float]` — each config's `final_mean` minus `base`'s.
  - `plot_learning_curves(runs, game, out_path)` and `plot_component_deltas(agg, out_path)`.
  - `write_results_table(agg, out_path)` — Markdown table.

- [ ] **Step 1: Write the failing tests**

`tests/test_analyze.py`:

```python
import csv

import numpy as np
import pytest
from dqn_ablation.analyze import (aggregate, component_deltas, final_score,
                                  load_runs, normalized_auc, plot_component_deltas,
                                  plot_learning_curves, write_results_table)
from dqn_ablation.train import CSV_COLUMNS, run_id


def write_run(outdir, config, game, seed, returns, step=100):
    d = outdir / run_id(config, game, seed)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for i, r in enumerate(returns, start=1):
            w.writerow({"step": i * step, "eval_return": r, "loss": 0.1,
                        "epsilon": 0.5, "elapsed_seconds": i})
    (d / "DONE").write_text("ok\n")


def test_load_runs_keys_and_shape(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0, 3.0])
    runs = load_runs(tmp_path)
    assert list(runs) == [("base", "breakout", 1)]
    assert runs[("base", "breakout", 1)].shape == (3, 2)


def test_load_runs_skips_unfinished_runs(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0])
    d = tmp_path / run_id("base", "breakout", 2)
    d.mkdir(parents=True)
    (d / "log.csv").write_text("step,eval_return,loss,epsilon,elapsed_seconds\n")
    runs = load_runs(tmp_path)
    assert ("base", "breakout", 2) not in runs


def test_normalized_auc_of_constant_curve_equals_the_constant():
    curve = np.array([[100, 5.0], [200, 5.0], [300, 5.0]], dtype=float)
    assert np.isclose(normalized_auc(curve), 5.0)


def test_normalized_auc_of_linear_ramp_equals_the_mean():
    curve = np.array([[0, 0.0], [100, 10.0]], dtype=float)
    assert np.isclose(normalized_auc(curve), 5.0)


def test_normalized_auc_rewards_earlier_learning():
    """Two curves with the same endpoint; the faster learner must score
    higher. This is the sample-efficiency metric doing its job."""
    fast = np.array([[0, 0.0], [50, 9.0], [100, 10.0]], dtype=float)
    slow = np.array([[0, 0.0], [50, 1.0], [100, 10.0]], dtype=float)
    assert normalized_auc(fast) > normalized_auc(slow)


def test_final_score_averages_the_tail():
    curve = np.column_stack([np.arange(1, 11) * 100, np.arange(1, 11, dtype=float)])
    assert np.isclose(final_score(curve, tail_fraction=0.2), 9.5)


def test_final_score_uses_at_least_one_point():
    curve = np.array([[100, 4.0]], dtype=float)
    assert np.isclose(final_score(curve, tail_fraction=0.1), 4.0)


def test_aggregate_reports_mean_std_and_seed_count(tmp_path):
    for seed, value in zip((1, 2, 3), (2.0, 4.0, 6.0)):
        write_run(tmp_path, "base", "breakout", seed, [value, value])
    agg = aggregate(load_runs(tmp_path))
    entry = agg[("base", "breakout")]
    assert entry["n_seeds"] == 3
    assert np.isclose(entry["final_mean"], 4.0)
    assert np.isclose(entry["final_std"], np.std([2.0, 4.0, 6.0]))


def test_aggregate_separates_games(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    write_run(tmp_path, "base", "space_invaders", 1, [9.0])
    agg = aggregate(load_runs(tmp_path))
    assert np.isclose(agg[("base", "breakout")]["final_mean"], 1.0)
    assert np.isclose(agg[("base", "space_invaders")]["final_mean"], 9.0)


def test_component_deltas_are_relative_to_base(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [10.0])
    write_run(tmp_path, "double", "breakout", 1, [13.0])
    write_run(tmp_path, "per", "breakout", 1, [7.0])
    deltas = component_deltas(aggregate(load_runs(tmp_path)), "breakout")
    assert np.isclose(deltas["double"], 3.0)
    assert np.isclose(deltas["per"], -3.0)
    assert "base" not in deltas


def test_component_deltas_requires_a_base_run(tmp_path):
    write_run(tmp_path, "double", "breakout", 1, [13.0])
    with pytest.raises(KeyError):
        component_deltas(aggregate(load_runs(tmp_path)), "breakout")


def test_plots_are_written(tmp_path):
    for name in ("base", "double"):
        for seed in (1, 2):
            write_run(tmp_path, name, "breakout", seed, [1.0, 2.0, 3.0])
    runs = load_runs(tmp_path)
    curves = tmp_path / "curves.png"
    deltas = tmp_path / "deltas.png"
    plot_learning_curves(runs, "breakout", curves)
    plot_component_deltas(aggregate(runs), deltas)
    assert curves.stat().st_size > 0
    assert deltas.stat().st_size > 0


def test_results_table_contains_every_config_present(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    write_run(tmp_path, "noisy", "breakout", 1, [2.0])
    out = tmp_path / "results.md"
    write_results_table(aggregate(load_runs(tmp_path)), out)
    text = out.read_text()
    assert "base" in text and "noisy" in text
    assert "|" in text


def test_analysis_handles_runs_with_differing_lengths(tmp_path):
    """Seeds can stop at different eval counts if a budget was revised. The
    aggregate must not crash or silently truncate to the shortest."""
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0, 3.0])
    write_run(tmp_path, "base", "breakout", 2, [1.0, 2.0])
    agg = aggregate(load_runs(tmp_path))
    assert agg[("base", "breakout")]["n_seeds"] == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analyze.py -v`
Expected: FAIL — `No module named 'dqn_ablation.analyze'`

- [ ] **Step 3: Write `dqn_ablation/analyze.py`**

```python
"""Turn run CSVs into the figures and tables the paper reports.

Only runs with a DONE marker are loaded. A partially finished run has a
truncated learning curve, and including it would understate that config.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display on Kaggle or in CI
import matplotlib.pyplot as plt
import numpy as np

from .config import CONFIGS

RunKey = tuple[str, str, int]


def load_runs(outdir: Path) -> dict[RunKey, np.ndarray]:
    runs: dict[RunKey, np.ndarray] = {}
    for run_dir in sorted(Path(outdir).iterdir()):
        if not (run_dir / "DONE").exists():
            continue
        csv_path = run_dir / "log.csv"
        if not csv_path.exists():
            continue
        config_name, game, seed_part = run_dir.name.split("__")
        with open(csv_path, newline="") as f:
            rows = [(float(r["step"]), float(r["eval_return"]))
                    for r in csv.DictReader(f)]
        if not rows:
            continue
        runs[(config_name, game, int(seed_part.removeprefix("seed")))] = np.array(rows)
    return runs


def normalized_auc(curve: np.ndarray) -> float:
    """Trapezoidal area under the learning curve divided by its step range,
    so the result is on the same scale as the return itself."""
    steps, returns = curve[:, 0], curve[:, 1]
    if len(steps) == 1:
        return float(returns[0])
    span = steps[-1] - steps[0]
    if span <= 0:
        return float(returns.mean())
    return float(np.trapezoid(returns, steps) / span)


def final_score(curve: np.ndarray, tail_fraction: float = 0.1) -> float:
    k = max(1, int(round(len(curve) * tail_fraction)))
    return float(curve[-k:, 1].mean())


def aggregate(runs: dict[RunKey, np.ndarray]) -> dict[tuple[str, str], dict]:
    grouped: dict[tuple[str, str], list[np.ndarray]] = {}
    for (config_name, game, _seed), curve in runs.items():
        grouped.setdefault((config_name, game), []).append(curve)

    out: dict[tuple[str, str], dict] = {}
    for key, curves in grouped.items():
        aucs = [normalized_auc(c) for c in curves]
        finals = [final_score(c) for c in curves]
        out[key] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "n_seeds": len(curves),
        }
    return out


def component_deltas(agg: dict[tuple[str, str], dict], game: str) -> dict[str, float]:
    baseline = agg[("base", game)]["final_mean"]
    return {
        name: agg[(name, game)]["final_mean"] - baseline
        for name in CONFIGS
        if name != "base" and (name, game) in agg
    }


def plot_learning_curves(runs: dict[RunKey, np.ndarray], game: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in CONFIGS:
        curves = [c for (cfg, g, _s), c in runs.items() if cfg == name and g == game]
        if not curves:
            continue
        length = min(len(c) for c in curves)
        steps = curves[0][:length, 0]
        stacked = np.stack([c[:length, 1] for c in curves])
        mean, std = stacked.mean(axis=0), stacked.std(axis=0)
        ax.plot(steps, mean, label=f"{name} (n={len(curves)})")
        ax.fill_between(steps, mean - std, mean + std, alpha=0.15)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean evaluation return")
    ax.set_title(f"MinAtar {game}: component ablation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_component_deltas(agg: dict[tuple[str, str], dict], out_path: Path) -> None:
    games = sorted({game for _name, game in agg})
    fig, axes = plt.subplots(1, len(games), figsize=(6 * len(games), 4), squeeze=False)
    for ax, game in zip(axes[0], games):
        deltas = component_deltas(agg, game)
        names = list(deltas)
        values = [deltas[n] for n in names]
        ax.barh(names, values,
                color=["tab:green" if v >= 0 else "tab:red" for v in values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("final score minus base")
        ax.set_title(game)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_results_table(agg: dict[tuple[str, str], dict], out_path: Path) -> None:
    games = sorted({game for _name, game in agg})
    lines = ["| config | game | final score | seed std | normalized AUC | seeds |",
             "|---|---|---|---|---|---|"]
    for game in games:
        for name in CONFIGS:
            entry = agg.get((name, game))
            if entry is None:
                continue
            lines.append(
                f"| {name} | {game} | {entry['final_mean']:.3f} | "
                f"{entry['final_std']:.3f} | {entry['auc_mean']:.3f} | "
                f"{entry['n_seeds']} |"
            )
    out_path.write_text("\n".join(lines) + "\n")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analyze.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Commit**

```bash
git add dqn_ablation/analyze.py tests/test_analyze.py
git commit -m "feat: add analysis module producing figures and results tables"
```

---

### Task 11: Learning sanity gate

**Files:**
- Create: `tests/test_learning.py`
- Create: `docs/sanity-check.md`

**Interfaces:**
- Consumes: `train` (Task 6), `load_runs`/`final_score` (Task 10).
- Produces: evidence that the agent learns, which every later result depends on. No new production code.

This task exists because all of Tasks 1-10 can pass their unit tests while the
agent fails to learn anything. Until this gate passes, the sweep must not run.

- [ ] **Step 1: Write the gate test**

`tests/test_learning.py`:

```python
"""Slow integration test: does the agent actually learn?

Marked slow because it trains for 100K steps. Run explicitly:
    pytest tests/test_learning.py -v -s -m slow
"""
import numpy as np
import pytest
import torch
from dqn_ablation.agent import DQNAgent
from dqn_ablation.config import CONFIGS
from dqn_ablation.envs import MinAtarEnv
from dqn_ablation.evaluate import evaluate
from dqn_ablation.train import train
from dqn_ablation.analyze import load_runs, final_score

DEVICE = torch.device("cpu")


def random_policy_return(game: str, episodes: int = 30) -> float:
    env = MinAtarEnv(game, seed=123)
    rng = np.random.default_rng(0)
    totals = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            _obs, reward, done = env.step(int(rng.integers(env.num_actions)))
            total += reward
        totals.append(total)
    return float(np.mean(totals))


@pytest.mark.slow
def test_base_dqn_beats_random_on_breakout(tmp_path):
    baseline = random_policy_return("breakout")
    train(CONFIGS["base"], "breakout", seed=1, budget=100_000,
          outdir=tmp_path, device=DEVICE)
    curve = load_runs(tmp_path)[("base", "breakout", 1)]
    score = final_score(curve, tail_fraction=0.3)
    print(f"\nrandom={baseline:.2f}  dqn@100K={score:.2f}")
    assert score > baseline * 1.5, \
        f"DQN {score:.2f} failed to clearly beat random {baseline:.2f}"


@pytest.mark.slow
def test_learning_curve_trends_upward(tmp_path):
    train(CONFIGS["base"], "breakout", seed=1, budget=100_000,
          outdir=tmp_path, device=DEVICE)
    curve = load_runs(tmp_path)[("base", "breakout", 1)]
    first_half = curve[: len(curve) // 2, 1].mean()
    second_half = curve[len(curve) // 2 :, 1].mean()
    print(f"\nfirst half={first_half:.2f}  second half={second_half:.2f}")
    assert second_half > first_half
```

Register the marker by creating `pytest.ini`:

```ini
[pytest]
markers =
    slow: long-running integration tests (deselect with '-m "not slow"')
```

- [ ] **Step 2: Run the fast suite to confirm the marker excludes these**

Run: `.venv/Scripts/python.exe -m pytest tests/ -q -m "not slow"`
Expected: PASS, and the two learning tests reported as deselected

- [ ] **Step 3: Run the gate**

Run: `.venv/Scripts/python.exe -m pytest tests/test_learning.py -v -s -m slow`
Expected: PASS. Takes roughly 10-25 minutes on this CPU.

If it fails, do not proceed to the sweep. Debug using superpowers:systematic-debugging. The most likely causes, in order: a sign error in the target computation, the target network never syncing, `learn_start` never reached, or the observation transpose in `envs.py` scrambling the spatial layout.

- [ ] **Step 4: Record the result in `docs/sanity-check.md`**

Record the random-policy return, the DQN score at 100K steps, the first-half and second-half curve means, the wall-clock time, and the date. This is the evidence that the pipeline works, and it belongs in the paper's appendix.

- [ ] **Step 5: Commit**

```bash
git add tests/test_learning.py pytest.ini docs/sanity-check.md
git commit -m "test: add learning sanity gate with recorded evidence"
```

---

## After the Plan

Once Task 11 passes, the sweep is ready to run. Order of operations:

1. Author runs `notebooks/kaggle_sweep.ipynb` on Kaggle across however many sessions the quota requires, saving each session's `runs/` output as a Dataset and attaching it to the next session.
2. After each session, `python -m dqn_ablation.cli status --outdir runs` shows progress.
3. When the grid is complete (or the quota is spent), the analysis module produces the figures and tables.
4. Literature survey, technical paper, and video follow, using the generated figures.

The literature survey and paper are writing deliverables with their own
deadlines; they are not part of this implementation plan.

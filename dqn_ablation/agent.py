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


def _make_adam(params, lr: float) -> torch.optim.Optimizer:
    """Fused Adam where the installed torch supports it.

    Plain CPU Adam updates each parameter tensor in a Python loop; on a
    network this small that loop is a measurable share of every step
    (~25% in the timing probe). Every config gets the same optimizer, so
    the choice cannot bias the ablation.
    """
    params = list(params)
    try:
        return torch.optim.Adam(params, lr=lr, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.Adam(params, lr=lr)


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
        self.optimizer = _make_adam(self.online.parameters(), config.lr)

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
        # Use whatever mode the caller left the network in. During training
        # that is train mode, where NoisyNets' weight noise IS the
        # exploration; evaluate() switches to eval mode for greedy play.
        # Forcing eval here would leave the noisy configs never exploring.
        if self.config.noisy and self.online.training:
            # Fresh noise for every training action, as in Fortunato et al.
            # Before learn_start nothing else resamples it, and a frozen
            # sample is one fixed policy, not exploration.
            self.online.reset_noise()
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            return int(self.online(x).argmax(dim=1).item())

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
        # The target stays in train mode: with NoisyNets it bootstraps from
        # its own independently resampled noise (Fortunato et al., 2018).
        # For the other configs there is no dropout or batch norm, so the
        # mode changes nothing.
        self.target.load_state_dict(self.online.state_dict())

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

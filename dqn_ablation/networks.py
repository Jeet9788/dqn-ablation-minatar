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

        linear = NoisyLinear if noisy else nn.Linear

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

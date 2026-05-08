"""Neural networks for the agents.

We follow the paper's architecture for the actor/critic — a 3-layer MLP with
256 hidden units and ReLU activations — and use it as our DQN's Q-network.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLP(nn.Module):
    """Standard MLP with ReLU activations between hidden layers."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int],
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QNetwork(MLP):
    """Q(s, .) network for DQN — same architecture as `MLP`, named for clarity."""

    def __init__(
        self, state_dim: int, n_actions: int, hidden_sizes: Sequence[int]
    ) -> None:
        super().__init__(state_dim, n_actions, hidden_sizes)

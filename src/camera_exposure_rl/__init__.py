"""Camera-exposure control with reinforcement learning.

A baseline reproduction of Lee et al., 2024 (arXiv:2404.01636) on top of the
Shin et al. 2022 exposure-control dataset, used here as an offline simulator.
"""

__all__ = [
    "dataset",
    "env",
    "rewards",
    "state",
    "agents",
    "models",
    "replay_buffer",
    "utils",
]

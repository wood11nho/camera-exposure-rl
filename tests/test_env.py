"""Integration tests for the Gymnasium environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from camera_exposure_rl.dataset import SceneGrid, discover_scenes
from camera_exposure_rl.env import (
    ACTION_EXP_DOWN,
    ACTION_EXP_UP,
    ACTION_ISO_DOWN,
    ACTION_ISO_UP,
    ACTION_NOOP,
    ExposureEnv,
    EnvConfig,
)
from camera_exposure_rl.rewards import RewardConfig
from camera_exposure_rl.state import StateConfig

DATASET_ROOT = Path("Dataset/DataSet_AE")
pytestmark = pytest.mark.skipif(
    not DATASET_ROOT.exists(),
    reason=f"Dataset root {DATASET_ROOT} not available",
)


@pytest.fixture(scope="module")
def env() -> ExposureEnv:
    scene_dir = discover_scenes(DATASET_ROOT)[0]
    return ExposureEnv(
        SceneGrid(scene_dir, side="left"),
        StateConfig(),
        RewardConfig(),
        EnvConfig(max_episode_steps=10, early_termination=False),
    )


def test_observation_shape_matches_spec(env: ExposureEnv):
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert (obs >= 0).all() and (obs <= 1).all()


def test_actions_move_indices_within_grid(env: ExposureEnv):
    env.reset(seed=0, options={"iso_idx": 0, "exp_idx": 0})

    _, _, _, _, info = env.step(ACTION_ISO_UP)
    assert info["iso_idx"] == 1 and info["exp_idx"] == 0

    _, _, _, _, info = env.step(ACTION_EXP_UP)
    assert info["iso_idx"] == 1 and info["exp_idx"] == 1

    _, _, _, _, info = env.step(ACTION_NOOP)
    assert info["iso_idx"] == 1 and info["exp_idx"] == 1

    # ISO_DOWN at index 0 must clip, never go negative.
    env.reset(seed=0, options={"iso_idx": 0, "exp_idx": 0})
    _, _, _, _, info = env.step(ACTION_ISO_DOWN)
    assert info["iso_idx"] == 0


def test_episode_truncates_after_max_steps(env: ExposureEnv):
    env.reset(seed=0)
    truncated = False
    for _ in range(env.env_config.max_episode_steps):
        _, _, terminated, truncated, _ = env.step(ACTION_EXP_UP)
        if terminated or truncated:
            break
    assert truncated, "Episode should hit truncation when early termination is disabled"


def test_reward_is_finite(env: ExposureEnv):
    env.reset(seed=0)
    _, reward, _, _, info = env.step(ACTION_NOOP)
    assert np.isfinite(reward)
    for k in ("r_mean", "r_flicker", "r_sharpness", "r_total"):
        assert k in info and np.isfinite(info[k])

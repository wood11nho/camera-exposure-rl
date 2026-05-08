"""Unit tests for the image-quality reward terms."""

from __future__ import annotations

import numpy as np

from camera_exposure_rl.rewards import (
    RewardConfig,
    brightness_penalty,
    combined_reward,
    flicker_penalty,
    sharpness_bonus,
)


def test_brightness_penalty_zero_at_target():
    roi = np.full((16, 16), 0.5, dtype=np.float32)
    assert brightness_penalty(roi, target=0.5, p=0.5) == 0.0


def test_brightness_penalty_grows_with_distance():
    near = np.full((16, 16), 0.45, dtype=np.float32)
    far = np.full((16, 16), 0.05, dtype=np.float32)
    assert brightness_penalty(near, target=0.5, p=0.5) < brightness_penalty(
        far, target=0.5, p=0.5
    )


def test_flicker_penalty_zero_for_identical_frames():
    a = np.full((8, 8), 0.3, dtype=np.float32)
    assert flicker_penalty(a, a) == 0.0


def test_sharpness_bonus_higher_on_textured_image():
    flat = np.full((32, 32), 0.5, dtype=np.float32)
    # Wider stripes (4-px period) — a single-pixel checkerboard sits at the
    # Sobel kernel's Nyquist frequency and gets filtered to zero.
    stripe = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    textured = np.tile(stripe, (32, 8))
    assert sharpness_bonus(textured) > sharpness_bonus(flat)


def test_combined_reward_components_sum_correctly():
    roi = np.full((16, 16), 0.3, dtype=np.float32)
    cfg = RewardConfig(w_mean=1.5, w_flicker=1.0, w_sharpness=0.1)
    total, components = combined_reward(roi, None, cfg)
    expected = (
        -cfg.w_mean * components["r_mean"]
        - cfg.w_flicker * components["r_flicker"]
        + cfg.w_sharpness * components["r_sharpness"]
    )
    assert components["r_flicker"] == 0.0
    assert np.isclose(total, expected)

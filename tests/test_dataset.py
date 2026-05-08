"""Sanity tests against the real on-disk dataset.

These tests are skipped if the dataset is not present so the suite still runs
on a fresh clone without the data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from camera_exposure_rl.dataset import SceneGrid, discover_scenes

DATASET_ROOT = Path("Dataset/DataSet_AE")


pytestmark = pytest.mark.skipif(
    not DATASET_ROOT.exists(),
    reason=f"Dataset root {DATASET_ROOT} not available",
)


def test_discover_scenes_returns_nonempty_list():
    scenes = discover_scenes(DATASET_ROOT)
    assert len(scenes) > 0


def test_scene_grid_indexable_at_corners():
    scene_dir = discover_scenes(DATASET_ROOT)[0]
    grid = SceneGrid(scene_dir, side="left")
    img = grid.load(0, 0)
    assert img.ndim == 3 and img.shape[2] == 3
    img2 = grid.load(grid.spec.n_iso - 1, grid.spec.n_exp - 1)
    assert img2.shape == img.shape


def test_scene_grid_lux_parsed():
    scene_dir = discover_scenes(DATASET_ROOT)[0]
    grid = SceneGrid(scene_dir, side="left")
    assert grid.lux is None or grid.lux > 0

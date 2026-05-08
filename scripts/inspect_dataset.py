"""Print a quick sanity report about the on-disk dataset.

Usage:
    python scripts/inspect_dataset.py --root Dataset/DataSet_AE
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from camera_exposure_rl.dataset import SceneGrid, discover_scenes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("Dataset/DataSet_AE"))
    parser.add_argument("--side", choices=("left", "right"), default="left")
    args = parser.parse_args()

    scenes = discover_scenes(args.root)
    print(f"Found {len(scenes)} scenes under {args.root}\n")

    iso_set: set[int] = set()
    exp_set: set[int] = set()
    expected_cells: int | None = None
    sample_shape: tuple[int, int, int] | None = None

    for path in scenes:
        grid = SceneGrid(path, side=args.side)
        n_iso, n_exp = grid.spec.n_iso, grid.spec.n_exp
        n_cells = n_iso * n_exp
        actual_cells = sum(
            1 for iso in range(n_iso) for exp in range(n_exp)
            if (grid.spec.iso_indices[iso], grid.spec.exposure_us[exp]) in grid._cell_to_path
        )
        iso_set.update(grid.spec.iso_indices)
        exp_set.update(grid.spec.exposure_us)
        expected_cells = n_cells

        if sample_shape is None:
            img = grid.load(0, 0)
            sample_shape = img.shape

        flag = "OK" if actual_cells == n_cells else f"MISSING {n_cells - actual_cells}"
        print(
            f"  {grid.name:<40}  iso={n_iso:>3}  exp={n_exp:>3}  "
            f"cells={actual_cells}/{n_cells}  lux={grid.lux}  [{flag}]"
        )

    print()
    print(f"ISO indices in use:  {sorted(iso_set)}")
    print(f"Exposure times (us): {sorted(exp_set)}")
    print(f"Expected cells per scene: {expected_cells}")
    if sample_shape is not None:
        print(f"Image shape (H, W, C): {sample_shape}")


if __name__ == "__main__":
    main()

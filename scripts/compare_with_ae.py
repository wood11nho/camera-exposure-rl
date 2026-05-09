"""Compare a trained policy against the dataset's built-in AE reference.

Each scene folder ships an `AE/` subdirectory containing the image(s) the
camera's own auto-exposure algorithm produced for that lighting condition —
that is the "oracle" we want to approach. Filenames encode the camera
parameters the AE chose, e.g.:

    Param1-ExpT-29482-ISO-10.3207.jpg

We:
1. parse those parameters,
2. find the closest cell on the dataset grid,
3. roll out the trained DQN and a random baseline,
4. save a side-by-side panel of {AE reference | random final | DQN final},
5. additionally compute a detection-aware metric using YOLO.

This detection-aware metric is NOT used during training. It is only used for
evaluation, so the RL training remains lightweight.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camera_exposure_rl.agents import DQNAgent, RandomAgent
from camera_exposure_rl.dataset import SceneGrid
from camera_exposure_rl.env import EnvConfig, ExposureEnv, N_ACTIONS
from camera_exposure_rl.rewards import RewardConfig, brightness_penalty
from camera_exposure_rl.state import StateConfig
from camera_exposure_rl.utils import load_config, resolve_device, seed_everything


_AE_NAME_RE = re.compile(r"Param\d+-ExpT-([\d.]+)-ISO-([\d.]+)\.jpg$")


def _parse_ae_filename(path: Path) -> tuple[int, float]:
    m = _AE_NAME_RE.match(path.name)
    if m is None:
        raise ValueError(f"Unexpected AE filename format: {path.name}")
    return int(round(float(m.group(1)))), float(m.group(2))


def _closest_idx(values: tuple[int, ...] | tuple[float, ...], target: float) -> int:
    arr = np.asarray(values, dtype=np.float64)
    return int(np.argmin(np.abs(arr - target)))


def _build_env(cfg: dict, scene_dir: Path) -> ExposureEnv:
    state_cfg = StateConfig(
        roi_height=cfg["state"]["roi"]["height"],
        roi_width=cfg["state"]["roi"]["width"],
        resize_width=cfg["state"]["resize_width"],
        history=cfg["state"]["history"],
    )

    reward_cfg = RewardConfig(
        brightness_target=cfg["reward"]["brightness_target"],
        brightness_p=cfg["reward"]["brightness_p"],
        w_mean=cfg["reward"]["weights"]["mean"],
        w_flicker=cfg["reward"]["weights"]["flicker"],
        w_sharpness=cfg["reward"]["weights"]["sharpness"],
    )

    env_cfg = EnvConfig(
        max_episode_steps=cfg["env"]["max_episode_steps"],
        early_termination=cfg["env"]["early_termination"],
        convergence_threshold=cfg["env"]["convergence_threshold"],
        convergence_patience=cfg["env"]["convergence_patience"],
    )

    return ExposureEnv(
        SceneGrid(scene_dir, side=cfg["dataset"]["side"]),
        state_cfg,
        reward_cfg,
        env_cfg,
    )


def _rollout_final(
    env: ExposureEnv,
    agent,
    start_iso: int,
    start_exp: int,
) -> tuple[np.ndarray, dict]:
    obs, info = env.reset(seed=0, options={"iso_idx": start_iso, "exp_idx": start_exp})
    last_info: dict = info

    for _ in range(env.env_config.max_episode_steps):
        action = agent.act(obs, greedy=True)
        obs, _, terminated, truncated, last_info = env.step(action)

        if terminated or truncated:
            break

    final_image = env.scene.load(last_info["iso_idx"], last_info["exp_idx"])
    return final_image, last_info


def _detection_score(img_bgr: np.ndarray, detector) -> tuple[float, int]:
    """Return (mean confidence, number of detected objects).

    Higher confidence and more detected objects suggest that the exposure is
    more useful for downstream object detection.
    """
    if detector is None:
        return 0.0, 0

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = detector(img_rgb, verbose=False)

    confs: list[float] = []

    for result in results:
        if result.boxes is None:
            continue

        if result.boxes.conf is None:
            continue

        confs.extend(result.boxes.conf.detach().cpu().numpy().tolist())

    if not confs:
        return 0.0, 0

    return float(np.mean(confs)), len(confs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--start-iso", type=int, default=0)
    parser.add_argument("--start-exp", type=int, default=0)
    args = parser.parse_args()

    config_path = args.config or args.checkpoint.parent / "config.yaml"
    cfg = load_config(config_path)

    rng = seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])

    scene_dir = Path(cfg["dataset"]["root"]) / args.scene
    env = _build_env(cfg, scene_dir)
    scene = env.scene

    # --- Detection-aware evaluation setup -----------------------------------
    use_detection_eval = bool(cfg["reward"].get("use_detection_eval", False))
    detector = None

    if use_detection_eval:
        if YOLO is None:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            )

        detection_model = cfg["reward"].get("detection_model", "yolov8n.pt")
        detector = YOLO(detection_model)
        print(f"[detection] using YOLO model: {detection_model}")
    else:
        print("[detection] disabled. Set reward.use_detection_eval: true to enable.")

    # --- AE reference --------------------------------------------------------
    ae_files = sorted((scene_dir / "AE").glob("Param*.jpg"))

    if not ae_files:
        raise FileNotFoundError(f"No AE references found in {scene_dir / 'AE'}")

    ae_file = ae_files[0]
    ae_exp_us, ae_iso_db = _parse_ae_filename(ae_file)

    ae_iso_idx = _closest_idx(scene.spec.iso_indices, ae_iso_db)
    ae_exp_idx = _closest_idx(scene.spec.exposure_us, ae_exp_us)

    ae_img = cv2.imread(str(ae_file), cv2.IMREAD_COLOR)

    if ae_img is None:
        raise IOError(f"cv2.imread returned None for {ae_file}")

    print(
        f"[ae] reference {ae_file.name}: "
        f"ExpT={ae_exp_us}us, ISO={ae_iso_db} dB "
        f"-> closest grid cell (iso_idx={ae_iso_idx}, exp_idx={ae_exp_idx})"
    )

    # --- Agents --------------------------------------------------------------
    random_agent = RandomAgent(N_ACTIONS, rng)

    dqn_agent = DQNAgent.load(args.checkpoint, device, rng)
    dqn_agent.q_net.eval()

    print(f"[rollout] starting cell = (iso_idx={args.start_iso}, exp_idx={args.start_exp})")

    rand_img, rand_info = _rollout_final(
        env,
        random_agent,
        args.start_iso,
        args.start_exp,
    )

    with torch.no_grad():
        dqn_img, dqn_info = _rollout_final(
            env,
            dqn_agent,
            args.start_iso,
            args.start_exp,
        )

    print(f"[random] final cell = (iso_idx={rand_info['iso_idx']}, exp_idx={rand_info['exp_idx']})")
    print(f"[dqn]    final cell = (iso_idx={dqn_info['iso_idx']}, exp_idx={dqn_info['exp_idx']})")

    # --- Brightness metric ---------------------------------------------------
    def _bp(img: np.ndarray) -> float:
        roi = env.encoder.last_roi(img)
        return brightness_penalty(
            roi,
            target=env.reward_config.brightness_target,
            p=env.reward_config.brightness_p,
        )

    ae_brightness = _bp(ae_img)
    random_brightness = _bp(rand_img)
    dqn_brightness = _bp(dqn_img)

    # --- Detection-aware metrics --------------------------------------------
    ae_det_conf, ae_det_count = _detection_score(ae_img, detector)
    random_det_conf, random_det_count = _detection_score(rand_img, detector)
    dqn_det_conf, dqn_det_count = _detection_score(dqn_img, detector)

    print("\nBrightness penalty (lower = better):")
    print(f"  {'AE reference':<14}  {ae_brightness:.4f}")
    print(f"  {'Random final':<14}  {random_brightness:.4f}")
    print(f"  {'DQN final':<14}  {dqn_brightness:.4f}")

    print("\nDetection-aware evaluation (higher = better):")
    print(f"  {'AE reference':<14}  conf={ae_det_conf:.4f}  objects={ae_det_count}")
    print(f"  {'Random final':<14}  conf={random_det_conf:.4f}  objects={random_det_count}")
    print(f"  {'DQN final':<14}  conf={dqn_det_conf:.4f}  objects={dqn_det_count}")

    # --- Save side-by-side panel --------------------------------------------
    out_dir = ROOT / "viz" / f"{args.scene}__compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))

    panels = [
        (
            "AE reference (oracle)",
            ae_img,
            ae_brightness,
            ae_det_conf,
            ae_det_count,
        ),
        (
            "Random policy final",
            rand_img,
            random_brightness,
            random_det_conf,
            random_det_count,
        ),
        (
            "DQN policy final",
            dqn_img,
            dqn_brightness,
            dqn_det_conf,
            dqn_det_count,
        ),
    ]

    for ax, (title, img, brightness, det_conf, det_count) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{title}\n"
            f"brightness penalty = {brightness:.4f}\n"
            f"YOLO conf = {det_conf:.4f}, objects = {det_count}",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{args.scene}   |   lux={scene.lux}",
        fontsize=12,
        fontweight="bold",
    )

    fig.tight_layout()

    panel_path = out_dir / "panel.png"
    fig.savefig(panel_path, dpi=120)
    plt.close(fig)

    # --- Save CSV ------------------------------------------------------------
    csv_path = out_dir / "metrics.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)

        w.writerow(
            [
                "agent",
                "brightness_penalty",
                "yolo_mean_confidence",
                "yolo_object_count",
                "iso_idx",
                "exp_idx",
            ]
        )

        w.writerow(
            [
                "ae_reference",
                ae_brightness,
                ae_det_conf,
                ae_det_count,
                ae_iso_idx,
                ae_exp_idx,
            ]
        )

        w.writerow(
            [
                "random_final",
                random_brightness,
                random_det_conf,
                random_det_count,
                rand_info["iso_idx"],
                rand_info["exp_idx"],
            ]
        )

        w.writerow(
            [
                "dqn_final",
                dqn_brightness,
                dqn_det_conf,
                dqn_det_count,
                dqn_info["iso_idx"],
                dqn_info["exp_idx"],
            ]
        )

    print(f"\n[viz] panel -> {panel_path}")
    print(f"[viz] csv   -> {csv_path}")


if __name__ == "__main__":
    main()
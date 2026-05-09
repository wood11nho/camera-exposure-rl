"""Image-quality reward terms from the paper (Sec. 3.3).

Each function returns a non-negative *raw* magnitude. The signed combination
(penalty vs bonus) is performed by `combined_reward` so that callers express
all weights as positive numbers in the YAML config — much easier to tune.

Inputs are grayscale RoI patches in [0, 1] (float32).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    brightness_target: float = 0.5
    brightness_p: float = 0.5
    w_mean: float = 1.5
    w_flicker: float = 1.0
    w_sharpness: float = 0.1
    w_detection: float = 0.5


def brightness_penalty(roi: np.ndarray, *, target: float, p: float) -> float:
    """Mean perceptual distance from the target mid-tone (paper's R_mean)."""
    return float(np.mean(np.abs(roi - target) ** p))


def flicker_penalty(roi_t: np.ndarray, roi_prev: np.ndarray) -> float:
    """Mean absolute temporal difference (paper's R_flk)."""
    return float(np.mean(np.abs(roi_t - roi_prev)))


def sharpness_bonus(roi: np.ndarray) -> float:
    """Mean absolute Sobel gradient — proxy for image sharpness (paper's R_noise term)."""
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))

def detection_bonus(frame_bgr: np.ndarray, detector=None) -> float:
    if detector is None:
        return 0.0

    results = detector(frame_bgr, verbose=False)

    confs = []
    for r in results:
        if r.boxes is not None and r.boxes.conf is not None:
            confs.extend(r.boxes.conf.detach().cpu().numpy().tolist())

    if not confs:
        return 0.0

    return float(np.mean(confs))

def combined_reward(
    roi_t: np.ndarray,
    roi_prev: np.ndarray | None,
    config: RewardConfig,
    frame_bgr: np.ndarray | None = None,
    detector=None,
) -> tuple[float, dict[str, float]]:
    """Compute the scalar reward and return its components for logging.

    Sign convention: brightness and flicker are penalties (we subtract them);
    sharpness is a bonus (we add it). All weights in `config` are non-negative.
    """
    r_mean = brightness_penalty(
        roi_t, target=config.brightness_target, p=config.brightness_p
    )
    r_sharp = sharpness_bonus(roi_t)
    r_flk = flicker_penalty(roi_t, roi_prev) if roi_prev is not None else 0.0

    r_det = detection_bonus(frame_bgr, detector) if frame_bgr is not None else 0.0

    total = (
        -config.w_mean * r_mean
        - config.w_flicker * r_flk
        + config.w_sharpness * r_sharp
        + config.w_detection * r_det
    )
    components = {
        "r_mean": r_mean,
        "r_flicker": r_flk,
        "r_sharpness": r_sharp,
        "r_total": total,
        "r_detection": r_det,
    }
    return total, components

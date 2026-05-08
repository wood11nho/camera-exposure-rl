"""Paper-faithful state encoder.

The paper (Lee et al. 2024, Sec. 3.2) intentionally avoids CNN features and
instead represents the state as a 1-D *intensity profile* of the RoI:

    1. crop a centred RoI of shape (H_RoI, W_RoI) from the BGR frame,
    2. convert to grayscale and average along the y-axis,
    3. resize to a fixed length S (default 128),
    4. stack the last n frames (default 3) -> a vector of size S * n.

We follow that recipe verbatim. All values are in [0, 1] (float32).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StateConfig:
    roi_height: int = 600
    roi_width: int = 800
    resize_width: int = 128
    history: int = 3


class IntensityHistoryEncoder:
    """Stateful encoder. Call `reset()` at the start of each episode."""

    def __init__(self, config: StateConfig) -> None:
        self.config = config
        self._buffer: deque[np.ndarray] = deque(maxlen=config.history)

    @property
    def state_dim(self) -> int:
        return self.config.resize_width * self.config.history

    def reset(self) -> None:
        self._buffer.clear()

    def encode(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Append a frame to the history and return the stacked state vector."""
        profile = _intensity_profile(
            frame_bgr,
            roi_h=self.config.roi_height,
            roi_w=self.config.roi_width,
            resize_w=self.config.resize_width,
        )
        # On the first frame, fill the buffer with copies so the state has a
        # consistent shape from step 0 — same trick used by Atari frame-stacking.
        if not self._buffer:
            for _ in range(self.config.history):
                self._buffer.append(profile)
        else:
            self._buffer.append(profile)
        return np.concatenate(list(self._buffer), dtype=np.float32)

    def last_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the grayscale RoI in [0,1] — used by the reward function."""
        return _grayscale_roi(
            frame_bgr,
            roi_h=self.config.roi_height,
            roi_w=self.config.roi_width,
        )


def _grayscale_roi(frame_bgr: np.ndarray, *, roi_h: int, roi_w: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    rh = min(roi_h, h)
    rw = min(roi_w, w)
    y0 = (h - rh) // 2
    x0 = (w - rw) // 2
    crop = frame_bgr[y0 : y0 + rh, x0 : x0 + rw]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


def _intensity_profile(
    frame_bgr: np.ndarray, *, roi_h: int, roi_w: int, resize_w: int
) -> np.ndarray:
    gray = _grayscale_roi(frame_bgr, roi_h=roi_h, roi_w=roi_w)
    column_mean = gray.mean(axis=0)  # shape (W,)
    # cv2.resize wants a 2-D image; we add and remove a singleton axis around it.
    resized = cv2.resize(
        column_mean[None, :], (resize_w, 1), interpolation=cv2.INTER_AREA
    )
    return resized[0].astype(np.float32)

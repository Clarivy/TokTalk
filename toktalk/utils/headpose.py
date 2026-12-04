"""Head-pose smoothing."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def filter_headpose(headpose_data: np.ndarray, window_length: int = 9, polyorder: int = 3) -> np.ndarray:
    """Offline Savitzky-Golay smoothing of an ``(N, 3)`` head-rotation track."""
    if len(headpose_data) < window_length:
        return np.asarray(headpose_data, dtype=np.float64).copy()
    return savgol_filter(headpose_data, window_length=window_length, polyorder=polyorder, axis=0)


class StreamingHeadPoseFilter:
    """Causal counterpart of :func:`filter_headpose` for streamed chunks.

    Each call smooths the new frames together with the most recent raw history
    and returns only the new part, so frames already sent are never revised.
    """

    def __init__(self, window_length: int = 9, polyorder: int = 3, history: int = 16):
        self.window_length = window_length
        self.polyorder = polyorder
        self.history = max(history, window_length)
        self._raw = np.zeros((0, 3), dtype=np.float64)

    def reset(self) -> None:
        self._raw = np.zeros((0, 3), dtype=np.float64)

    def __call__(self, rotations: np.ndarray) -> np.ndarray:
        rotations = np.asarray(rotations, dtype=np.float64)
        n_new = len(rotations)
        if n_new == 0:
            return rotations
        raw = np.concatenate([self._raw, rotations], axis=0)
        self._raw = raw[-self.history :]
        if len(raw) < self.window_length:
            return rotations.copy()
        smoothed = savgol_filter(raw, window_length=self.window_length, polyorder=self.polyorder, axis=0)
        return smoothed[-n_new:]


def preprocess_headpose(headpose: np.ndarray) -> np.ndarray:
    fil_rot = filter_headpose(headpose)
    rot = np.zeros_like(headpose)
    rot[:, 0] = -fil_rot[:, 1]
    rot[:, 1] = fil_rot[:, 0]
    rot[:, 2] = -fil_rot[:, 2]
    return rot - np.mean(rot, axis=0)

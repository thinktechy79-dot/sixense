"""Cutting a recording into the 4-second windows the network reads (same code for training tests and the API)."""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 4 * SAMPLE_RATE  # 4 s
HOP = 2 * SAMPLE_RATE  # a new window starts every 2 s, so neighbours overlap by half


def repeat_to(x: np.ndarray, n: int) -> np.ndarray:
    """Repeat a short clip until it fills the window (better than adding silence, which is itself a clue)."""
    return np.tile(x, -(-n // len(x)))[:n] if len(x) < n else x[:n]


def window_starts(n_samples: int) -> np.ndarray:
    """Where each window starts. The last one is moved back so it ends exactly with the clip."""
    if n_samples <= WINDOW:
        return np.zeros(1, int)
    starts = np.arange(0, n_samples - WINDOW + 1, HOP)
    return starts if starts[-1] + WINDOW == n_samples else np.append(starts, n_samples - WINDOW)


def make_windows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One clip -> (windows of 4 s, start time of each in seconds)."""
    starts = window_starts(len(x))
    return np.stack([repeat_to(x[s:s + WINDOW], WINDOW) for s in starts]).astype(np.float32), starts / SAMPLE_RATE


def speech_bounds(x: np.ndarray, top_db: float = 40.0) -> tuple[int, int]:
    """First and last sample of the part that is at most `top_db` quieter than the loudest moment."""
    frame = 400  # 25 ms
    k = len(x) // frame
    if k == 0:
        return 0, len(x)
    rms = np.sqrt(np.mean(np.square(x[:k * frame].reshape(k, frame), dtype=np.float64), axis=1))
    loud = np.flatnonzero(rms > rms.max() * 10 ** (-top_db / 20))
    if len(loud) == 0:
        return 0, len(x)
    return int(loud[0] * frame), int(min(len(x), (loud[-1] + 1) * frame))

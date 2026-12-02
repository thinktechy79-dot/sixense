"""Window probabilities -> smoothed scores and an event timeline."""
from __future__ import annotations

import numpy as np


def median_smooth(p: np.ndarray, k: int = 3) -> np.ndarray:
    """Median filter along time (axis 0). Sequences shorter than k are returned unchanged."""
    if k <= 1 or len(p) < k:
        return p
    from scipy.ndimage import median_filter

    return median_filter(p, size=(k,) + (1,) * (p.ndim - 1), mode="nearest")


def label_events(labels: np.ndarray, conf: np.ndarray, starts: np.ndarray, win_s: float, duration: float,
                 names: list[str]) -> list[dict]:
    """Merge consecutive windows that carry the same label into events. A label < 0 means nothing detected."""
    events, i, n = [], 0, len(labels)
    while i < n:
        if labels[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        end = min(float(starts[j]) + win_s, duration) if duration > 0 else float(starts[j]) + win_s
        events.append({"label": names[int(labels[i])], "start_s": round(float(starts[i]), 2), "end_s": round(end, 2),
                       "confidence": round(float(np.max(conf[i:j + 1])), 3)})
        i = j + 1
    return events

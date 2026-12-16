"""Helpers shared by the deepfake training scripts: folders, the cached audio, and the EER metric."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
TOOL = SRC.parents[1]  # backend/tools/deepfake
BACKEND = TOOL.parents[1]
PROJECT = BACKEND.parents[1]
REPORTS = TOOL / "training" / "reports"
DATA = Path(os.environ.get("SIXENSE_DATA") or PROJECT / "data")
CACHE = DATA / "cache" / "deepfake"
RUNS = DATA / "runs" / "deepfake"
for p in (str(BACKEND), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

# label: 0 = human ("bona fide"), 1 = AI-generated ("spoof")
SPLITS = {
    "la_train": "ASVspoof 2019 LA train (attacks A01-A06)",
    "la_dev": "ASVspoof 2019 LA dev (same attacks, other speakers)",
    "la_eval": "ASVspoof 2019 LA eval (attacks A07-A19, other speakers)",
    "itw": "In-the-Wild (real recordings of public figures and clones of their voices)",
    "for_train": "Fake-or-Real train",
    "for_val": "Fake-or-Real validation",
    "for_test": "Fake-or-Real test",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed: int = 0) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # stay inside the GPU's own memory; on Windows it would spill into slow RAM
        torch.cuda.set_per_process_memory_fraction(0.85)


class Clips:
    """All clips of one split, read from the cache written by prepare_data.py.

    `clips.meta` is a table with one row per clip (label, attack, speaker, position in the cache).
    `clips[i]` is the audio of clip i: 16 kHz mono float32.
    """

    def __init__(self, split: str):
        self.split = split
        self.meta = pd.read_csv(CACHE / f"{split}.csv", dtype={"speaker": str, "attack": str}, keep_default_na=False)
        self.audio = np.load(CACHE / f"{split}.npy", mmap_mode="r")
        self.offset, self.length = self.meta["offset"].to_numpy(), self.meta["length"].to_numpy()
        self.start, self.end = self.meta["speech_start"].to_numpy(), self.meta["speech_end"].to_numpy()
        self.label = self.meta["label"].to_numpy()

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, i: int) -> np.ndarray:
        o = self.offset[i]
        return self.audio[o:o + self.length[i]].astype(np.float32) / 32768.0

    def trimmed(self, i: int) -> np.ndarray:
        """Clip i without the silence at its start and end."""
        return self[i][self.start[i]:self.end[i]]


def eer(label: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Equal Error Rate and the threshold where it happens. A higher score must mean "AI-generated".

    Two mistakes are possible: a fake is accepted as human (miss), or a human is called fake (false alarm).
    Moving the threshold trades one for the other. The EER is the error rate where both are equal:
    0% is perfect and 50% is guessing.
    """
    label, score = np.asarray(label), np.asarray(score, dtype=np.float64)
    order = np.argsort(score, kind="stable")
    s, y = score[order], label[order]
    miss = np.concatenate(([0], np.cumsum(y == 1))) / max(1, (y == 1).sum())  # fakes below the threshold
    alarm = 1 - np.concatenate(([0], np.cumsum(y == 0))) / max(1, (y == 0).sum())  # humans at or above it
    valid = np.concatenate(([True], s[1:] != s[:-1], [True]))  # the threshold cannot split equal scores
    edges = np.concatenate(([s[0]], (s[1:] + s[:-1]) / 2, [s[-1] + 1e-9]))
    miss, alarm, edges = miss[valid], alarm[valid], edges[valid]
    k = int(np.argmax(miss >= alarm))  # first threshold where misses catch up with false alarms
    if k == 0:
        return float((miss[0] + alarm[0]) / 2), float(edges[0])
    d0, d1 = alarm[k - 1] - miss[k - 1], miss[k] - alarm[k]
    w = d0 / (d0 + d1) if d0 + d1 > 0 else 0.0  # straight line between the two nearest points
    return float(miss[k - 1] + w * (miss[k] - miss[k - 1])), float(edges[k - 1] + w * (edges[k] - edges[k - 1]))


def shared_cutoff_error(*tests: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """Error rate when ONE cut-off is used for several datasets, and that cut-off. Each test is (label, score).

    The EER looks for the best cut-off of each dataset, but the app has only one. If two datasets need different
    cut-offs, this error is higher than their EERs. Each class of each dataset counts the same.
    """
    cuts = np.quantile(np.concatenate([s for _, s in tests]), np.linspace(0, 1, 5001))
    share_below = lambda s: np.searchsorted(np.sort(s), cuts) / len(s)
    miss = np.mean([share_below(s[y == 1]) for y, s in tests], axis=0)  # fakes accepted as human
    alarm = np.mean([1 - share_below(s[y == 0]) for y, s in tests], axis=0)  # humans called fake
    k = int(np.argmin(miss + alarm))
    return float((miss[k] + alarm[k]) / 2), float(cuts[k])


def save_scores(name: str, split: str, score: np.ndarray) -> None:
    (RUNS / "scores").mkdir(parents=True, exist_ok=True)
    np.save(RUNS / "scores" / f"{name}__{split}.npy", np.asarray(score, dtype=np.float32))


def load_scores(name: str, split: str) -> np.ndarray | None:
    f = RUNS / "scores" / f"{name}__{split}.npy"
    return np.load(f) if f.exists() else None


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")

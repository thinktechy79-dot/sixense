"""Task definitions shared by every model level: rows, labels, folds, the inner-validation rule, OOF files.

    street        UrbanSound8K windows, 10 classes, official folds 1-10
    baby_det      baby windows, 3 classes (adult_speech / baby_cry / other_sound), 5 grouped folds
    baby_reason   Donate-a-Cry windows, 5 cry reasons, 5 folds grouped by app ID; scored per clip
    baby_reason3  same with reasons merged to hungry / pain_discomfort / tired

Leakage rule used by every level: for test fold k, hyper-parameters (and thresholds) are chosen on
fold k+1 with a model trained on the remaining folds; the model is then refit on all folds except k.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common import DETECTOR_CLASSES, REASON3, REASON3_CLASSES, REASON_CLASSES, STREET_CLASSES

TASK_NAMES = ("street", "baby_det", "baby_reason", "baby_reason3")


@dataclass
class Task:
    name: str
    source: str            # window arrays prefix: "street" or "baby"
    sr: int
    classes: list[str]
    n_folds: int
    rows: np.ndarray       # row indices into <source>_eval.npy etc.
    y: np.ndarray
    folds: np.ndarray
    clips: np.ndarray | None  # clip id per row when the task is scored per clip
    df: pd.DataFrame          # the task's rows of <source>.csv

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def inner(self, k: int) -> int:
        return k % self.n_folds + 1

    def clip_view(self, probs: np.ndarray, mask: np.ndarray | None = None):
        """Average window probabilities per clip -> (clip_probs, clip_y, clip_folds)."""
        mask = np.ones(len(self.rows), bool) if mask is None else mask
        d = pd.DataFrame(probs[mask])
        d["clip"], d["y"], d["fold"] = self.clips[mask], self.y[mask], self.folds[mask]
        g = d.groupby("clip", sort=True)
        cp = g[list(range(probs.shape[1]))].mean().to_numpy()
        return cp, g["y"].first().to_numpy(), g["fold"].first().to_numpy()

    def score(self, probs: np.ndarray, mask: np.ndarray) -> float:
        """Selection metric: macro-F1 (per clip for the reason tasks)."""
        from sklearn.metrics import f1_score

        if self.clips is not None:
            cp, cy, _ = self.clip_view(probs, mask)
            return float(f1_score(cy, cp.argmax(1), labels=range(self.n_classes), average="macro", zero_division=0))
        return float(f1_score(self.y[mask], probs[mask].argmax(1), labels=range(self.n_classes), average="macro", zero_division=0))


def load_task(root: Path, name: str) -> Task:
    tasks = root / "cache" / "tasks"
    if name == "street":
        df = pd.read_csv(tasks / "street.csv")
        return Task(name, "street", 16000, STREET_CLASSES, 10, np.arange(len(df)), df["y"].to_numpy(),
                    df["fold"].to_numpy(), None, df)
    df = pd.read_csv(tasks / "baby.csv", keep_default_na=False)
    if name == "baby_det":
        y = df["label"].map(DETECTOR_CLASSES.index).to_numpy()
        return Task(name, "baby", 8000, DETECTOR_CLASSES, 5, np.arange(len(df)), y, df["fold_det"].to_numpy(), None, df)
    rows = np.flatnonzero(df["source"].to_numpy() == "donateacry")
    sub = df.iloc[rows].reset_index(drop=True)
    if name == "baby_reason":
        y = sub["reason"].map(REASON_CLASSES.index).to_numpy()
        classes = REASON_CLASSES
    elif name == "baby_reason3":
        y = sub["reason"].map(lambda r: REASON3_CLASSES.index(REASON3[r])).to_numpy()
        classes = REASON3_CLASSES
    else:
        raise ValueError(name)
    return Task(name, "baby", 8000, classes, 5, rows, y, sub["fold_reason"].to_numpy(), sub["clip"].to_numpy(), sub)


# --------------------------------------------------------------------------- out-of-fold predictions
def oof_path(root: Path, task: str, model: str) -> Path:
    d = root / "runs" / "oof"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{task}__{model}.npz"


def save_oof(root: Path, task: str, model: str, meta: dict, **arrays) -> Path:
    path = oof_path(root, task, model)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def load_oof(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    return meta, arrays

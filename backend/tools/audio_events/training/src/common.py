"""Shared helpers for the audio-event training scripts: paths, caches, metrics, figures.

Importing this module puts backend/ on sys.path, so training code reuses the API's own loader
(core.preprocessing) and the shared package (tools.audio_events) - one code path for both.
"""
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
TRAINING = SRC.parent
AUDIO_EVENTS = TRAINING.parent
TOOLS = AUDIO_EVENTS.parent
BACKEND = TOOLS.parent
PROJECT = BACKEND.parents[1]
REPORTS = TRAINING / "reports"
METRICS_DIR = REPORTS / "metrics"
FIGURES_DIR = REPORTS / "figures"
for p in (str(BACKEND), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

STREET_CLASSES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling", "engine_idling",
                  "gun_shot", "jackhammer", "siren", "street_music"]
DETECTOR_CLASSES = ["adult_speech", "baby_cry", "other_sound"]
REASON_CLASSES = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
REASON3 = {"belly_pain": "pain_discomfort", "burping": "pain_discomfort", "discomfort": "pain_discomfort",
           "hungry": "hungry", "tired": "tired"}
REASON3_CLASSES = ["hungry", "pain_discomfort", "tired"]


def data_root(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("SIXENSE_DATA") or PROJECT / "data")


def cache_dir(root: Path, *parts: str) -> Path:
    d = root.joinpath("cache", *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- ragged audio store
def save_ragged(path: Path, arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate variable-length float32 clips into one .npy; return (offsets, lengths)."""
    lengths = np.array([len(a) for a in arrays], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    np.save(path, np.concatenate(arrays).astype(np.float32) if arrays else np.zeros(0, np.float32))
    return offsets, lengths


class AudioStore:
    """Clips of one dataset at one sample rate, cached by data_prepare.py."""

    def __init__(self, root: Path, dataset: str, sr: int):
        self.meta = pd.read_csv(root / "cache" / "audio" / f"{dataset}.csv")
        self.flat = np.load(root / "cache" / "audio" / f"{dataset}_{sr}.npy", mmap_mode="r")
        self.off = self.meta[f"off_{sr}"].to_numpy()
        self.len = self.meta[f"len_{sr}"].to_numpy()
        self.sr = sr

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, i: int) -> np.ndarray:
        o = int(self.off[i])
        return np.array(self.flat[o:o + int(self.len[i])], dtype=np.float32)


# --------------------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float, hop_s: float | None = None) -> dict:
    """Detection metrics for one positive class (y_true in {0,1}, score = P(positive))."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = score >= threshold
    tp, fp = int(np.sum(pred & (y_true == 1))), int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"threshold": float(threshold), "precision": prec, "recall": rec,
           "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "pr_auc": float(average_precision_score(y_true, score)) if y_true.any() else float("nan"),
           "roc_auc": float(roc_auc_score(y_true, score)) if 0 < y_true.sum() < len(y_true) else float("nan"),
           "n_pos": int(y_true.sum()), "n_neg": int((y_true == 0).sum()), "false_positives": fp}
    if hop_s:
        hours = (y_true == 0).sum() * hop_s / 3600
        out["false_alarms_per_hour"] = fp / hours if hours else float("nan")
    return out


def best_threshold(y_true: np.ndarray, score: np.ndarray, beta: float = 2.0) -> float:
    """Threshold maximising F-beta (beta=2 weights recall twice as much: a missed cry costs more)."""
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(y_true, score)
    fb = (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-12)
    return float(t[int(np.argmax(fb[:-1]))])


def fold_summary(per_fold: list[dict], keys=("accuracy", "macro_f1", "balanced_accuracy")) -> dict:
    return {k: {"mean": float(np.mean([m[k] for m in per_fold])), "std": float(np.std([m[k] for m in per_fold]))}
            for k in keys}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- figures (light theme, report style)
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def mpl_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
        "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return plt


def titles(fig, title: str, subtitle: str = "") -> None:
    fig.text(0.0, 1.0, title, ha="left", va="bottom", fontsize=11, fontweight="bold", color=INK, transform=fig.transFigure)
    if subtitle:
        fig.text(0.0, 0.985, subtitle, ha="left", va="top", fontsize=8.5, color=INK2, transform=fig.transFigure)


def plot_confusion(cm, classes: list[str], title: str, subtitle: str, out: Path) -> None:
    """Row-normalised confusion matrix (recall per true class); labels on the diagonal and on cells >= 5%."""
    plt = mpl_style()
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(classes)
    size = 0.48 * n + 1.6
    fig, ax = plt.subplots(figsize=(size + 0.6, size - 0.6))
    ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("seq", SEQ_BLUE), vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i == j or norm[i, j] >= 0.05:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(n), [c.replace("_", " ") for c in classes], rotation=40, ha="right")
    ax.set_yticks(range(n), [c.replace("_", " ") for c in classes])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true class")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

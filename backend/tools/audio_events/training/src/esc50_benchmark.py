"""Extra check for the street method (team plan: "ESC-50 with its 5 predefined folds as an extra check").

    .venv/Scripts/python -I backend/tools/audio_events/training/src/esc50_benchmark.py

ESC-50 (2,000 clips of 5 s, 50 classes, 40 clips each) with its 5 official folds, never reshuffled. The same
recipe as the street tool: 4-s windows (2 per clip), frozen PANNs Cnn14_16k embedding + linear or MLP head, against
the MFCC + SVM / random forest baseline. For test fold k, the hyper-parameter is picked on fold k+1 (trained on
the other three) and the model is refit on all four training folds. Clip prediction = mean of its window
probabilities. No augmentation here, so this checks the method, not the served street model.
Writes reports/metrics/esc50_benchmark.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import METRICS_DIR, AudioStore, classification_metrics, data_root, fold_summary, log, save_json  # noqa: E402

GRIDS = {"svm": [1.0, 10.0, 100.0], "rf": [1, 4], "linear": [0.3, 3.0, 10.0, 30.0], "mlp": [0.03, 0.3, 3.0]}
FEATURES = {"svm": "mfcc", "rf": "mfcc", "linear": "panns", "mlp": "panns"}
NAMES = {"svm": "L1 MFCC + SVM", "rf": "L1 MFCC + random forest", "linear": "L3a PANNs + linear head",
         "mlp": "L3a PANNs + MLP head"}


def window_features(store: AudioStore, device: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    from features import mfcc_stats
    from tools.audio_events.audio import make_windows
    from tools.audio_events.pipeline import Backbone

    windows, clip_of = [], []
    for i in range(len(store)):
        w, _ = make_windows(store[i], 16000, 4.0, 2.0)
        windows.append(w)
        clip_of += [i] * len(w)
    windows = np.concatenate(windows)
    t = time.perf_counter()
    emb, _ = Backbone("Cnn14_16k", device=device, batch_size=64)(windows)
    log(f"PANNs embeddings for {len(windows)} windows in {time.perf_counter() - t:.0f}s")
    t = time.perf_counter()
    mfcc = np.stack([mfcc_stats(w, 16000) for w in windows])
    log(f"MFCC statistics in {time.perf_counter() - t:.0f}s")
    return {"panns": emb, "mfcc": mfcc}, np.array(clip_of)


def fit_model(kind: str, hp, x: np.ndarray, y: np.ndarray, n_classes: int, device: str):
    if kind in ("svm", "rf"):
        from train_classical import Model

        return Model(kind, hp, n_classes).fit(x, y)
    from train_heads import HeadModel

    return HeadModel(kind, hp, device).fit(x, y, n_classes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    args = ap.parse_args()
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = data_root(args.data_root)
    store = AudioStore(root, "esc50", 16000)
    meta = store.meta
    classes = sorted(meta["label"].unique())
    y_clip = meta["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    fold_clip = meta["fold"].to_numpy()
    feats, clip_of = window_features(store, device)
    y_win, fold_win = y_clip[clip_of], fold_clip[clip_of]

    def clip_probs(model, x: np.ndarray, clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = model.predict_proba(x)
        ids = np.unique(clips)
        return ids, np.stack([p[clips == i].mean(0) for i in ids])

    results = {}
    for kind, grid in GRIDS.items():
        x, t0, per_fold, chosen = feats[FEATURES[kind]], time.perf_counter(), [], {}
        for k in range(1, 6):
            v = k % 5 + 1
            inner = (fold_win != k) & (fold_win != v)
            best = (-1.0, None)
            for hp in grid:
                m = fit_model(kind, hp, x[inner], y_win[inner], len(classes), device)
                ids, p = clip_probs(m, x[fold_win == v], clip_of[fold_win == v])
                s = classification_metrics(y_clip[ids], p.argmax(1), classes)["macro_f1"]
                if s > best[0]:
                    best = (s, hp)
            chosen[k] = best[1]
            train = fold_win != k
            m = fit_model(kind, best[1], x[train], y_win[train], len(classes), device)
            ids, p = clip_probs(m, x[fold_win == k], clip_of[fold_win == k])
            per_fold.append(classification_metrics(y_clip[ids], p.argmax(1), classes))
            log(f"{NAMES[kind]} fold {k}: hp={best[1]} accuracy {per_fold[-1]['accuracy']:.3f} "
                f"macro-F1 {per_fold[-1]['macro_f1']:.3f}")
        s = fold_summary(per_fold)
        results[kind] = {"model": NAMES[kind], "summary": s, "chosen": chosen,
                         "per_fold": [{"fold": k + 1, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
                                      for k, m in enumerate(per_fold)],
                         "train_seconds": time.perf_counter() - t0}
        log(f"{NAMES[kind]}: accuracy {s['accuracy']['mean']:.3f} +- {s['accuracy']['std']:.3f}, "
            f"macro-F1 {s['macro_f1']['mean']:.3f} +- {s['macro_f1']['std']:.3f}")
    save_json(METRICS_DIR / "esc50_benchmark.json",
              {"dataset": "ESC-50", "clips": int(len(meta)), "classes": len(classes), "folds": "official 1-5",
               "windows_per_clip": 2, "protocol": "inner fold k+1 picks the hyper-parameter; refit on 4 folds",
               "results": results})


if __name__ == "__main__":
    main()

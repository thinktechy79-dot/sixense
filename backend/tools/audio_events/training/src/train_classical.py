"""Level 1: MFCC statistics (240 numbers per window) -> SVM (RBF) and random forest, with balanced class weights.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/train_classical.py

Same folds, windows and inner-validation rule as every level (cv.run_cv). The classical models are
trained on the original windows only (RBF-SVM training time grows with the square of the samples, so
the augmented views would make it ~9x slower); the neural levels use the augmented views.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import DETECTOR_CLASSES, data_root, seed_everything  # noqa: E402
from cv import run_cv  # noqa: E402
from tasks import TASK_NAMES, load_task, save_oof  # noqa: E402

GRIDS = {"svm": [1.0, 10.0, 100.0], "rf": [1, 4]}  # SVM C; forest min_samples_leaf


class Model:
    def __init__(self, kind: str, hp, n_classes: int):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        self.kind, self.n_classes = kind, n_classes
        self.est = (make_pipeline(StandardScaler(), SVC(C=hp, kernel="rbf", gamma="scale", class_weight="balanced"))
                    if kind == "svm" else
                    RandomForestClassifier(n_estimators=500, min_samples_leaf=hp, max_features="sqrt",
                                           class_weight="balanced_subsample", n_jobs=-1, random_state=0))

    def fit(self, x, y):
        self.est.fit(x, y)
        return self

    def predict_proba(self, x) -> np.ndarray:
        if self.kind == "rf":
            p = np.zeros((len(x), self.n_classes), np.float32)
            p[:, self.est.classes_] = self.est.predict_proba(x)
            return p
        d = self.est.decision_function(x)  # one-vs-rest scores; softmax keeps the argmax and the ranking per class
        e = np.exp(d - d.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def size(self) -> int:
        if self.kind == "svm":
            return int(self.est[-1].support_vectors_.size)
        return int(sum(t.tree_.node_count for t in self.est.estimators_))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--tasks", nargs="*", choices=TASK_NAMES, default=list(TASK_NAMES))
    ap.add_argument("--kinds", nargs="*", choices=list(GRIDS), default=list(GRIDS))
    args = ap.parse_args()
    root = data_root(args.data_root)
    feat = root / "cache" / "feat"
    seed_everything(0)
    for name in args.tasks:
        task = load_task(root, name)
        f = {v: np.load(feat / f"{task.source}_{v}.npy")[task.rows] for v in ("eval", "snr20", "snr10", "snr0")}
        extra = {}
        if name == "street":
            extra["unrelated"] = np.load(feat / "street_unrelated_eval.npy")
        if name == "baby_det":
            extra["ext"] = np.load(feat / "baby_ext_eval.npy")
        positive = DETECTOR_CLASSES.index("baby_cry") if name == "baby_det" else None
        for kind in args.kinds:
            res = run_cv(task, lambda x, y, hp: Model(kind, hp, task.n_classes).fit(x, y), GRIDS[kind], f["eval"], [f["eval"]],
                         noisy={k: f[k] for k in ("snr20", "snr10", "snr0")}, extra=extra, positive=positive,
                         label=f"{name}/L1_{kind}")
            model = f"L1_mfcc_{kind}"
            family = "MFCC stats + " + ("SVM (RBF)" if kind == "svm" else "random forest (500 trees)")
            meta = {"task": name, "model": model, "level": "1", "family": family, "chosen": res["chosen"],
                    "final_hp": res["final_hp"], "train_seconds": res["train_seconds"], "thresholds": res["thresholds"],
                    "final_threshold": res.get("final_threshold"), "params": res["final"].size()}
            save_oof(root, name, model, meta, probs=res["oof"], **res["noisy"], **res["extra"])


if __name__ == "__main__":
    main()

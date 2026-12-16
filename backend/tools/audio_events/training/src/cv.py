"""Leakage-safe cross-validation loop shared by the feature-based levels (1: MFCC + SVM/RF, 3a: PANNs + head).

For each test fold k: try every hyper-parameter setting on (train = all folds but k and k+1, validate = k+1),
keep the best by macro-F1, refit on all folds but k, predict fold k. Test folds only ever see the
original windows; training folds also use the augmented views. For the cry detector the decision
threshold (best F2 on the validation fold) is also fixed before fold k is scored.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Callable

import numpy as np

from common import best_threshold, log
from tasks import Task


def stack_views(views: list[np.ndarray], y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([v[mask] for v in views]), np.tile(y[mask], len(views))


def run_cv(task: Task, fit: Callable, grid: list, x_eval: np.ndarray, train_views: list[np.ndarray],
           noisy: dict[str, np.ndarray] | None = None, extra: dict[str, np.ndarray] | None = None,
           positive: int | None = None, label: str = "") -> dict:
    """fit(x, y, hp) -> object with predict_proba(x). Returns OOF probabilities and the final model's outputs."""
    n, c = len(task.rows), task.n_classes
    oof = np.zeros((n, c), np.float32)
    noisy_oof = {k: np.zeros((n, c), np.float32) for k in (noisy or {})}
    chosen, thresholds, t0 = {}, {}, time.perf_counter()
    for k in range(1, task.n_folds + 1):
        v = task.inner(k)
        tr_in, va, te = (task.folds != k) & (task.folds != v), task.folds == v, task.folds == k
        best = (-1.0, None, None)
        for hp in grid:
            if len(grid) == 1 and positive is None:
                best = (0.0, hp, None)
                break
            m = fit(*stack_views(train_views, task.y, tr_in), hp)
            p = np.zeros((n, c), np.float32)
            p[va] = m.predict_proba(x_eval[va])
            s = task.score(p, va)
            if s > best[0]:
                best = (s, hp, p[va])
        chosen[k] = best[1]
        if positive is not None and best[2] is not None:
            thresholds[k] = best_threshold((task.y[va] == positive).astype(int), best[2][:, positive])
        m = fit(*stack_views(train_views, task.y, task.folds != k), best[1])
        oof[te] = m.predict_proba(x_eval[te])
        for name, xn in (noisy or {}).items():
            noisy_oof[name][te] = m.predict_proba(xn[te])
        log(f"{label} fold {k}: hp={best[1]} test macro-F1={task.score(oof, te):.3f}")
    final_hp = Counter(map(repr, chosen.values())).most_common(1)[0][0]
    final_hp = next(h for h in chosen.values() if repr(h) == final_hp)
    final = fit(*stack_views(train_views, task.y, np.ones(n, bool)), final_hp)
    out = {"oof": oof, "noisy": noisy_oof, "chosen": {str(k): repr(h) for k, h in chosen.items()},
           "thresholds": thresholds, "final": final, "final_hp": final_hp,
           "extra": {name: final.predict_proba(x) for name, x in (extra or {}).items()},
           "train_seconds": time.perf_counter() - t0}
    if positive is not None:
        out["final_threshold"] = best_threshold((task.y == positive).astype(int), oof[:, positive])
    return out

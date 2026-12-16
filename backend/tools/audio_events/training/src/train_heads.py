"""Level 3a: frozen PANNs CNN14 embeddings -> linear or small MLP head. Exports the heads the API serves.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/train_heads.py [--tasks ...] [--export]

Cross-validation follows cv.run_cv (inner validation fold picks weight decay; the cry threshold is
fixed before the test fold is seen). Out-of-fold predictions go to data/runs/oof/ and are scored by
evaluate.py. With --export, the better head type per task is refit on all data and written to
tools/<tool>/weights/*.npz together with its calibrated thresholds.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import DETECTOR_CLASSES, TOOLS, data_root, log, seed_everything  # noqa: E402
from cv import run_cv  # noqa: E402
from tasks import TASK_NAMES, load_task, save_oof  # noqa: E402

GRIDS = {"linear": [0.3, 3.0, 10.0, 30.0], "mlp": [0.03, 0.3, 3.0]}  # AdamW weight decay
# task -> (tool folder, file name). Only the street head is served. The baby tasks are a supplementary
# experiment: the team plan makes baby_audio a pretrained demo with nothing trained, so they are not exported.
EXPORT = {"street": ("street_sounds", "street_head.npz")}


class HeadModel:
    """Standardiser + linear layer or 2-layer MLP, trained with class-weighted cross-entropy (AdamW, one-cycle)."""

    def __init__(self, kind: str, wd: float, device: str, epochs: int = 30, lr: float = 1e-3, batch: int = 256,
                 hidden: int = 512, seed: int = 0):
        self.kind, self.wd, self.device, self.epochs, self.lr = kind, wd, device, epochs, lr
        self.batch, self.hidden, self.seed = batch, hidden, seed

    def fit(self, x: np.ndarray, y: np.ndarray, n_classes: int) -> "HeadModel":
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        self.mean = x.mean(0).astype(np.float32)
        self.scale = (x.std(0) + 1e-6).astype(np.float32)
        xt = torch.from_numpy((x - self.mean) / self.scale).float().to(self.device)
        yt = torch.from_numpy(y.astype(np.int64)).to(self.device)
        d = x.shape[1]
        self.net = (nn.Linear(d, n_classes) if self.kind == "linear" else
                    nn.Sequential(nn.Dropout(0.2), nn.Linear(d, self.hidden), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(self.hidden, n_classes))).to(self.device)
        counts = np.bincount(y, minlength=n_classes)
        w = torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=self.device)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = self.epochs * math.ceil(len(y) / self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.1)
        gen = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(y), generator=gen).to(self.device)
            for b in range(0, len(y), self.batch):
                idx = perm[b:b + self.batch]
                loss = loss_fn(self.net(xt[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            xt = torch.from_numpy((np.asarray(x, np.float32) - self.mean) / self.scale).to(self.device)
            return torch.softmax(self.net(xt), dim=-1).cpu().numpy()

    def layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        import torch.nn as nn

        return [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy())
                for m in self.net.modules() if isinstance(m, nn.Linear)]


def load_views(root: Path, task, variants) -> dict[str, np.ndarray]:
    emb = root / "cache" / "emb"
    return {v: np.load(emb / f"{task.source}_{v}.npy", mmap_mode="r")[task.rows] for v in variants}


def run_task(root: Path, name: str, kind: str, device: str) -> dict:
    task = load_task(root, name)
    v = load_views(root, task, ["eval", "aug1", "aug2", "snr20", "snr10", "snr0"])
    extra = {}
    if name == "street":
        extra["unrelated"] = np.load(root / "cache" / "emb" / "street_unrelated_eval.npy")
    if name == "baby_det":
        extra["ext"] = np.load(root / "cache" / "emb" / "baby_ext_eval.npy")
    positive = DETECTOR_CLASSES.index("baby_cry") if name == "baby_det" else None

    def fit(x, y, wd):
        return HeadModel(kind, wd, device).fit(x, y, task.n_classes)

    res = run_cv(task, fit, GRIDS[kind], v["eval"], [v["eval"], v["aug1"], v["aug2"]],
                 noisy={f"snr{s}": v[f"snr{s}"] for s in (20, 10, 0)}, extra=extra, positive=positive,
                 label=f"{name}/L3a_{kind}")
    model = f"L3a_panns_{kind}"
    meta = {"task": name, "model": model, "level": "3a", "family": f"PANNs CNN14 frozen + {kind} head",
            "chosen": res["chosen"], "final_hp": res["final_hp"], "train_seconds": res["train_seconds"],
            "thresholds": res["thresholds"], "final_threshold": res.get("final_threshold"),
            "params": int(sum(w.size + b.size for w, b in res["final"].layers()))}
    save_oof(root, name, model, meta, probs=res["oof"], **res["noisy"], **res["extra"])
    res["model"], res["meta"] = model, meta
    return res


def export_head(name: str, res: dict, root: Path) -> Path:
    from tools.audio_events.heads import save_head

    task = load_task(root, name)
    final = res["final"]
    meta = {"task": name, "classes": task.classes, "kind": final.kind, "weight_decay": final.wd,
            "backbone": "Cnn14_16k" if name == "street" else "Cnn14_8k", "trained_on_windows": int(len(task.rows)),
            "created": time.strftime("%Y-%m-%d"), "model": res["model"]}
    if name == "street":
        # "no known street sound" when the best class score is below the 5th percentile of the
        # out-of-fold scores on real UrbanSound8K test clips (keeps ~95% of real street sounds)
        meta["unknown_threshold"] = float(np.percentile(res["oof"].max(1), 5))
    if name == "baby_det":
        meta["cry_threshold"] = float(res["final_threshold"])
    tool, fname = EXPORT[name]
    path = TOOLS / tool / "weights" / fname
    save_head(path, task.classes, final.mean, final.scale, final.layers(), meta)
    return path


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--tasks", nargs="*", choices=TASK_NAMES, default=list(TASK_NAMES))
    ap.add_argument("--kinds", nargs="*", choices=list(GRIDS), default=list(GRIDS))
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    root = data_root(args.data_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(0)
    for name in args.tasks:
        results = {kind: run_task(root, name, kind, device) for kind in args.kinds}
        if args.export and name in EXPORT:
            task = load_task(root, name)
            # pick the head type with the better mean per-fold macro-F1 (per clip for reason tasks)
            def mean_f1(r):
                return float(np.mean([task.score(r["oof"], task.folds == k) for k in range(1, task.n_folds + 1)]))
            best = max(results, key=lambda k: mean_f1(results[k]))
            path = export_head(name, results[best], root)
            log(f"{name}: exported {best} head (mean macro-F1 {mean_f1(results[best]):.3f}) -> {path}")


if __name__ == "__main__":
    main()

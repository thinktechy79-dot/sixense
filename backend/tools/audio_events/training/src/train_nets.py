"""Levels 2 and 3b: networks trained on the 4-s waveform windows.

    L2   small CNN (4 conv blocks, ~1.2 M parameters) on 64-band log-mel, trained from scratch
    L3b  PANNs CNN14 (AudioSet-pretrained) fine-tuned end to end with a new head

    .venv/Scripts/python -I backend/tools/audio_events/training/src/train_nets.py --model cnn --tasks street baby_det
    .venv/Scripts/python -I backend/tools/audio_events/training/src/train_nets.py --model panns --tasks street

Same windows, folds and fixed noisy test copies as every level. One fixed recipe per model (nothing
is tuned on test folds): AdamW + one-cycle LR, bf16 autocast, mixup, SpecAugment, class-weighted loss;
every training window is drawn at random from its original and 2 augmented views. For the cry
detector the decision threshold comes from an extra model trained without the inner validation fold
(the same rule as cv.run_cv). The final model (all folds) scores the external / unrelated sets and is
saved to data/runs/models/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from augment import noisy_copy  # noqa: E402
from common import DETECTOR_CLASSES, best_threshold, data_root, log  # noqa: E402
from tasks import TASK_NAMES, load_task, save_oof  # noqa: E402

RECIPES = {
    "cnn": dict(lr=3e-3, batch=64, wd=1e-2, mixup=0.2,
                epochs={"street": 30, "baby_det": 20, "baby_reason": 40, "baby_reason3": 40}),
    "panns": dict(lr=1e-4, head_lr=1e-3, batch=32, wd=1e-4, mixup=0.2,
                  epochs={"street": 10, "baby_det": 6, "baby_reason": 10, "baby_reason3": 10}),
}


class SmallCNN(nn.Module):
    """4 x (conv3x3-BN-ReLU x2, 2x2 avg-pool) on 64-band log-mel (same front end as PANNs), max+mean pooling."""

    def __init__(self, sample_rate: int, n_classes: int, widths=(32, 64, 128, 256)):
        super().__init__()
        from torchlibrosa.augmentation import SpecAugmentation
        from torchlibrosa.stft import LogmelFilterBank, Spectrogram

        n_fft, hop = (512, 160) if sample_rate == 16000 else (256, 80)
        self.spec = Spectrogram(n_fft=n_fft, hop_length=hop, win_length=n_fft, window="hann", center=True,
                                pad_mode="reflect", freeze_parameters=True)
        self.mel = LogmelFilterBank(sr=sample_rate, n_fft=n_fft, n_mels=64, fmin=50, fmax=sample_rate // 2,
                                    ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        self.specaug = SpecAugmentation(time_drop_width=32, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)
        chans = (1,) + tuple(widths)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True),
            nn.Conv2d(chans[i + 1], chans[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True))
            for i in range(len(widths)))
        self.head = nn.Linear(widths[-1], n_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=wav.device.type, enabled=False):
            x = self.mel(self.spec(wav.float()))
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        if self.training:
            x = self.specaug(x)
        for block in self.blocks:
            x = F.dropout(F.avg_pool2d(block(x), 2), p=0.1, training=self.training)
        x = x.mean(dim=3)
        x = x.max(dim=2)[0] + x.mean(dim=2)
        return self.head(F.dropout(x, p=0.3, training=self.training))


def build(kind: str, task) -> nn.Module:
    if kind == "cnn":
        return SmallCNN(task.sr, task.n_classes)
    from tools.audio_events.panns import Cnn14Classifier, load_cnn14
    from tools.audio_events.pipeline import find_backbone_checkpoint

    name = "Cnn14_16k" if task.sr == 16000 else "Cnn14_8k"
    return Cnn14Classifier(load_cnn14(name, find_backbone_checkpoint(name), "cpu"), task.n_classes)


def train_model(kind: str, task, views: list[np.ndarray], idx: np.ndarray, device: str, seed: int) -> nn.Module:
    r = RECIPES[kind]
    epochs, bs = r["epochs"][task.name], r["batch"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(kind, task).to(device)
    if kind == "panns":
        groups = [{"params": net.base.parameters(), "lr": r["lr"]}, {"params": net.head.parameters(), "lr": r["head_lr"]}]
        max_lr = [r["lr"], r["head_lr"]]
    else:
        groups, max_lr = net.parameters(), r["lr"]
    opt = torch.optim.AdamW(groups, lr=r["lr"], weight_decay=r["wd"])
    steps = len(idx) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=epochs * steps, pct_start=0.1)
    counts = np.bincount(task.y[idx], minlength=task.n_classes)
    w = torch.tensor(len(idx) / (task.n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    n_samples = views[0].shape[1]
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(idx)
        for b in range(steps):
            bi = perm[b * bs:(b + 1) * bs]
            which = rng.integers(0, len(views), len(bi))
            xb = np.empty((len(bi), n_samples), np.float32)
            for j, v in enumerate(views):
                if (which == j).any():
                    xb[which == j] = v[bi[which == j]]
            x = torch.from_numpy(xb).to(device, non_blocking=True)
            y = F.one_hot(torch.from_numpy(task.y[bi]).to(device), task.n_classes).float()
            lam = float(rng.beta(r["mixup"], r["mixup"]))
            p = torch.randperm(len(bi), device=device)
            x, y = lam * x + (1 - lam) * x[p], lam * y + (1 - lam) * y[p]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = net(x)
            loss = -(y * w * F.log_softmax(logits.float(), dim=-1)).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def predict(net: nn.Module, x: np.ndarray, device: str, bs: int = 64) -> np.ndarray:
    out = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[s:s + bs], dtype=np.float32)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out.append(torch.softmax(net(xb).float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def run(kind: str, name: str, root: Path, device: str) -> None:
    task = load_task(root, name)
    tdir = root / "cache" / "tasks"
    def load_view(v: str) -> np.ndarray:
        arr = np.load(tdir / f"{task.source}_{v}.npy")
        return arr if len(arr) == len(task.rows) else arr[task.rows]

    views = [load_view(v) for v in ("eval", "aug1", "aug2")]
    noise = np.load(tdir / f"noise_{task.sr}.npy")
    pos = DETECTOR_CLASSES.index("baby_cry") if name == "baby_det" else None
    n, c = len(task.rows), task.n_classes
    oof = np.zeros((n, c), np.float32)
    noisy = {f"snr{s}": np.zeros((n, c), np.float32) for s in (20, 10, 0)}
    thresholds, t0 = {}, time.perf_counter()
    for k in range(1, task.n_folds + 1):
        te = task.folds == k
        tf = time.perf_counter()
        if pos is not None:
            va = task.folds == task.inner(k)
            m = train_model(kind, task, views, np.flatnonzero(~te & ~va), device, seed=100 + k)
            pv = predict(m, views[0][va], device)
            thresholds[k] = best_threshold((task.y[va] == pos).astype(int), pv[:, pos])
            del m
        m = train_model(kind, task, views, np.flatnonzero(~te), device, seed=k)
        oof[te] = predict(m, views[0][te], device)
        for s in (20, 10, 0):
            noisy[f"snr{s}"][te] = predict(m, noisy_copy(views[0][te], noise, s, index=task.rows[te]), device)
        log(f"{name}/{kind} fold {k}: macro-F1 {task.score(oof, te):.3f} ({time.perf_counter() - tf:.0f}s)")
        del m
        torch.cuda.empty_cache()
    final = train_model(kind, task, views, np.arange(n), device, seed=0)
    extra = {}
    if name == "street":
        extra["unrelated"] = predict(final, np.load(tdir / "street_unrelated_eval.npy"), device)
    if name == "baby_det":
        extra["ext"] = predict(final, np.load(tdir / "baby_ext_eval.npy"), device)
    model = "L2_cnn" if kind == "cnn" else "L3b_panns_finetune"
    backbone = ("Cnn14_16k" if task.sr == 16000 else "Cnn14_8k") if kind == "panns" else None
    meta = {"task": name, "model": model, "level": "2" if kind == "cnn" else "3b",
            "family": "small CNN on log-mel (from scratch)" if kind == "cnn" else f"PANNs {backbone} fine-tuned",
            "recipe": {k: (v[name] if isinstance(v, dict) else v) for k, v in RECIPES[kind].items()},
            "train_seconds": time.perf_counter() - t0, "thresholds": thresholds,
            "final_threshold": best_threshold((task.y == pos).astype(int), oof[:, pos]) if pos is not None else None,
            "params": int(sum(p.numel() for p in final.parameters()))}
    save_oof(root, name, model, meta, probs=oof, **noisy, **extra)
    mdir = root / "runs" / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in final.state_dict().items()},
                "meta": {"backbone": backbone, "classes": task.classes, "task": name, "model": model,
                         "final_threshold": meta["final_threshold"]}},
               mdir / f"{name}__{model}.pt")
    log(f"{name}/{kind}: done in {(time.perf_counter() - t0) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--model", choices=list(RECIPES), required=True)
    ap.add_argument("--tasks", nargs="*", choices=TASK_NAMES, default=["street"])
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in args.tasks:
        run(args.model, name, data_root(args.data_root), device)


if __name__ == "__main__":
    main()

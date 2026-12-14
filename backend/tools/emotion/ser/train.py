"""Train on train, select on validation, then evaluate all frozen models on held-out speakers."""

import hashlib
import json
import random
import shutil
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import LABELS, SEED
from .audio import N, augment, mel, mfcc, read, wav_normalize
from .models import MelCNN

K = len(LABELS)
CLASSES = list(range(K))


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(
            f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)
        ),
        "uar": float(
            recall_score(y, p, labels=CLASSES, average="macro", zero_division=0)
        ),
    }


def cache_features(df, root, out):
    """One cache row per original; train rows also get one deterministic augmented view."""
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    sig = hashlib.sha256(
        (
            df.to_csv(index=False)
            + Path(__file__).with_name("audio.py").read_text()
            + "|v2|4sec|64mel|40mfcc"
        ).encode()
    ).hexdigest()
    marker = cache / "complete.txt"
    if (
        marker.exists()
        and marker.read_text() == sig
        and all(
            (cache / f"{k}.npy").exists()
            for k in ["wave", "length", "mel", "mfcc", "aug_mel", "aug_mfcc"]
        )
    ):
        return cache
    if marker.exists():
        marker.unlink()
    n = len(df)
    train_n = int((df.split == "train").sum())
    make = lambda name, shape, dtype: np.lib.format.open_memmap(
        cache / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
    )
    wave = make("wave", (n, N), "float32")
    length = make("length", (n,), "int32")
    m = make("mel", (n, 1, 64, 401), "float32")
    f = make("mfcc", (n, 160), "float32")
    am = make("aug_mel", (train_n, 1, 64, 401), "float32")
    af = make("aug_mfcc", (train_n, 160), "float32")
    rng = np.random.default_rng(SEED)
    j = 0
    for i, r in enumerate(df.itertuples(index=False)):
        y, l = read(root / r.path)
        wave[i] = y
        length[i] = l
        m[i] = mel(y)
        f[i] = mfcc(y, l)
        if r.split == "train":
            a = augment(y, l, rng)
            am[j] = mel(a)
            af[j] = mfcc(a, l)
            j += 1
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"Preprocessing {i + 1}/{n}", flush=True)
    for arr in [wave, length, m, f, am, af]:
        arr.flush()
    marker.write_text(sig)
    return cache


class AudioDataset(Dataset):
    def __init__(self, cache, ids, labels, kind, train=False, aug_map=None):
        self.ids = list(ids)
        self.labels = labels
        self.kind = kind
        self.train = train
        self.aug_map = aug_map or {}
        self.rng = np.random.default_rng(SEED)
        self.x = np.load(
            cache / ("mel.npy" if kind == "cnn" else "wave.npy"), mmap_mode="r"
        )
        self.n = np.load(cache / "length.npy", mmap_mode="r")
        self.aug = (
            np.load(cache / "aug_mel.npy", mmap_mode="r")
            if kind == "cnn" and train
            else None
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        i = self.ids[j]
        x = np.array(self.x[i], dtype=np.float32)
        n = int(self.n[i])
        y = int(self.labels[i])
        if self.kind == "cnn":
            if self.train and self.rng.random() < 0.5:
                x = np.array(self.aug[self.aug_map[i]], dtype=np.float32)
        else:
            if self.train and self.rng.random() < 0.5:
                x = augment(x, n, self.rng)
            x = wav_normalize(x, n)
        return torch.from_numpy(x), n, y


@torch.inference_mode()
def predict_deep(model, loader, device):
    model.eval()
    probs = []
    ys = []
    for x, n, y in loader:
        z = model(x.to(device), n.to(device))
        probs.append(z.softmax(1).cpu().numpy())
        ys.extend(y.tolist())
    return np.asarray(ys), np.concatenate(probs)


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def atomic_torch_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_deep(kind, cache, df, labels, out, args, device, ckpt):
    seed_all()
    ids = {
        s: np.flatnonzero(df.split.to_numpy() == s) for s in ("train", "val", "test")
    }
    amap = {int(i): j for j, i in enumerate(ids["train"])}
    batch = args.cnn_batch
    loaders = {
        s: DataLoader(
            AudioDataset(cache, ids[s], labels, kind, s == "train", amap),
            batch_size=batch,
            shuffle=s == "train",
            num_workers=0,
            generator=torch.Generator().manual_seed(SEED),
        )
        for s in ids
    }
    model = MelCNN().to(device)
    weights = len(ids["train"]) / (K * np.bincount(labels[ids["train"]], minlength=K))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01
    )
    epochs = args.cnn_epochs
    best = -1
    hist = []
    stale = 0
    start = 1
    folder = out / kind
    folder.mkdir(exist_ok=True)
    resume = ckpt / f"{kind}_resume.pt"
    best_path = ckpt / f"{kind}_best.pt"
    if resume.exists() and best_path.exists():
        # Trusted checkpoints created by this training script only; never load external checkpoint files.
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["epoch"] + 1
        best = saved["best"]
        hist = saved["hist"]
        stale = saved["stale"]
        torch.set_rng_state(saved["torch_rng"])
        loaders["train"].generator.set_state(saved["loader_rng"])
        loaders["train"].dataset.rng.bit_generator.state = saved["data_rng"]
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        print(f"Resuming {kind} at epoch {start}", flush=True)
    for epoch in range(start, epochs + 1) if stale < args.patience else []:
        model.train()
        total = 0
        seen = 0
        for step, (x, n, y) in enumerate(loaders["train"], 1):
            x, n, y = x.to(device), n.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            z = model(x, n)
            loss = criterion(z, y)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite {kind} training loss at epoch {epoch}, batch {step}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)
            if step % 100 == 0:
                print(
                    f"{kind} epoch {epoch}/{epochs}: {step}/{len(loaders['train'])} batches",
                    flush=True,
                )
        yt, p = predict_deep(model, loaders["val"], device)
        met = metrics(yt, p.argmax(1))
        row = {
            "epoch": epoch,
            "train_loss": total / seen,
            **{"val_" + k: v for k, v in met.items()},
        }
        hist.append(row)
        print(kind, row, flush=True)
        if met["uar"] > best + 1e-7:
            best = met["uar"]
            atomic_torch_save(model.state_dict(), best_path)
            stale = 0
        else:
            stale += 1
        atomic_torch_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "best": best,
                "hist": hist,
                "stale": stale,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()
                if device.type == "cuda"
                else None,
                "loader_rng": loaders["train"].generator.get_state(),
                "data_rng": loaders["train"].dataset.rng.bit_generator.state,
            },
            resume,
        )
        if stale >= args.patience:
            break
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    shutil.copy2(best_path, folder / "weights.pt")
    pd.DataFrame(hist).to_csv(folder / "history.csv", index=False)

    yt, p = predict_deep(model, loaders["val"], device)
    val = metrics(yt, p.argmax(1))
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val


def train_svm(cache, df, labels, out):
    f = np.load(cache / "mfcc.npy", mmap_mode="r")
    aug = np.load(cache / "aug_mfcc.npy", mmap_mode="r")
    train = df.split.to_numpy() == "train"
    val = df.split.to_numpy() == "val"
    X = np.concatenate([f[train], aug])
    y = np.tile(labels[train], 2)
    best = -1
    best_model = None
    trials = []
    for c in [1, 10, 30]:
        model = make_pipeline(
            StandardScaler(),
            SVC(
                C=c,
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=SEED,
            ),
        )
        model.fit(X, y)
        m = metrics(labels[val], model.predict_proba(f[val]).argmax(1))
        trials.append({"C": c, **m})
        print("svm", trials[-1], flush=True)
        if m["uar"] > best:
            best = m["uar"]
            best_model = model
            val_metrics = m
    folder = out / "svm"
    folder.mkdir(exist_ok=True)
    joblib.dump(best_model, folder / "model.joblib")
    pd.DataFrame(trials).to_csv(folder / "validation_trials.csv", index=False)
    return val_metrics


def plot_cm(y, p, path, title):
    cm = confusion_matrix(y, p, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=CLASSES,
        yticks=CLASSES,
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in CLASSES:
        for j in CLASSES:
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return cm

"""Reproducible CPU experiment. Each stage consumes the same frozen manifest."""

import argparse
import hashlib
import importlib.metadata as md
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import classification_report
from torch import nn

from . import LABELS, SEED
from .models import MelCNN
from .train import (
    CLASSES,
    K,
    cache_features,
    metrics,
    plot_cm,
    save_json,
    seed_all,
    train_deep,
    train_svm,
)
from .transfer import SHA, Tail, base_model, extract


def indices(df, split):
    return np.flatnonzero(df.split.to_numpy() == split)


def features(df, ids, folder):
    return torch.from_numpy(
        np.stack([np.load(folder / (df.sha256.iloc[i] + ".npy")) for i in ids])
    )


@torch.inference_mode()
def scores(net, x, batch=64):
    net.eval()
    return torch.cat([net(v).softmax(-1) for v in x.split(batch)]).numpy()


def fit_tail(df, y, a, folder):
    seed_all()
    train = indices(df, "train")
    val = indices(df, "val")
    x = features(df, train, a.repr)
    vx = features(df, val, a.repr)
    labels = torch.tensor(y[train])
    model = Tail(base_model(a.base)).train()
    model.mu.copy_(x[:, 8:].mean(0))
    model.sigma.copy_(x[:, 8:].std(0).clamp_min(1e-5))
    criterion = nn.CrossEntropyLoss(
        weight=len(train) / (K * labels.bincount().float()), label_smoothing=0.04
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layers.parameters(), "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 0.0005},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    folder.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1
    for epoch in range(1, 6):
        model.train()
        running = 0
        for batch in torch.randperm(len(train)).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[batch])
            loss = criterion(logits, labels[batch])
            if not torch.isfinite(loss):
                raise ValueError("Invalid training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += len(batch) * float(loss.detach())
        schedule.step()
        m = metrics(y[val], scores(model, vx).argmax(1))
        history.append(
            dict(
                epoch=epoch,
                train_loss=running / len(train),
                **{"val_" + k: v for k, v in m.items()},
            )
        )
        print(history[-1], flush=True)
        if m["uar"] > best:
            save_file(model.state_dict(), str(folder / "tail.safetensors"))
            best = m["uar"]
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)


def predict(kind, df, y, a, split):
    ids = indices(df, split)
    folder = a.out / kind
    if kind == "wav2vec2":
        net = Tail(base_model(a.base))
        net.load_state_dict(load_file(str(folder / "tail.safetensors")))
        p = scores(net, features(df, ids, a.repr))
    elif kind == "cnn":
        net = MelCNN()
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        x = np.load(a.out / "cache/mel.npy", mmap_mode="r")
        p = scores(net, torch.from_numpy(x[ids]), 32)
    else:
        svm = joblib.load(folder / "model.joblib")
        x = np.load(a.out / "cache/mfcc.npy", mmap_mode="r")
        p = svm.predict_proba(x[ids])
    assert (
        p.shape == (len(ids), K)
        and np.isfinite(p).all()
        and np.allclose(p.sum(1), 1, atol=1e-5)
    )
    return p


def record(df, y, a, kind, split, p):
    ids = indices(df, split)
    folder = a.out / kind
    pred = p.argmax(1)
    detail = df.iloc[ids][["path", "speaker", "corpus", "label"]].copy()
    detail["prediction"] = [LABELS[i] for i in pred]
    detail["confidence"] = p.max(1)
    for i, label in enumerate(LABELS):
        detail["p_" + label] = p[:, i]
    detail.to_csv(folder / f"{split}_predictions.csv", index=False)
    if split == "test":
        report = classification_report(
            y[ids],
            pred,
            labels=CLASSES,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        save_json(folder / "classification_report.json", report)
        cm = plot_cm(
            y[ids], pred, folder / "confusion_matrix.png", f"{kind} on unseen speakers"
        )
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
            folder / "confusion_matrix.csv"
        )
        for corpus in detail.corpus.unique():
            ix = (detail.corpus == corpus).to_numpy()
            save_json(folder / f"test_{corpus}.json", metrics(y[ids][ix], pred[ix]))
    return metrics(y[ids], pred)


def evaluate(df, y, a):
    out = a.out
    save_json(out / "run_status.json", {"complete": False})
    kinds = ("svm", "cnn", "wav2vec2")
    val = {k: record(df, y, a, k, "val", predict(k, df, y, a, "val")) for k in kinds}
    winner = max(kinds, key=lambda k: val[k]["uar"])
    weights = ["svm/model.joblib", "cnn/weights.pt", "wav2vec2/tail.safetensors"]
    selection = {
        "selected_model": winner,
        "labels": list(LABELS),
        "validation": val,
        "seed": SEED,
        "selection_split": "val",
        "primary_metric": "uar",
        "base_sha256": SHA,
        "settings": {
            "cnn_epochs_max": 20,
            "patience": 4,
            "cnn_batch": 32,
            "wav_epochs": 5,
            "wav_batch": 64,
            "wav_layers": [11, 12],
            "svm_C": [1, 10, 30],
        },
        "versions": {
            k: md.version(k)
            for k in [
                "torch",
                "numpy",
                "pandas",
                "librosa",
                "scipy",
                "soundfile",
                "scikit-learn",
                "transformers",
                "safetensors",
            ]
        },
        "sha256": {
            p: hashlib.sha256((out / p).read_bytes()).hexdigest()
            for p in weights + ["manifest.csv"]
        },
    }
    save_json(out / "selection.json", selection)
    print("Frozen before scoring test set:", winner, val, flush=True)
    rows = []
    for k in kinds:
        m = record(df, y, a, k, "test", predict(k, df, y, a, "test"))
        rows.append(
            dict(
                model=k,
                selected=k == winner,
                **{"val_" + j: v for j, v in val[k].items()},
                **{"test_" + j: v for j, v in m.items()},
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(out / "model_comparison.csv", index=False)
    print(data.to_string(index=False))
    save_json(
        out / "run_status.json",
        dict(
            complete=True,
            selected_model=winner,
            test_target_met=bool(data.loc[data.selected, "test_uar"].iloc[0] >= 0.6),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["features", "svm", "cnn", "prefix", "finetune", "evaluate"]
    )
    for name, default in [
        ("out", "artifacts"),
        ("data", "data"),
        ("repr", "repr"),
        ("base", "pretrained"),
    ]:
        p.add_argument("--" + name, type=Path, default=Path(default))
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    seed_all()
    df = pd.read_csv(a.out / "manifest.csv")
    assert df.groupby("speaker").split.nunique().max() == 1 and df.sha256.is_unique
    assert set(df.loc[df.corpus == "tess", "split"]) == {"train"}
    assert df.groupby("corpus").speaker.nunique().to_dict() == {
        "cremad": 91,
        "ravdess": 24,
        "tess": 2,
    }
    assert df.split.value_counts().to_dict() == dict(train=8253, val=1318, test=1318)
    y = df.label.map(LABELS.index).to_numpy()
    if a.stage == "features":
        cache_features(df, a.data, a.out)
    elif a.stage == "prefix":
        extract(df, a.data, a.repr, a.base, a.threads)
    elif a.stage == "svm":
        train_svm(a.out / "cache", df, y, a.out)
    elif a.stage == "cnn":
        a.cnn_epochs = 20
        a.cnn_batch = 32
        a.patience = 4
        ckpt = a.out / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        train_deep("cnn", a.out / "cache", df, y, a.out, a, torch.device("cpu"), ckpt)
    elif a.stage == "finetune":
        fit_tail(df, y, a, a.out / "wav2vec2")
    else:
        evaluate(df, y, a)


if __name__ == "__main__":
    main()

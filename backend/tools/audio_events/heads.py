"""Small classifiers on top of the 2048-d PANNs embedding, stored as .npz (plain arrays, no pickle).

A head is a standardiser (mean, scale) followed by one linear layer or a 2-layer MLP. Training lives
in training/src/train_heads.py; the API only needs numpy to run a head.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class EmbeddingHead:
    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            self.classes = [str(c) for c in z["classes"]]
            self.mean = z["mean"].astype(np.float32)
            self.scale = z["scale"].astype(np.float32)
            self.layers = [(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(int(z["n_layers"]))]
            self.meta = json.loads(str(z["meta"]))

    def logits(self, embedding: np.ndarray) -> np.ndarray:
        h = (np.asarray(embedding, dtype=np.float32) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def predict_proba(self, embedding: np.ndarray) -> np.ndarray:
        return softmax(self.logits(embedding))


def save_head(path: str | Path, classes: list[str], mean: np.ndarray, scale: np.ndarray,
              layers: list[tuple[np.ndarray, np.ndarray]], meta: dict) -> None:
    arrays = {"classes": np.array(classes), "mean": np.asarray(mean, np.float32), "scale": np.asarray(scale, np.float32),
              "n_layers": np.array(len(layers)), "meta": np.array(json.dumps(meta))}
    for i, (w, b) in enumerate(layers):
        arrays[f"W{i}"] = np.asarray(w, np.float32)
        arrays[f"b{i}"] = np.asarray(b, np.float32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)

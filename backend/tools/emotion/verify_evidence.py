"""Recompute the metrics from saved predictions, without loading a model or audio."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

if __package__:
    from .ser import LABELS
else:
    from ser import LABELS


def verify(root):
    config = json.loads((root / "selection.json").read_text())
    assert tuple(config["labels"]) == LABELS
    manifest = pd.read_csv(root / "manifest.csv")
    assert (
        hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()
        == config["sha256"]["manifest.csv"]
    )
    assert manifest.sha256.is_unique and manifest.path.is_unique
    assert manifest.groupby("speaker").split.nunique().max() == 1
    assert set(manifest.loc[manifest.corpus == "tess", "split"]) == {"train"}
    data = pd.read_csv(root / "model_comparison.csv").set_index("model")
    assert set(data.index) == {"svm", "cnn", "wav2vec2"}
    assert (
        data.selected.sum() == 1
        and data.loc[data.selected].index[0]
        == data.val_uar.idxmax()
        == config["selected_model"]
    )
    for model, row in data.iterrows():
        for split in ["val", "test"]:
            y = pd.read_csv(root / model / (split + "_predictions.csv"))
            expected = manifest[manifest.split == split].reset_index(drop=True)
            for col in ["label", "speaker", "corpus", "path"]:
                assert y[col].equals(expected[col]), (model, split, col)
            p = y[["p_" + k for k in LABELS]].to_numpy()
            assert np.allclose(p.sum(1), 1, atol=1e-5) and np.all(p >= 0)
            assert np.allclose(p.max(1), y.confidence, atol=1e-6)
            assert np.array_equal(np.array(LABELS)[p.argmax(1)], y.prediction)
            a, b = y.label, y.prediction
            metrics = [
                accuracy_score(a, b),
                recall_score(a, b, average="macro"),
                f1_score(a, b, average="macro"),
            ]
            for name, value in zip(["accuracy", "uar", "macro_f1"], metrics):
                assert abs(row[split + "_" + name] - value) < 1e-10
                if split == "val":
                    assert abs(config["validation"][model][name] - value) < 1e-10
            if split == "test":
                cm = pd.read_csv(root / model / "confusion_matrix.csv", index_col=0)
                assert list(cm.index) == list(cm.columns) == list(LABELS)
                assert np.array_equal(cm, confusion_matrix(a, b, labels=LABELS))
    print(
        "Verified splits, predictions, selection, 18 metrics and three confusion matrices."
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).parent / "evidence"
    )
    print(verify(parser.parse_args().root).round(5).to_string())

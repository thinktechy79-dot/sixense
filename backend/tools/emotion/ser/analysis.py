"""Secondary analyses. Never called from model selection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import LABELS, SEED
from .train import metrics, save_json


def audit(folder):
    d = pd.read_csv(folder / "manifest.csv")
    waves = np.load(folder / "cache/wave.npy", mmap_mode="r")
    assert len(waves) == len(d)
    d["decoded"] = [hashlib.sha256(x).hexdigest() for x in waves]
    assert (
        d.decoded.is_unique
        and d.sha256.is_unique
        and d.groupby("speaker").split.nunique().max() == 1
    )
    save_json(
        folder / "signal_audit.json",
        dict(
            unique_waveforms=d.decoded.nunique(),
            speaker_overlap=False,
            operation="SHA-256 of mono float32 at 16 kHz after crop/pad",
            seed=SEED,
        ),
    )


def secondary(folder):
    config = json.loads((folder / "selection.json").read_text())
    d = pd.read_csv(folder / "manifest.csv")
    assert (
        config["sha256"]["manifest.csv"]
        == hashlib.sha256((folder / "manifest.csv").read_bytes()).hexdigest()
    )
    test = d[d.split == "test"].reset_index(drop=True)
    groups = test.groupby(["corpus", "speaker"], sort=True).indices
    rng = np.random.default_rng(SEED)
    N = 5000
    # Rows are paired across models. Each draw preserves the number of speakers per corpus.
    counts = [sum(k[0] == c for k in groups) for c in sorted(test.corpus.unique())]
    w = np.hstack([rng.multinomial(n, np.full(n, 1 / n), size=N) for n in counts])
    reliability = []
    stats = {}
    for model in ["svm", "cnn", "wav2vec2"]:
        pred = pd.read_csv(folder / model / "test_predictions.csv")
        assert pred.path.equals(test.path) and pred.label.equals(test.label)
        p = pred[["p_" + k for k in LABELS]].to_numpy()
        assert np.allclose(p.sum(1), 1, atol=1e-5) and np.all(p >= 0)
        assert np.array_equal(pred.prediction, np.asarray(LABELS)[p.argmax(1)])
        classes = np.array(pred.label)[:, None] == np.array(LABELS)[None, :]
        hits = classes & (pred.prediction == pred.label).to_numpy()[:, None]
        confidence = p.max(1)
        correct = hits.any(1)
        # A descriptive reliability check, with the serving threshold fixed before evaluation.
        for lo_bound, hi_bound in [(0, 0.5), (0.5, 1.01), (0, 1.01)]:
            ix = (confidence >= lo_bound) & (confidence < hi_bound)
            if ix.any():
                reliability.append(
                    dict(
                        model=model,
                        score_min=lo_bound,
                        score_max=min(hi_bound, 1.0),
                        clips=int(ix.sum()),
                        coverage=ix.mean(),
                        avg_score=confidence[ix].mean(),
                        accuracy=correct[ix].mean(),
                    )
                )
        denominator = np.array([classes[ix].sum(0) for ix in groups.values()])
        numerator = np.array([hits[ix].sum(0) for ix in groups.values()])
        stats[model] = ((w @ numerator) / (w @ denominator)).mean(1)
    pd.DataFrame(reliability).to_csv(folder / "reliability.csv", index=False)
    primary = pd.read_csv(folder / "model_comparison.csv").set_index("model")
    assert primary.val_uar.idxmax() == config["selected_model"]
    records = []
    for model, values in stats.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        dlo, dhi = np.quantile(values - stats["svm"], [0.025, 0.975])
        records.append(
            dict(
                model=model,
                uar=primary.loc[model, "test_uar"],
                lo=lo,
                hi=hi,
                delta_vs_svm=primary.loc[model, "test_uar"]
                - primary.loc["svm", "test_uar"],
                delta_lo=dlo,
                delta_hi=dhi,
                replicates=N,
                seed=SEED,
            )
        )
    pd.DataFrame(records).to_csv(folder / "speaker_bootstrap.csv", index=False)
    # Separate diagnostic, fixed C, hard SVC decisions. No augmentation or TESS here.
    x = np.load(folder / "cache/mfcc.npy")
    y = d.label.map(LABELS.index).to_numpy()
    output = []
    for source in ("cremad", "ravdess"):
        train = (d.corpus == source) & (d.split == "train")
        clf = make_pipeline(
            StandardScaler(), SVC(C=10, kernel="rbf", class_weight="balanced")
        )
        clf.fit(x[train], y[train])
        for target in ("cremad", "ravdess"):
            idx = (d.corpus == target) & (d.split == "test")
            result = metrics(y[idx], clf.predict(x[idx]))
            output.append(
                dict(
                    train_corpus=source,
                    test_corpus=target,
                    n_train=int(train.sum()),
                    n_test=int(idx.sum()),
                    **result,
                )
            )
    pd.DataFrame(output).to_csv(folder / "corpus_transfer.csv", index=False)
    print(
        pd.DataFrame(records).to_string(index=False),
        pd.DataFrame(output).to_string(index=False),
        sep="\n",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    audit(a.out)
    if not a.audit_only:
        secondary(a.out)

"""Step 3 - level 1 of the plan: simple baselines (SVM and Random Forest on MFCC features).

    python train_baselines.py

MFCC are 40 numbers per moment that describe the "colour" of the sound. We add how they change over time
(delta and delta-delta), then keep the average and the spread over the clip: 40 x 3 x 2 = 240 numbers per clip.
Trained on ASVspoof train; settings chosen on ASVspoof dev; the test sets are only scored.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # 16 processes with one thread each, instead of 16 x 32 threads

import numpy as np

from common import CACHE, RUNS, Clips, eer, log, save_json, save_scores, seed_everything

SPLITS = ["la_train", "la_dev", "la_eval", "itw"]


def mfcc_summary(job: tuple[str, int, int]) -> np.ndarray:
    import librosa

    split, first, last = job
    clips, rows = Clips(split), []
    for i in range(first, last):
        x = clips[i]
        m = librosa.feature.mfcc(y=np.pad(x, (0, max(0, 4000 - len(x)))), sr=16000, n_mfcc=40, n_mels=80,
                                 n_fft=512, win_length=400, hop_length=160)
        full = np.concatenate([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)])
        rows.append(np.concatenate([full.mean(axis=1), full.std(axis=1)]))
    return np.array(rows, dtype=np.float32)


def features(split: str) -> np.ndarray:
    f = RUNS / "mfcc" / f"{split}.npy"
    if not f.exists():
        n = len(Clips(split))
        with ProcessPoolExecutor(16) as pool:
            x = np.concatenate(list(pool.map(mfcc_summary, [(split, i, min(i + 250, n)) for i in range(0, n, 250)])))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, x)
        log(f"{split}: MFCC features for {n} clips")
    return np.load(f)


def main() -> None:
    from joblib import Parallel, delayed
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    seed_everything()
    x = {s: features(s) for s in SPLITS if (CACHE / f"{s}.csv").exists()}
    y = {s: Clips(s).label for s in x}
    # class_weight="balanced": the rare human clips (10%) count as much as the AI-generated ones
    candidates = {f"svm C={c}": make_pipeline(StandardScaler(), SVC(C=c, class_weight="balanced", cache_size=2000))
                  for c in (1, 10, 100)}
    candidates |= {f"rf min_leaf={m}": RandomForestClassifier(500, min_samples_leaf=m, class_weight="balanced_subsample",
                                                              n_jobs=16, random_state=0) for m in (1, 5)}

    def scores(model, data):  # the SVM predicts on one core, so split the clips over 16
        f = model.decision_function if hasattr(model, "decision_function") else lambda a: model.predict_proba(a)[:, 1]
        if not hasattr(model, "decision_function"):
            return f(data)
        return np.concatenate(Parallel(16, prefer="threads")(delayed(f)(part) for part in np.array_split(data, 64)))

    dev, fitted = {}, {}
    for name, model in candidates.items():
        fitted[name] = model.fit(x["la_train"], y["la_train"])
        dev[name] = eer(y["la_dev"], scores(model, x["la_dev"]))[0]
        log(f"{name}: dev EER {dev[name]:.2%}")
    chosen = {}
    for kind, out in (("svm", "level1_svm"), ("rf", "level1_rf")):
        best = min((n for n in dev if n.startswith(kind)), key=dev.get)
        chosen[out] = best
        for split in x:
            save_scores(out, split, scores(fitted[best], x[split]))
            log(f"{out} ({best}) {split}: EER {eer(y[split], scores(fitted[best], x[split]))[0]:.2%}")
    save_json(RUNS / "level1.json", {"dev_eer": dev, "chosen": chosen})


if __name__ == "__main__":
    main()

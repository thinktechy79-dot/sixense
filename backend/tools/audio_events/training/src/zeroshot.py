"""Level 0: zero-shot with the PANNs AudioSet tagger (no training on our data).

    .venv/Scripts/python -I backend/tools/audio_events/training/src/zeroshot.py

street    each UrbanSound8K class scores the highest probability among the AudioSet labels that name it
baby_det  cry = "Baby cry, infant cry"; speech = best of the speech labels; other = 1 - max(cry, speech).
          The cry threshold is still chosen on the inner validation fold, as for every level.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import DETECTOR_CLASSES, STREET_CLASSES, best_threshold, data_root, log  # noqa: E402
from tasks import load_task, save_oof  # noqa: E402

# AudioSet indices (class_labels_indices.csv)
STREET_MAP = {
    "air_conditioner": [413, 412],               # Air conditioning, Mechanical fan
    "car_horn": [308, 309, 318],                 # Vehicle horn, Toot, Air horn
    "children_playing": [71, 3, 13],             # Children playing, Child speech, Children shouting
    "dog_bark": [75, 74],                        # Bark, Dog
    "drilling": [425, 424],                      # Drill, Power tool
    "engine_idling": [352, 343, 344, 348, 349],  # Idling, Engine, Light/Medium/Heavy engine
    "gun_shot": [427, 428, 429, 430, 431],       # Gunshot, Machine gun, Fusillade, Artillery fire, Cap gun
    "jackhammer": [420],                         # Jackhammer
    "siren": [396, 322, 323, 324, 325, 397],     # Siren, Emergency vehicle, Police/Ambulance/Fire engine, Civil defense
    "street_music": [137, 138],                  # Music, Musical instrument
}
SPEECH, CRY = [0, 1, 2], 23  # Speech, Male speech, Female speech; Baby cry, infant cry


def street_scores(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return np.stack([a[:, STREET_MAP[c]].max(1) for c in STREET_CLASSES], axis=1)


def baby_scores(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    cry, speech = a[:, CRY], a[:, SPEECH].max(1)
    out = np.zeros((len(a), 3), np.float32)
    out[:, DETECTOR_CLASSES.index("adult_speech")] = speech
    out[:, DETECTOR_CLASSES.index("baby_cry")] = cry
    out[:, DETECTOR_CLASSES.index("other_sound")] = 1 - np.maximum(cry, speech)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    args = ap.parse_args()
    root = data_root(args.data_root)
    emb = root / "cache" / "emb"
    meta = {"model": "L0_zeroshot", "level": "0", "family": "PANNs AudioSet tagger, zero-shot (no training)",
            "params": 0, "train_seconds": 0.0}

    task = load_task(root, "street")
    load = lambda v: np.load(emb / f"street_{v}_audioset.npy")  # noqa: E731
    save_oof(root, "street", "L0_zeroshot", {**meta, "task": "street"}, probs=street_scores(load("eval")),
             **{f"snr{s}": street_scores(load(f"snr{s}")) for s in (20, 10, 0)},
             unrelated=street_scores(np.load(emb / "street_unrelated_eval_audioset.npy")))
    log("street: zero-shot scores saved")

    task = load_task(root, "baby_det")
    load = lambda v: np.load(emb / f"baby_{v}_audioset.npy")  # noqa: E731
    probs = baby_scores(load("eval"))
    pos = DETECTOR_CLASSES.index("baby_cry")
    thresholds = {}
    for k in range(1, task.n_folds + 1):
        va = task.folds == task.inner(k)
        thresholds[k] = best_threshold((task.y[va] == pos).astype(int), probs[va, pos])
    final_thr = best_threshold((task.y == pos).astype(int), probs[:, pos])
    save_oof(root, "baby_det", "L0_zeroshot", {**meta, "task": "baby_det", "thresholds": thresholds, "final_threshold": final_thr},
             probs=probs, **{f"snr{s}": baby_scores(load(f"snr{s}")) for s in (20, 10, 0)},
             ext=baby_scores(np.load(emb / "baby_ext_eval_audioset.npy")))
    log("baby_det: zero-shot scores saved")


if __name__ == "__main__":
    main()

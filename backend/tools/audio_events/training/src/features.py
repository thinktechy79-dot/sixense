"""Level 1 features: 40 MFCC + delta + delta-delta, summarised by mean and std over time (240 numbers per window).

    .venv/Scripts/python -I backend/tools/audio_events/training/src/features.py --jobs 16

Computed on the same 4-s windows as every other level (and on the same fixed noisy copies).
Output: data/cache/feat/<task>_<variant>.npy (float32, n x 240), not committed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import cache_dir, data_root, log  # noqa: E402

VARIANTS = {"street": (16000, ["eval", "snr20", "snr10", "snr0"]), "street_unrelated": (16000, ["eval"]),
            "baby": (8000, ["eval", "snr20", "snr10", "snr0"]), "baby_ext": (8000, ["eval"])}


def mfcc_stats(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    n_fft = 512 if sr == 16000 else 256  # 32 ms, same front-end resolution as the CNNs
    m = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=40, n_fft=n_fft, hop_length=sr // 100, n_mels=64, fmin=50, fmax=sr // 2)
    f = np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)])
    return np.concatenate([f.mean(axis=1), f.std(axis=1)]).astype(np.float32)


def chunk_features(path: str, start: int, stop: int, sr: int, snr: float | None, noise_path: str) -> np.ndarray:
    from augment import noisy_copy

    x = np.asarray(np.load(path, mmap_mode="r")[start:stop], dtype=np.float32)
    if snr is not None:
        x = noisy_copy(x, np.load(noise_path), snr, offset=start)
    return np.stack([mfcc_stats(w, sr) for w in x])


def main() -> None:
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    root = data_root(args.data_root)
    tasks, out = root / "cache" / "tasks", cache_dir(root, "feat")
    for task, (sr, variants) in VARIANTS.items():
        n = len(np.load(tasks / f"{task}_eval.npy", mmap_mode="r"))
        for var in variants:
            if (out / f"{task}_{var}.npy").exists():
                continue
            t = time.perf_counter()
            snr = float(var[3:]) if var.startswith("snr") else None
            parts = Parallel(n_jobs=args.jobs)(
                delayed(chunk_features)(str(tasks / f"{task}_eval.npy"), s, min(s + 256, n), sr, snr, str(tasks / f"noise_{sr}.npy"))
                for s in range(0, n, 256))
            np.save(out / f"{task}_{var}.npy", np.concatenate(parts))
            log(f"{task}/{var}: {n} windows in {time.perf_counter() - t:.0f}s")


if __name__ == "__main__":
    main()

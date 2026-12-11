"""Decode every clip once through the API's own loader and cache it as 16 kHz and 8 kHz mono float32.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/data_prepare.py --jobs 16

Train/serve parity: each file goes through core.preprocessing.load_and_preprocess (exactly what the
API runs on an upload) to 16 kHz; the 8 kHz copy is then made with tools.audio_events.audio.resample,
the same call the baby predictor makes on API audio.

Output (data/cache/audio/, not committed)
    <dataset>_16000.npy, <dataset>_8000.npy   all clips concatenated (float32)
    <dataset>.csv                             one row per clip: label, fold, group, offsets and lengths
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import cache_dir, data_root, log, save_ragged  # noqa: E402
from investigate import load_donateacry, load_esc50, load_librispeech, load_us8k  # noqa: E402

RATES = (16000, 8000)
DATASETS = {"donateacry": load_donateacry, "esc50": load_esc50, "librispeech": load_librispeech, "us8k": load_us8k}


def decode(path: str) -> tuple[np.ndarray, np.ndarray]:
    from core.preprocessing import load_and_preprocess
    from tools.audio_events.audio import resample

    x16, _ = load_and_preprocess(Path(path).read_bytes(), target_sr=16000)
    x16 = np.asarray(x16, dtype=np.float32)
    return x16, resample(x16, 16000, 8000)


def main() -> None:
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", nargs="*", choices=list(DATASETS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    root = data_root(args.data_root)
    out = cache_dir(root, "audio")
    for name in args.only or DATASETS:
        if (out / f"{name}.csv").exists() and not args.force:
            log(f"{name}: cached already (use --force to rebuild)")
            continue
        df = DATASETS[name](root / "raw")
        t = time.perf_counter()
        res = Parallel(n_jobs=args.jobs, batch_size=16)(delayed(decode)(p) for p in df["path"])
        for k, sr in enumerate(RATES):
            off, ln = save_ragged(out / f"{name}_{sr}.npy", [r[k] for r in res])
            df[f"off_{sr}"], df[f"len_{sr}"] = off, ln
        df.to_csv(out / f"{name}.csv", index=False)
        hours = df["len_16000"].sum() / 16000 / 3600
        log(f"{name}: {len(df)} clips, {hours:.2f} h, decoded in {time.perf_counter() - t:.0f}s")


if __name__ == "__main__":
    main()

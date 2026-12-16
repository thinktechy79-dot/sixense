"""PANNs CNN14 embeddings (level 3a input) and AudioSet probabilities (level 0) for every task window.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/extract_embeddings.py --device cuda

Runs tools.audio_events.pipeline.Backbone, the class the API uses, in float32 with TF32 off, so
these embeddings match what the server computes (checked: CPU vs GPU differ by ~1e-6).

Output (data/cache/emb/, not committed)
    <task>_<variant>.npy           float32 (n, 2048)
    <task>_<variant>_audioset.npy  float16 (n, 527)
Variants: eval, aug1, aug2; snr20 / snr10 / snr0 = test windows mixed with ambient noise.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from augment import noisy_copy  # noqa: E402
from common import cache_dir, data_root, log  # noqa: E402

SNRS = (20, 10, 0)
TASKS = {  # task: (backbone, sample rate, variants)
    "street": ("Cnn14_16k", 16000, ["eval", "aug1", "aug2", "snr20", "snr10", "snr0"]),
    "street_unrelated": ("Cnn14_16k", 16000, ["eval"]),
    "baby": ("Cnn14_8k", 8000, ["eval", "aug1", "aug2", "snr20", "snr10", "snr0"]),
    "baby_ext": ("Cnn14_8k", 8000, ["eval"]),
}


def main() -> None:
    import torch

    from tools.audio_events.pipeline import Backbone

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", nargs="*", choices=list(TASKS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    root = data_root(args.data_root)
    tasks, out = root / "cache" / "tasks", cache_dir(root, "emb")
    backbones: dict[str, Backbone] = {}
    for task in args.only or TASKS:
        name, sr, variants = TASKS[task]
        if name not in backbones:
            backbones[name] = Backbone(name, device=args.device, batch_size=64)
        bb = backbones[name]
        noise = np.load(tasks / f"noise_{sr}.npy")
        for var in variants:
            dest = out / f"{task}_{var}.npy"
            if dest.exists() and not args.force:
                log(f"{task}/{var}: exists")
                continue
            src = np.load(tasks / f"{task}_{'eval' if var.startswith('snr') else var}.npy", mmap_mode="r")
            t, embs, probs = time.perf_counter(), [], []
            for s in range(0, len(src), 2048):
                chunk = np.asarray(src[s:s + 2048], dtype=np.float32)
                if var.startswith("snr"):
                    chunk = noisy_copy(chunk, noise, float(var[3:]), offset=s)
                e, p = bb(chunk)
                embs.append(e)
                probs.append(p.astype(np.float16))
            np.save(dest, np.concatenate(embs))
            np.save(out / f"{task}_{var}_audioset.npy", np.concatenate(probs))
            log(f"{task}/{var}: {len(src)} windows in {time.perf_counter() - t:.0f}s")


if __name__ == "__main__":
    main()

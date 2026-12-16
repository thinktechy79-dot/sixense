"""CPU-friendly partial fine-tuning of facebook/wav2vec2-base.
The frozen prefix is cached once. The exact same pooling is used in production.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import LABELS
from .audio import read, wav_normalize

BASE = "facebook/wav2vec2-base"
SHA = "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21"
CONFIG_SHA = "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae"
TOKENS = 8
WIDTH = 768


def bucket(n):
    return (int(n) + 3999) // 4000 * 4000


def base_model(folder):
    from transformers import Wav2Vec2Model

    if (
        hashlib.sha256((Path(folder) / "config.json").read_bytes()).hexdigest()
        != CONFIG_SHA
    ):
        raise ValueError("Unexpected Wav2Vec2 configuration")
    with (Path(folder) / "pytorch_model.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected Wav2Vec2 checkpoint")
    model = Wav2Vec2Model.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=False
    )
    return model.eval().requires_grad_(False)


class Prefix(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.encoder.layers = self.base.encoder.layers[:10]

    def forward(self, x, n):
        h = self.base(x, output_hidden_states=True).hidden_states
        lengths = self.base._get_feat_extract_output_lengths(n)
        rows = []
        for i, L in enumerate(lengths.tolist()):
            v = h[10][i, :L]
            pooled = F.adaptive_avg_pool1d(v.T, TOKENS).T
            stats = [
                t
                for k in (4, 7, 10)
                for t in (h[k][i, :L].mean(0), h[k][i, :L].std(0, unbiased=False))
            ]
            rows.append(torch.cat([pooled, torch.stack(stats)]))
        return torch.stack(rows)


class Tail(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.layers = base.encoder.layers[10:].requires_grad_(True)
        assert len(self.layers) == 2
        for layer in self.layers:
            layer.gradient_checkpointing = False
        self.register_buffer("mu", torch.zeros(6, WIDTH))
        self.register_buffer("sigma", torch.ones(6, WIDTH))
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(8 * WIDTH, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, len(LABELS)),
        )

    def forward(self, x):
        h = x[:, :TOKENS]
        for layer in self.layers:
            h = layer(h)[0]
        stats = ((x[:, TOKENS:] - self.mu) / self.sigma).clamp(-6, 6).flatten(1)
        return self.head(torch.cat([stats, h.mean(1), h.std(1, unbiased=False)], 1))


@torch.no_grad()
def extract(df, root, cache, base_dir, threads=6):
    torch.set_num_threads(threads)
    model = Prefix(base_model(base_dir)).eval()
    cache.mkdir(exist_ok=True, parents=True)
    # Content-addressed per-clip records allow safe restarts across identical files.
    import time

    start = time.time()
    rows = sorted(
        (
            bucket(round(r.duration * 16000)) if r.duration < 4 else 64000,
            r.sha256,
            r.path,
        )
        for r in df.itertuples()
        if not (cache / (r.sha256 + ".npy")).exists()
    )
    import itertools

    done = 0
    for _, group in itertools.groupby(rows, key=lambda r: r[0]):
        group = list(group)
        for j in range(0, len(group), 12):
            batch = group[j : j + 12]
            clips = [read(root / r[2]) for r in batch]
            lengths = torch.tensor([n for x, n in clips])
            size = bucket(lengths.max())
            x = torch.from_numpy(
                np.stack([wav_normalize(x, n)[:size] for x, n in clips])
            )
            z = model(x, lengths).cpu().numpy()
            assert np.isfinite(z).all()
            for (_, digest, _), v in zip(batch, z):
                tmp = cache / (digest + ".tmp.npy")
                np.save(tmp, v)
                tmp.replace(cache / (digest + ".npy"))
            done += len(batch)
            if done % 200 < 12 or done == len(rows):
                print(
                    "Wav2Vec 2.0 prefix",
                    done,
                    "/",
                    len(rows),
                    "elapsed",
                    round(time.time() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    import sys

    import pandas as pd

    extract(
        pd.read_csv(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        Path(sys.argv[4]),
        int(sys.argv[5]),
    )

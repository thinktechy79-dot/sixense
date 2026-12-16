"""Training batches with augmentation, and scoring of whole clips (used by the CNN and the XLS-R model).

Augmentation = random changes to the training audio only. It teaches the model that background noise, MP3
compression or phone quality do not make a voice fake. Validation and test clips are never changed.

Pitch shift and time stretch are left out on purpose: they leave the same kind of processing traces as a
voice generator, so a real voice would become a wrong example of "human".
"""
from __future__ import annotations

import io

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from common import Clips
from tools.deepfake.audio import SAMPLE_RATE, WINDOW, make_windows, repeat_to


# ------------------------------------------------------------------ augmentation
def add_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Background noise, from hiss (white) to rumble (brown), 10 to 40 dB quieter than the voice."""
    spectrum = np.fft.rfft(rng.standard_normal(len(x)))
    spectrum /= np.maximum(1, np.arange(len(spectrum))) ** rng.uniform(0, 1)
    noise = np.fft.irfft(spectrum, len(x))
    gain = np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) + 1e-12)) * 10 ** (-rng.uniform(10, 40) / 20)
    return x + gain * noise


def compress(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Save as MP3 or OGG and read it back, like a voice message or a social-media video."""
    buffer = io.BytesIO()
    peak = np.abs(x).max() + 1e-9
    kind, sub = [("MP3", "MPEG_LAYER_III"), ("OGG", "VORBIS")][rng.integers(2)]
    sf.write(buffer, 0.9 * x / peak, SAMPLE_RATE, format=kind, subtype=sub, compression_level=rng.uniform(0.2, 0.95))
    buffer.seek(0)
    y = sf.read(buffer, dtype="float32")[0]
    return repeat_to(y, len(x)) * peak


def phone(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Remove the high frequencies, like a phone line or a cheap microphone."""
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    cut = rng.uniform(3400, 7500)
    return np.fft.irfft(spectrum / np.sqrt(1 + (f / cut) ** 16), len(x))


def equalise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make some frequencies up to 8 dB louder or quieter, like a different microphone or room."""
    f = np.linspace(0, 1, len(x) // 2 + 1)
    gain_db = np.interp(f, np.linspace(0, 1, 8), rng.uniform(-8, 8, 8))
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain_db / 20), len(x))


EFFECTS = (add_noise, compress, phone, equalise)


class TrainWindows(Dataset):
    """One random 4-second window per clip and epoch, with augmentation."""

    def __init__(self, parts: list[tuple[str, np.ndarray]], augment: bool = True, seed: int = 0):
        self.items = [(split, int(i)) for split, rows in parts for i in rows]
        self.label = np.concatenate([Clips(split).label[rows] for split, rows in parts]).astype(np.float32)
        self.augment, self.seed, self.epoch, self.clips = augment, seed, 0, {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        split, i = self.items[k]
        if split not in self.clips:  # opened inside each worker process
            self.clips[split] = Clips(split)
        clips = self.clips[split]
        rng = np.random.default_rng((self.seed, self.epoch, k))
        # Half of the time the silence around the speech is removed, so it cannot become a clue.
        x = clips.trimmed(i) if self.augment and rng.random() < 0.5 else clips[i]
        if len(x) < 1600:
            x = clips[i]
        if len(x) > WINDOW:
            s = rng.integers(len(x) - WINDOW + 1)
            x = x[s:s + WINDOW]
        x = repeat_to(x, WINDOW)
        if self.augment and rng.random() < 0.8:
            for k_effect in rng.permutation(len(EFFECTS))[:rng.integers(1, 3)]:  # one or two effects
                x = EFFECTS[k_effect](x, rng)
        return torch.from_numpy(np.asarray(x, dtype=np.float32).copy()), self.label[k]


def train_loader(data: TrainWindows, batch_size: int, epoch: int, workers: int = 10) -> DataLoader:
    data.epoch = epoch
    generator = torch.Generator().manual_seed(1000 * data.seed + epoch)
    return DataLoader(data, batch_size, shuffle=True, drop_last=True, num_workers=workers, pin_memory=True,
                      generator=generator, prefetch_factor=4)


# ------------------------------------------------------------------ scoring
class ClipBatches(Dataset):
    """Groups of 24 clips, each cut into the same overlapping windows as in the app."""

    def __init__(self, split: str, rows: np.ndarray, trim: bool):
        self.split, self.rows, self.trim, self.clips = split, rows, trim, None

    def __len__(self) -> int:
        return -(-len(self.rows) // 24)

    def __getitem__(self, b: int):
        self.clips = self.clips or Clips(self.split)
        windows = [make_windows(self.clips.trimmed(i) if self.trim else self.clips[i])[0]
                   for i in self.rows[24 * b:24 * (b + 1)]]
        return torch.from_numpy(np.concatenate(windows)), torch.tensor([len(w) for w in windows])


@torch.inference_mode()
def score_clips(model, split: str, rows: np.ndarray | None = None, trim: bool = False, device: str = "cuda",
                workers: int = 8) -> np.ndarray:
    """One output per clip: the average over its windows. `model` maps (windows, samples) to scores or vectors."""
    rows = np.arange(len(Clips(split))) if rows is None else np.asarray(rows)
    out = []
    for windows, counts in DataLoader(ClipBatches(split, rows, trim), batch_size=None, num_workers=workers,
                                      pin_memory=True, prefetch_factor=4 if workers else None):
        y = []
        for chunk in windows.split(32):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                y.append(model(chunk.to(device, non_blocking=True)).float().cpu())
        out.extend(part.mean(0).numpy() for part in torch.cat(y).split(counts.tolist()))
    return np.stack(out)

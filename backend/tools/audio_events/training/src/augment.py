"""Augmentation for training folds only (test windows are never augmented).

Offline views (make_tasks.py): time stretch 0.9-1.1x, pitch shift +-2 semitones, random placement of
short clips, gain +-6 dB, coloured background noise at 10-30 dB SNR. On-the-fly (train_nets.py):
mixup and SpecAugment. noisy_copy() builds the fixed noisy test sets for the robustness check.
"""
from __future__ import annotations

import numpy as np

from common import BACKEND  # noqa: F401  (puts backend/ on sys.path)
from tools.audio_events.audio import fill_digital_silence, mix_at_snr, pad_to


def colored_noise(n: int, rng: np.random.Generator, exponent: float | None = None) -> np.ndarray:
    """Unit-variance noise with a 1/f^exponent power spectrum (0 white, 1 pink, 2 brown)."""
    exponent = float(rng.uniform(0.0, 2.0)) if exponent is None else exponent
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    y = np.fft.irfft(spec / f ** (exponent / 2), n)
    return (y / (np.std(y) + 1e-12)).astype(np.float32)


def augment_segment(seg: np.ndarray, sr: int, n: int, rng: np.random.Generator, anchor: int) -> np.ndarray:
    """One augmented n-sample training window cut from `seg` near sample `anchor`."""
    import librosa

    y, scale = np.asarray(seg, dtype=np.float32), 1.0
    if rng.random() < 0.5 and len(y) >= 4096:
        rate = float(rng.uniform(0.9, 1.1))
        y, scale = librosa.effects.time_stretch(y, rate=rate), 1.0 / rate
    if rng.random() < 0.5 and len(y) >= 4096:
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=float(rng.uniform(-2.0, 2.0)))
    y = fill_digital_silence(np.asarray(y, dtype=np.float32), sr, rng)
    if len(y) <= n:
        w = pad_to(y, n, sr, rng, offset="random")
    else:
        start = int(anchor * scale) + int(rng.integers(-sr // 2, sr // 2 + 1))
        start = int(np.clip(start, 0, len(y) - n))
        w = y[start:start + n]
    w = w * np.float32(10 ** (rng.uniform(-6.0, 6.0) / 20))
    if rng.random() < 0.5:
        w = mix_at_snr(w, colored_noise(n, rng), float(rng.uniform(10.0, 30.0)))
    return np.asarray(w, dtype=np.float32)


def augment_many(segs: list[np.ndarray], anchors: list[int], sr: int, n: int, seeds: list[int]) -> np.ndarray:
    return np.stack([augment_segment(s, sr, n, np.random.default_rng(seed), a) for s, a, seed in zip(segs, anchors, seeds)])


def noisy_copy(x: np.ndarray, noise_bank: np.ndarray, snr_db: float, offset: int = 0,
               index: np.ndarray | None = None) -> np.ndarray:
    """Deterministically mix every window with an ambient recording at `snr_db` (robustness test).

    Row r of a task's window array always gets the same noise recording, so every model level is
    scored on identical noisy inputs. x[i] is row `index[i]` if given, else row `offset + i`.
    """
    out = np.empty_like(x)
    for i in range(len(x)):
        r = int(index[i]) if index is not None else offset + i
        out[i] = mix_at_snr(x[i], noise_bank[(r * 7919 + int(snr_db) * 31) % len(noise_bank)], snr_db)
    return out

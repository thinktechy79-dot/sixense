import librosa
import numpy as np
import soundfile as sf

from . import MAX_SECONDS, SR

N = SR * MAX_SECONDS


def prepare(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)  # soundfile convention: samples x channels
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Invalid audio samples")
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("Invalid sample rate")
    if len(y) < 0.25 * sr:
        raise ValueError("Audio must be at least 0.25 seconds")
    if np.std(y) < 1e-5:
        raise ValueError("Audio is silent")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    # Fixed center crop, then zero-pad; no label-dependent trimming.
    if len(y) > N:
        start = (len(y) - N) // 2
        y = y[start : start + N]
    if np.std(y) < 1e-5:
        raise ValueError("Analyzed audio segment is silent")
    return np.pad(y, (0, N - len(y))).astype(np.float32), len(y)


def read(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return prepare(y, sr)


def augment(y, n, rng):
    y = y.copy()
    x = y[:n]
    gain = 10 ** (rng.uniform(-4, 4) / 20)
    rms = np.sqrt(np.mean(x * x))
    noise = rng.normal(0, rms * 10 ** (-rng.uniform(18, 30) / 20), n)
    y[:n] = np.clip(gain * x + noise, -1, 1)
    return y


def mfcc(y, n):
    x = y[:n]
    m = librosa.feature.mfcc(
        y=x, sr=SR, n_mfcc=40, n_fft=512, hop_length=160, n_mels=64
    )
    d = librosa.feature.delta(m, mode="nearest", width=9)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)


def mel(y):
    m = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=512, hop_length=160, n_mels=64, power=2.0
    )
    db = librosa.power_to_db(m, ref=np.max, top_db=80)
    return ((db + 80) / 80).astype(np.float32)[None, :, :]


def wav_normalize(y, n):
    y = y.copy()
    x = y[:n]
    y[:n] = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    y[n:] = 0
    return y

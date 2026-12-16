"""Signal helpers shared by training and the API, so both see exactly the same model inputs.

Every training window is built with `make_windows`, the same function the predictors call on
uploaded audio. Short clips are padded with low-level noise at the clip's own noise floor, never
with digital silence: a live microphone never produces exact zeros, and zero padding would let a
model learn "mostly silence => gun shot" from UrbanSound8K's many short clips.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
SILENCE_LEVEL = 1e-6  # |x| below this (-120 dBFS) counts as digital silence


def input_error(audio, sample_rate) -> str | None:
    """Why this audio cannot be analysed, in one sentence, or None when it is fine.

    The tools call this first. Without it, a corrupt recording would be read as silence, and the baby tool
    would answer "Quiet room" when in fact it heard nothing.
    """
    try:
        x = np.asarray(audio, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return "Audio samples must be numeric."
    if x.size == 0:
        return "The uploaded audio contains no samples."
    if not np.isfinite(x).all():
        return "Audio contains non-finite samples (the file is probably corrupt)."
    try:
        valid_rate = int(sample_rate) == sample_rate and sample_rate > 0
    except (TypeError, ValueError, OverflowError):
        valid_rate = False
    return None if valid_rate else "Sample rate must be a positive integer."


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Accept (samples,) or (channels, samples); return finite mono float32."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=0) if x.shape[0] <= x.shape[1] else x.mean(axis=1)
    x = x.reshape(-1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def resample(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Same call (librosa default soxr_hq) as backend/core/preprocessing.py."""
    if int(orig_sr) == int(target_sr):
        return np.asarray(x, dtype=np.float32)
    import librosa

    return librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def rms_dbfs(x: np.ndarray) -> float:
    if len(x) == 0:
        return -240.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + EPS))


def frame_rms(x: np.ndarray, sr: int, frame_s: float = 0.05) -> np.ndarray:
    n = max(1, int(frame_s * sr))
    k = len(x) // n
    if k == 0:
        return np.array([np.sqrt(np.mean(np.square(x, dtype=np.float64)))]) if len(x) else np.zeros(0)
    return np.sqrt(np.mean(np.square(x[: k * n].reshape(k, n), dtype=np.float64), axis=1))


def noise_floor_dbfs(x: np.ndarray, sr: int, lo: float = -80.0, hi: float = -50.0) -> float:
    """10th percentile of 50 ms frame levels, ignoring digital silence, clamped to [lo, hi] dBFS."""
    f = frame_rms(x, sr)
    f = f[f > SILENCE_LEVEL]
    if f.size == 0:
        return lo
    return float(np.clip(20 * np.log10(np.percentile(f, 10) + EPS), lo, hi))


def fill_digital_silence(x: np.ndarray, sr: int, rng: np.random.Generator, min_run_s: float = 0.02) -> np.ndarray:
    """Replace runs of exact zeros (>= 20 ms) with noise at the clip's noise floor."""
    z = np.abs(x) < SILENCE_LEVEL
    if not z.any():
        return x
    edges = np.diff(np.concatenate(([0], z.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = (ends - starts) >= max(1, int(min_run_s * sr))
    if not keep.any():
        return x
    level = 10 ** (noise_floor_dbfs(x, sr) / 20)
    y = np.array(x, dtype=np.float32, copy=True)
    for s, e in zip(starts[keep], ends[keep]):
        y[s:e] = rng.standard_normal(e - s).astype(np.float32) * level
    return y


def pad_to(x: np.ndarray, n: int, sr: int, rng: np.random.Generator, offset: int | str | None = None) -> np.ndarray:
    """Place `x` inside `n` samples of low-level noise (centered unless offset is an int or "random")."""
    if len(x) >= n:
        return np.asarray(x[:n], dtype=np.float32)
    level = 10 ** (noise_floor_dbfs(x, sr) / 20)
    out = (rng.standard_normal(n) * level).astype(np.float32)
    if offset is None:
        offset = (n - len(x)) // 2
    elif offset == "random":
        offset = int(rng.integers(0, n - len(x) + 1))
    out[offset: offset + len(x)] = x
    return out


def make_windows(x: np.ndarray, sr: int, win_s: float, hop_s: float,
                 rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows exactly as the API builds them.

    Returns windows (n_windows, win_s * sr) float32 and their start times in seconds. The last
    window is aligned to the end of the clip, and a clip shorter than one window is padded (centered).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    x = fill_digital_silence(np.asarray(x, dtype=np.float32), sr, rng)
    n, hop = int(round(win_s * sr)), int(round(hop_s * sr))
    if len(x) <= n:
        return pad_to(x, n, sr, rng)[None, :], np.zeros(1)
    starts = np.arange(0, len(x) - n + 1, hop)
    if starts[-1] + n < len(x):
        starts = np.append(starts, len(x) - n)
    windows = np.lib.stride_tricks.sliding_window_view(x, n)[starts]
    return np.ascontiguousarray(windows, dtype=np.float32), starts / sr


def loudest_window_start(x: np.ndarray, n: int) -> int:
    """Start sample of the n-sample window with the most energy (energy-aware crop)."""
    if len(x) <= n:
        return 0
    c = np.concatenate(([0.0], np.cumsum(np.square(x, dtype=np.float64))))
    return int(np.argmax(c[n:] - c[:-n]))


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add `noise` to `clean` at the given signal-to-noise ratio (RMS based)."""
    p_c = float(np.mean(np.square(clean, dtype=np.float64)))
    p_n = float(np.mean(np.square(noise, dtype=np.float64)))
    if p_c < EPS or p_n < EPS:
        return np.asarray(clean, dtype=np.float32)
    gain = np.sqrt(p_c / (p_n * 10 ** (snr_db / 10)))
    return (clean + gain * noise).astype(np.float32)


def check_input(x: np.ndarray, sr: int, max_s: float) -> tuple[np.ndarray, list[str], dict]:
    """Cap the duration and return plain-language warnings about the recording itself."""
    warnings: list[str] = []
    duration = len(x) / sr if sr else 0.0
    if duration > max_s:
        x = x[: int(max_s * sr)]
        warnings.append(f"Only the first {max_s:.0f} s of the {duration:.0f} s recording were analysed.")
    if 0 < duration < 0.5:
        warnings.append(f"Very short recording ({duration:.2f} s); the result may be unreliable.")
    level = rms_dbfs(x)
    clip_share = float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0
    if clip_share > 0.01:
        warnings.append(f"The recording is clipping ({clip_share:.0%} of samples at full scale); distortion can mislead the model.")
    info = {"duration_sec": round(duration, 2), "level_dbfs": round(level, 1)}
    return x, warnings, info

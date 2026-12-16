"""Unit tests for the shared signal code (no model weights needed)."""
import numpy as np
import pytest

from tools.audio_events.audio import (check_input, fill_digital_silence, loudest_window_start, make_windows,
                                      mix_at_snr, pad_to, rms_dbfs, to_mono_float32)
from tools.audio_events.heads import EmbeddingHead, save_head
from tools.audio_events.postprocess import label_events, median_smooth

SR = 16000


def tone(seconds, sr=SR, f=440.0, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_short_clip_padded_to_one_centered_window_without_digital_silence():
    w, starts = make_windows(tone(0.3), SR, 4.0, 2.0)
    assert w.shape == (1, 64000) and starts.tolist() == [0.0]
    assert np.mean(np.abs(w[0]) < 1e-6) < 0.001          # padding is low-level noise, not zeros
    mid = 32000
    assert np.abs(w[0, mid - 100:mid + 100]).max() > 0.2  # the tone sits in the middle
    assert rms_dbfs(w[0, :1000]) < -45                    # and the padding is quiet


def test_long_clip_windows_cover_the_end():
    w, starts = make_windows(tone(9.0), SR, 4.0, 2.0)
    assert w.shape == (4, 64000)
    assert starts.tolist() == [0.0, 2.0, 4.0, 5.0]        # last window aligned to the end


def test_exact_window_length_gives_one_window():
    w, _ = make_windows(tone(4.0), SR, 4.0, 2.0)
    assert w.shape == (1, 64000)


def test_windows_are_deterministic():
    a, _ = make_windows(tone(1.0), SR, 4.0, 2.0)
    b, _ = make_windows(tone(1.0), SR, 4.0, 2.0)
    assert np.array_equal(a, b)


def test_digital_silence_is_filled():
    x = np.concatenate([tone(1.0), np.zeros(SR, np.float32), tone(1.0)])
    y = fill_digital_silence(x, SR, np.random.default_rng(0))
    assert np.mean(np.abs(y[SR:2 * SR]) < 1e-6) < 0.01


def test_pad_random_offset_keeps_clip():
    x = tone(1.0)
    w = pad_to(x, 64000, SR, np.random.default_rng(3), offset="random")
    assert len(w) == 64000 and np.isclose(np.abs(w).max(), np.abs(x).max(), atol=1e-3)


def test_mix_at_snr_sets_level():
    rng = np.random.default_rng(0)
    clean, noise = tone(2.0), rng.standard_normal(2 * SR).astype(np.float32)
    mixed = mix_at_snr(clean, noise, 10.0)
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean((mixed - clean) ** 2))
    assert abs(snr - 10.0) < 0.01


def test_loudest_window():
    x = np.concatenate([np.zeros(SR * 3, np.float32), tone(4.0), np.zeros(SR, np.float32)])
    assert loudest_window_start(x, 4 * SR) == 3 * SR


def test_mono_and_checks():
    stereo = np.stack([tone(1.0), tone(1.0)])
    assert to_mono_float32(stereo).shape == (SR,)
    x, warnings, info = check_input(tone(90.0), SR, 60.0)
    assert len(x) == 60 * SR and any("first 60 s" in w for w in warnings) and info["duration_sec"] == 90.0
    _, warnings, _ = check_input(np.clip(tone(1.0, amp=3.0), -1, 1), SR, 60.0)
    assert any("clipping" in w for w in warnings)


def test_events_merge_consecutive_windows():
    labels = np.array([-1, 2, 2, 0, -1, 0])
    conf = np.array([0.1, 0.7, 0.9, 0.8, 0.2, 0.6])
    starts = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    ev = label_events(labels, conf, starts, 4.0, 13.0, ["a", "b", "c"])
    assert ev == [{"label": "c", "start_s": 2.0, "end_s": 8.0, "confidence": 0.9},
                  {"label": "a", "start_s": 6.0, "end_s": 10.0, "confidence": 0.8},
                  {"label": "a", "start_s": 10.0, "end_s": 13.0, "confidence": 0.6}]


def test_median_smooth_removes_single_spike():
    p = np.array([0.0, 0.0, 0.9, 0.0, 0.0])
    assert median_smooth(p, 3).max() == 0.0
    assert np.array_equal(median_smooth(p[:2], 3), p[:2])


def test_head_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    w1, b1 = rng.standard_normal((8, 5)), rng.standard_normal(8)
    w2, b2 = rng.standard_normal((3, 8)), rng.standard_normal(3)
    path = tmp_path / "h.npz"
    save_head(path, ["a", "b", "c"], np.zeros(5), np.ones(5), [(w1, b1), (w2, b2)], {"note": "x"})
    head = EmbeddingHead(path)
    x = rng.standard_normal((4, 5)).astype(np.float32)
    want = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
    assert head.classes == ["a", "b", "c"] and head.meta == {"note": "x"}
    assert np.allclose(head.logits(x), want, atol=1e-4)
    assert np.allclose(head.predict_proba(x).sum(1), 1.0)


@pytest.mark.parametrize("sr", [8000, 16000])
def test_window_count_at_both_rates(sr):
    w, s = make_windows(tone(10.0, sr=sr), sr, 4.0, 1.0)
    assert w.shape == (7, 4 * sr) and s[-1] == 6.0

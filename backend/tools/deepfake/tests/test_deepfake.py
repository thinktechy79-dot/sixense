"""Tests for the deepfake tool.

    cd backend && python -m pytest tools/deepfake/tests -q -rs

Tests that need the model are skipped when XLS-R is not downloaded, and tests on real clips are skipped when the
datasets are not on the computer.
"""
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.interface import PredictionResult
from tools.deepfake import DeepfakeDetectionTool
from tools.deepfake.audio import WINDOW, make_windows, speech_bounds
from tools.deepfake.predictor import AI, HUMAN

SR = 16000
DATA = Path(os.environ.get("SIXENSE_DATA", Path(__file__).resolve().parents[5] / "data"))
LA = DATA / "raw/asvspoof2019_la/LA"


def noise(seconds, sr=SR, level=0.1, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * sr)) * level).astype(np.float32)


def check(r: PredictionResult) -> PredictionResult:
    """Rules every answer must follow."""
    assert isinstance(r, PredictionResult) and r.tool == "deepfake" and 0 <= r.confidence <= 1
    assert r.primary_label in {HUMAN, AI, "Uncertain", "No speech detected", "Detection unavailable", "Model not loaded"}
    if r.scores:
        assert set(r.scores) == {HUMAN, AI} and abs(sum(r.scores.values()) - 1) < 1e-3
    json.dumps(r.model_dump())
    return r


# ------------------------------------------------------------------ small parts, no model needed
def test_short_clip_is_repeated_to_fill_the_window():
    x = noise(1.0)
    windows, starts = make_windows(x)
    assert windows.shape == (1, WINDOW) and starts.tolist() == [0]
    assert np.array_equal(windows[0, :SR], x) and np.array_equal(windows[0, SR:2 * SR], x)


def test_windows_cover_the_whole_clip():
    x = noise(9.3)
    windows, starts = make_windows(x)
    assert starts.tolist() == [0, 2, 4, 5.3]
    assert np.array_equal(windows[-1], x[-WINDOW:])


def test_speech_bounds_skip_the_silence_around_the_voice():
    x = np.concatenate([noise(1, level=1e-4), noise(2), noise(0.5, level=1e-4)])
    first, last = speech_bounds(x)
    assert abs(first / SR - 1) < 0.05 and abs(last / SR - 3) < 0.05


def test_equal_error_rate():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "src"))
    from common import eer

    label = np.array([0] * 4 + [1] * 4)
    assert eer(label, [1, 2, 3, 4, 5, 6, 7, 8])[0] == 0  # perfect
    assert eer(label, [8, 7, 6, 5, 4, 3, 2, 1])[0] == 1  # always wrong
    assert eer(label, [1, 2, 3, 6, 4, 7, 8, 9])[0] == 0.25  # one mistake of each kind out of four
    assert eer(label, np.zeros(8))[0] == 0.5  # no information


@pytest.mark.parametrize("audio,sample_rate,message", [
    (np.zeros(SR, np.float32), SR, "silent"), (np.zeros(0, np.float32), SR, "no samples"), (np.full(SR, np.nan, np.float32), SR, "non-finite"),
    (np.array([0.1, np.inf], np.float32), SR, "non-finite"), (np.array(["text"]), SR, "numeric"),
    (np.ones(8, np.float32), 0, "Sample rate"), (np.ones(8, np.float32), -1, "Sample rate"),
    (np.ones(8, np.float32), None, "Sample rate"),
], ids=["silence", "empty", "nan", "inf", "text", "rate_0", "rate_negative", "rate_none"])
def test_silent_or_invalid_audio_is_an_error_not_a_verdict(audio, sample_rate, message):
    """GitHub issue #16. No model needed: the input is checked first."""
    r = check(DeepfakeDetectionTool().predict(audio, sample_rate))
    assert r.status == "error" and r.primary_label == "Detection unavailable" and r.confidence == 0.0
    assert r.scores == {} and message in r.warnings[0]


def test_missing_model_gives_a_clear_message(tmp_path):
    tool = DeepfakeDetectionTool(model_path=str(tmp_path / "missing.npz"))
    tool.load_model()
    r = check(tool.predict(noise(1), SR))
    assert r.status == "error" and "download_weights" in " ".join(r.warnings)


# ------------------------------------------------------------------ with the model
@pytest.fixture(scope="module")
def tool():
    t = DeepfakeDetectionTool()
    t.load_model()
    if t.model is None:
        pytest.skip(f"deepfake model not available: {t.load_error}")
    return t


@pytest.mark.parametrize("audio,sr", [
    (noise(0.3), SR), (noise(90), SR),
    (np.stack([noise(5, 44100), noise(5, 44100, seed=1)]), 44100), (np.clip(noise(4, level=2), -1, 1), SR),
], ids=["very_short", "long_90s", "stereo_44k1", "clipping"])
def test_unusual_recordings_do_not_crash(tool, audio, sr):
    r = check(tool.predict(audio, sr))
    assert r.status == "prototype" and r.warnings


@pytest.mark.parametrize("dbfs", [-20, -45, -60, -75])
def test_noise_is_not_judged_as_a_voice(tool, dbfs):
    r = check(tool.predict(noise(5, level=10 ** (dbfs / 20)), SR))
    assert r.primary_label == "No speech detected" and r.scores == {}


def test_no_verdict_without_the_speech_check(tool, monkeypatch):
    """Regression: when its model was not downloaded, the check was skipped and plain noise came out as human."""
    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr("tools.audio_events.pipeline.shared_backbone", missing)
    other = DeepfakeDetectionTool()
    other.load_model()
    r = check(other.predict(noise(5), SR))
    assert r.status == "error" and r.primary_label == "Model not loaded" and "download_weights" in " ".join(r.warnings)


def asvspoof_clips(key: str, n: int = 20) -> list[Path]:
    protocol = LA / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    if not protocol.exists():
        pytest.skip("ASVspoof 2019 LA is not on this computer")
    rows = [line.split() for line in protocol.read_text().splitlines()]
    files = [LA / "ASVspoof2019_LA_eval/flac" / f"{r[1]}.flac" for r in rows if r[4] == key]
    return files[::len(files) // n][:n]


@pytest.mark.parametrize("key,label", [("bonafide", HUMAN), ("spoof", AI)])
def test_real_clips(tool, key, label):
    """Clips from the test set, spread over the file list. A few mistakes are allowed: the model is not perfect."""
    results = [check(tool.predict(*sf.read(f, dtype="float32"))) for f in asvspoof_clips(key)]
    assert sum(r.primary_label == label for r in results) >= 16, [r.primary_label for r in results]
    assert max(r.confidence for r in results) <= 0.99  # never claims to be certain
    d = results[0].details
    assert {"owner", "primary_metric", "target", "result", "model_state", "explanation", "timeline"} <= set(d)
    assert all(0 <= w["ai_probability"] <= 1 and w["end_s"] <= d["duration_sec"] + 0.1 for w in d["timeline"])


# ------------------------------------------------------------------ through the real API
@pytest.fixture(scope="module")
def client(tool):
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c


@pytest.mark.parametrize("fmt", ["wav", "webm"])
def test_api(client, fmt):
    """Upload through POST /api/predict/deepfake, as the dashboard does (webm = microphone recording)."""
    import imageio_ffmpeg

    buffer = io.BytesIO()
    sf.write(buffer, noise(6, 48000), 48000, format="WAV")
    data = buffer.getvalue()
    if fmt == "webm":
        data = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
                               "-c:a", "libopus", "-f", "webm", "pipe:1"], input=data, capture_output=True, check=True).stdout
    r = client.post("/api/predict/deepfake", files={"file": (f"clip.{fmt}", data, "application/octet-stream")})
    assert r.status_code == 200, r.text
    assert 5.5 <= check(PredictionResult(**r.json())).details["duration_sec"] <= 6.5

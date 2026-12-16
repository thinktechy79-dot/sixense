"""Predictor and API tests for street_sounds and baby_audio (skipped when the model weights are missing).

    cd backend && python -m pytest tools/audio_events/tests -q
"""
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.interface import PredictionResult
from tools.baby_audio import BabyAudioTool
from tools.street_sounds import StreetSoundsTool

SR = 16000
DATA = Path(os.environ.get("SIXENSE_DATA", Path(__file__).resolve().parents[5] / "data"))


@pytest.fixture(scope="module")
def street():
    tool = StreetSoundsTool()
    tool.load_model()
    if tool.backbone is None:
        pytest.skip(f"street model not available: {tool.load_error}")
    return tool


@pytest.fixture(scope="module")
def baby():
    tool = BabyAudioTool()
    tool.load_model()
    if tool.backbone is None:
        pytest.skip(f"baby model not available: {tool.load_error}")
    return tool


def noise_burst(seconds, sr=SR, amp=0.2, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * sr)) * amp).astype(np.float32)


def check(result: PredictionResult, tool: str):
    assert isinstance(result, PredictionResult) and result.tool == tool
    assert 0.0 <= result.confidence <= 1.0
    assert all(0.0 <= v <= 1.0 for v in result.scores.values())
    json.dumps(result.model_dump())  # everything must be JSON-serialisable
    return result


CASES = {
    "silence": (np.zeros(3 * SR, np.float32), SR),
    "very_short_0.3s": (noise_burst(0.3), SR),
    "long_90s": (noise_burst(90.0, amp=0.05), SR),
    "stereo_44k1": (np.stack([noise_burst(5.0, 44100), noise_burst(5.0, 44100, seed=1)]), 44100),
    "clipping": (np.clip(noise_burst(4.0, amp=2.0), -1, 1), SR),
}


@pytest.mark.parametrize("case", list(CASES))
def test_street_edge_cases(street, case):
    audio, sr = CASES[case]
    r = check(street.predict(audio, sr), "street_sounds")
    if case == "silence":
        assert r.primary_label.startswith("Silence")
    else:
        assert len(r.scores) == 10 and "safety_alert" in r.details and "events" in r.details
    if case == "long_90s":
        assert any("first 60 s" in w for w in r.warnings) and r.details["analysed_sec"] == 60.0
    if case == "very_short_0.3s":
        assert any("Very short" in w for w in r.warnings)


@pytest.mark.parametrize("case", list(CASES))
def test_baby_edge_cases(baby, case):
    audio, sr = CASES[case]
    r = check(baby.predict(audio, sr), "baby_audio")
    assert "parent_alert" in r.details or r.status == "error"
    assert r.status == "demo" and any("Pretrained demo" in w for w in r.warnings)
    assert set(r.scores) == {"Baby crying", "No baby crying"}
    if case == "silence":
        assert r.primary_label == "Quiet room" and r.details["parent_alert"] is False
    if case == "long_90s":
        assert any("first 60 s" in w for w in r.warnings)


def coloured(seconds, dbfs, exponent, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    y = np.fft.irfft(spec / f ** (exponent / 2), n)
    return (y / y.std() * 10 ** (dbfs / 20)).astype(np.float32)


@pytest.mark.parametrize("dbfs,exponent", [(-30, 1.0), (-50, 0.0), (-40, 2.0)])
def test_street_steady_noise_is_not_a_street_sound(street, dbfs, exponent):
    """Regression: before the street gate, plain noise came out as 'Car Horn' / 'Gun Shot' safety alerts."""
    r = check(street.predict(coloured(6.0, dbfs, exponent), SR), "street_sounds")
    assert r.primary_label == "No known street sound" and r.details["safety_alert"] is False


def test_baby_room_tone_is_not_a_cry(baby):
    """Regression: near-silent hiss used to be flagged as crying; the quiet rule and the detector must not fire."""
    assert check(baby.predict(coloured(6.0, -70, 0.0), SR), "baby_audio").primary_label == "Quiet room"
    for dbfs, exponent in [(-55, 1.0), (-40, 0.0), (-30, 2.0)]:
        r = check(baby.predict(coloured(6.0, dbfs, exponent), SR), "baby_audio")
        assert r.primary_label != "Baby crying" and r.details["parent_alert"] is False


@pytest.mark.parametrize("audio,sample_rate,message", [
    (np.zeros(0, np.float32), SR, "no samples"), (np.full(SR, np.nan, np.float32), SR, "non-finite"),
    (np.array([0.1, np.inf], np.float32), SR, "non-finite"), (np.array(["text"]), SR, "numeric"),
    (np.ones(8, np.float32), 0, "Sample rate"), (np.ones(8, np.float32), -1, "Sample rate"),
    (np.ones(8, np.float32), None, "Sample rate"),
], ids=["empty", "nan", "inf", "text", "rate_0", "rate_negative", "rate_none"])
@pytest.mark.parametrize("tool", [StreetSoundsTool, BabyAudioTool])
def test_invalid_audio_is_an_error(tool, audio, sample_rate, message):
    """Regression: a corrupt recording (NaN samples) used to come out as "Quiet room" or "Silence", 100% sure."""
    r = check(tool().predict(audio, sample_rate), tool.tool_name)  # no model needed: the input is checked first
    assert r.status == "error" and r.confidence == 0.0 and r.scores == {} and message in r.warnings[0]


def test_missing_weights_do_not_crash(tmp_path):
    tool = StreetSoundsTool()
    tool.cfg = {**tool.cfg, "head": str(tmp_path / "missing.npz")}
    tool.load_model()
    r = tool.predict(noise_burst(1.0), SR)
    assert r.status == "error" and "download_weights" in " ".join(r.warnings)


def clip(pattern):
    hits = sorted(DATA.glob(pattern)) if DATA.exists() else []
    if not hits:
        pytest.skip(f"dataset file not found: {pattern}")
    x, sr = sf.read(hits[0], dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


@pytest.mark.parametrize("pattern,label", [
    ("raw/urbansound8k/**/fold1/159738-8-0-0.wav", "Siren (Emergency Vehicle)"),
    ("raw/urbansound8k/**/fold1/7383-3-0-0.wav", "Dog Bark"),
    ("raw/urbansound8k/**/fold1/102305-6-0-0.wav", "Gun Shot"),
])
def test_street_real_clips(street, pattern, label):
    x, sr = clip(pattern)  # smoke test on known clips (they are in the training data of the final model)
    r = check(street.predict(x, sr), "street_sounds")
    assert r.primary_label == label
    if label != "Dog Bark":
        assert r.details["safety_alert"] is True


def test_street_alarm_only_when_unexplained(street):
    """Regression: the AudioSet tagger calls some sirens 'Car alarm'. That must not add an alarm on top of the
    siren the trained model already reports, while an alarm clock (no UrbanSound8K class) still raises one."""
    x, sr = clip("raw/esc50/**/1-76831-B-42.wav")  # ESC-50 siren; the old rule also flagged it as an alarm
    r = check(street.predict(x, sr), "street_sounds")
    assert r.primary_label == "Siren (Emergency Vehicle)" and r.details["alarm"] is None and r.details["safety_alert"]
    x, sr = clip("raw/esc50/**/5-250629-A-37.wav")  # ESC-50 clock_alarm
    r = check(street.predict(x, sr), "street_sounds")
    assert r.details["alarm"] is not None and r.details["safety_alert"]
    assert any("Possible alarm" in w for w in r.warnings)


def test_baby_real_clips(baby):
    hits = sorted(DATA.glob("raw/donateacry/**/hungry/*.wav"))[:5] if DATA.exists() else []
    if not hits:
        pytest.skip("Donate-a-Cry not found")
    clips = [sf.read(h, dtype="float32") for h in hits]
    x, sr = max(clips, key=lambda c: float(np.mean(c[0] ** 2)))  # a typical-loudness cry
    r = check(baby.predict(x, sr), "baby_audio")
    assert r.primary_label == "Baby crying" and r.details["parent_alert"] and r.details["cry_segments"]
    assert r.scores["Baby crying"] > 0.5 and "cry_reason" not in r.details  # cry vs. not-cry only (team plan)
    x, sr = clip("raw/esc50/**/1-187207-A-20.wav")  # ESC-50 crying_baby: full-band, a different source
    assert check(baby.predict(x, sr), "baby_audio").primary_label == "Baby crying"
    x, sr = clip("raw/librispeech/**/dev-clean/*/*/*.flac")
    r = check(baby.predict(x, sr), "baby_audio")
    assert r.primary_label == "No baby crying" and r.details["parent_alert"] is False


def test_evaluation_fields_and_shared_backbone(street, baby):
    """Team convention: every tool reports its owner, primary metric, target and model state in details."""
    keys = {"owner", "primary_metric", "target", "result", "model_state"}
    r = street.predict(noise_burst(5.0), SR)
    assert keys <= set(r.details) and r.status == "success" and r.details["target"] == ">= 0.80"
    r = baby.predict(noise_burst(5.0), SR)
    assert keys <= set(r.details) and r.status == "demo" and "no training" in r.details["model_state"]
    assert street.backbone is baby.backbone  # one Cnn14_16k in memory for both tools


# --------------------------------------------------------------------------- through the real API
@pytest.fixture(scope="module")
def client(street, baby):
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c


def wav_bytes(x, sr):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV")
    return buf.getvalue()


def webm_bytes(x, sr):
    """Encode like a browser MediaRecorder (webm/opus) with the ffmpeg the backend already ships."""
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"]
    return subprocess.run(cmd, input=wav_bytes(x, sr), capture_output=True, check=True).stdout


@pytest.mark.parametrize("tool", ["street_sounds", "baby_audio"])
@pytest.mark.parametrize("fmt", ["wav", "webm"])
def test_api_predict(client, tool, fmt):
    x = noise_burst(6.0, 48000, amp=0.1)
    data = wav_bytes(x, 48000) if fmt == "wav" else webm_bytes(x, 48000)
    r = client.post(f"/api/predict/{tool}", files={"file": (f"clip.{fmt}", data, "application/octet-stream")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tool"] == tool and 0 <= body["confidence"] <= 1
    assert 5.5 <= body["details"]["duration_sec"] <= 6.5


def test_api_health(client):
    assert client.get("/api/health").json()["status"] == "ok"

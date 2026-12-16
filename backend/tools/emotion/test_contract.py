"""Software contract tests; synthetic inputs are NOT emotion evaluation data."""

import json

import numpy as np
import pytest

from .predictor import SpeechEmotionTool
from .ser import LABELS
from .ser.audio import mfcc, prepare


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    import joblib
    from sklearn.svm import SVC

    root = tmp_path_factory.mktemp("synthetic_only")
    (root / "svm").mkdir()
    t = np.arange(8000, dtype=np.float32) / 16000
    waves = [
        (0.1 * np.sin(2 * np.pi * (200 + 100 * k + j * 5) * t)).astype(np.float32)
        for k in range(6)
        for j in range(4)
    ]
    features = np.stack([mfcc(*prepare(w, 16000)) for w in waves])
    model = SVC(probability=True, random_state=42).fit(
        features, np.repeat(np.arange(6), 4)
    )
    joblib.dump(model, root / "svm/model.joblib")
    import hashlib

    sha = hashlib.sha256((root / "svm/model.joblib").read_bytes()).hexdigest()
    (root / "selection.json").write_text(
        json.dumps(
            {
                "selected_model": "svm",
                "labels": list(LABELS),
                "sha256": {"svm/model.joblib": sha},
            }
        )
    )
    return root


@pytest.fixture
def tool(model_dir):
    t = SpeechEmotionTool(model_path=str(model_dir))
    t.load_model()
    assert t.model is not None
    return t


def wave(seconds=0.5):
    return (
        0.1 * np.sin(2 * np.pi * 220 * np.arange(int(16000 * seconds)) / 16000)
    ).astype(np.float32)


def test_prediction_contract(tool):
    p = tool.predict(wave(), 16000)
    assert p.status == "success" and p.tool == "emotion"
    assert p.primary_label in [l.capitalize() for l in LABELS]
    assert list(p.scores) == [l.capitalize() for l in LABELS]
    assert all(0 <= v <= 1 for v in p.scores.values())
    assert sum(p.scores.values()) == pytest.approx(1.0)
    assert p.confidence == max(p.scores.values())
    assert p.details["primary_metric"] == "UAR"


def test_missing_model(tmp_path):
    t = SpeechEmotionTool(model_path=str(tmp_path))
    t.load_model()
    p = t.predict(wave(), 16000)
    assert p.primary_label == "Model unavailable" and not p.scores and p.confidence == 0


@pytest.mark.parametrize(
    "audio",
    [
        np.zeros(8000),
        np.array([]),
        np.full(8000, np.nan),
        np.ones((8000, 2)),
        np.ones(100),
    ],
)
def test_invalid_audio(tool, audio):
    p = tool.predict(audio, 16000)
    assert p.status != "success" and not p.scores


def test_repeat(tool):
    assert tool.predict(wave(), 16000).scores == tool.predict(wave(), 16000).scores


def test_duration_warning(tool):
    p = tool.predict(wave(5), 16000)
    assert p.details["analyzed_seconds"] == 4 and any(
        "central four" in w for w in p.warnings
    )


def test_label_mismatch(tmp_path):
    (tmp_path / "selection.json").write_text(
        json.dumps({"selected_model": "svm", "labels": list(reversed(LABELS))})
    )
    t = SpeechEmotionTool(model_path=str(tmp_path))
    t.load_model()
    assert t.model is None


@pytest.mark.parametrize("rate", [0, -1, float("nan"), None])
def test_sample_rate(tool, rate):
    p = tool.predict(wave(), rate)
    assert not p.scores and p.primary_label == "Audio not suitable"


def test_dc_offset(tool):
    assert not tool.predict(np.ones(8000), 16000).scores


def test_corrupt_weights(tmp_path, model_dir):
    import shutil

    root = tmp_path / "bad"
    shutil.copytree(model_dir, root)
    (root / "svm/model.joblib").write_bytes(b"bad")
    t = SpeechEmotionTool(model_path=str(root))
    t.load_model()
    assert t.model is None and "checksum" in t._load_error


@pytest.mark.parametrize("bad", [[0.1] * 6, [np.nan] * 6, [-1, 2, 0, 0, 0, 0], [1, 0]])
def test_bad_scores(tool, monkeypatch, bad):
    monkeypatch.setattr(tool.model.model, "predict_proba", lambda x: np.asarray([bad]))
    assert not tool.predict(wave(), 16000).scores


def test_stereo_48k(tool):
    y = wave(1.5)
    out = tool.model.predict(np.column_stack([y, y]), 48000)
    assert out["details"]["sample_rate"] == 16000

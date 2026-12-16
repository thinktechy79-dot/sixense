import numpy as np
import pytest

from tools.deepfake import DeepfakeDetectionTool


def test_silence_returns_error_instead_of_spoof_classification():
    result = DeepfakeDetectionTool().predict(np.zeros(16000, dtype=np.float32), 16000)

    assert result.status == "error"
    assert result.confidence == 0.0
    assert "silent" in result.warnings[0]
    assert result.primary_label == "Detection unavailable"


@pytest.mark.parametrize(
    ("audio", "sample_rate", "message"),
    [
        (np.array([], dtype=np.float32), 16000, "no samples"),
        (np.array([np.nan], dtype=np.float32), 16000, "non-finite"),
        (np.ones(8, dtype=np.float32), 0, "Sample rate"),
        (np.array(["not numeric"]), 16000, "numeric"),
    ],
)
def test_invalid_audio_returns_error(audio, sample_rate, message):
    result = DeepfakeDetectionTool().predict(audio, sample_rate)

    assert result.status == "error"
    assert result.confidence == 0.0
    assert message in result.warnings[0]

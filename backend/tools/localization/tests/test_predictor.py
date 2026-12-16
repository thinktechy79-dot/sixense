import numpy as np
import pytest

from tools.localization import SoundLocalizationTool


def delayed_stereo(delay_samples: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    source = rng.standard_normal(1024).astype(np.float32)
    left = np.zeros(2048, dtype=np.float32)
    right = np.zeros(2048, dtype=np.float32)
    left[512 : 512 + len(source)] = source
    right[512 + delay_samples : 512 + delay_samples + len(source)] = source
    return np.stack((left, right))


@pytest.mark.parametrize(
    ("delay_samples", "direction"),
    [(-4, "Right"), (4, "Left")],
)
def test_gcc_phat_estimates_direction_and_azimuth(delay_samples, direction):
    result = SoundLocalizationTool().predict(delayed_stereo(delay_samples), 16000)

    assert result.status == "demo"
    assert result.primary_label.endswith(direction)
    assert abs(result.details["azimuth_deg"]) == pytest.approx(59.0, abs=1.0)
    assert result.details["time_delay_samples"] == pytest.approx(-delay_samples, abs=0.5)
    assert 0.0 <= result.confidence <= 1.0
    assert result.details["method"] == "GCC-PHAT with physical time-delay bounds"


def test_load_model_reads_calibration_config():
    tool = SoundLocalizationTool()
    tool.load_model()

    assert tool.model["mic_spacing_m"] == pytest.approx(0.1)
    assert tool.model["speed_of_sound_mps"] == pytest.approx(343.0)


def test_mono_and_silent_audio_return_explicit_errors():
    tool = SoundLocalizationTool()

    mono = tool.predict(np.ones(100, dtype=np.float32), 16000)
    silent = tool.predict(np.zeros((2, 100), dtype=np.float32), 16000)
    one_silent_channel = tool.predict(
        np.vstack((np.ones(100, dtype=np.float32), np.zeros(100, dtype=np.float32))),
        16000,
    )

    assert mono.status == "error"
    assert "at least two microphone channels" in mono.warnings[0]
    assert silent.status == "error"
    assert "silent" in silent.warnings[0]
    assert one_silent_channel.status == "error"
    assert "One or both" in one_silent_channel.warnings[0]
    assert silent.confidence == 0.0


def test_extra_channels_are_reported_but_first_pair_is_used():
    stereo = delayed_stereo(-4)
    audio = np.vstack((stereo, np.zeros_like(stereo[:1])))

    result = SoundLocalizationTool().predict(audio, 16000)

    assert result.details["channels_detected"] == 3
    assert result.primary_label.endswith("Right")
    assert any("Only the first two channels" in warning for warning in result.warnings)


def test_long_audio_is_bounded_and_reported():
    audio = delayed_stereo(-4)
    long_audio = np.tile(audio, 240)

    result = SoundLocalizationTool().predict(long_audio, 16000)

    assert result.details["analyzed_duration_sec"] == 30.0
    assert any("first 30 seconds" in warning for warning in result.warnings)


@pytest.mark.parametrize(
    ("audio", "sample_rate", "message"),
    [
        (np.zeros((2, 0), dtype=np.float32), 16000, "too short"),
        (np.zeros((2, 10), dtype=np.float32), 0, "Sample rate"),
        (np.full((2, 10), np.nan, dtype=np.float32), 16000, "non-finite"),
        (np.zeros((2, 10, 1), dtype=np.float32), 16000, "channel-first"),
    ],
)
def test_invalid_audio_returns_error(audio, sample_rate, message):
    result = SoundLocalizationTool().predict(audio, sample_rate)

    assert result.status == "error"
    assert result.confidence == 0.0
    assert message in result.warnings[0]

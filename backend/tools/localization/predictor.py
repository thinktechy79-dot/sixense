"""
Tool: localization
Model: GCC-PHAT time-delay estimation for a calibrated two-microphone pair.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.interface import BaseAudioTool, PredictionResult

TOOL_DIR = Path(__file__).resolve().parent


def _positive_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number.") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return result


class SoundLocalizationTool(BaseAudioTool):
    tool_name = "localization"
    requires_multichannel = True

    def load_model(self) -> None:
        config = json.loads((TOOL_DIR / "config.json").read_text(encoding="utf-8"))
        self.model = {
            "mic_spacing_m": _positive_float(config.get("mic_spacing_m"), "mic_spacing_m"),
            "speed_of_sound_mps": _positive_float(
                config.get("speed_of_sound_mps"), "speed_of_sound_mps"
            ),
            "silence_rms": _positive_float(config.get("silence_rms"), "silence_rms"),
            "max_duration_s": _positive_float(
                config.get("max_duration_s"), "max_duration_s"
            ),
        }

    def _error_result(
        self, message: str, channels: int, details: dict[str, Any] | None = None
    ) -> PredictionResult:
        return PredictionResult(
            tool=self.tool_name,
            status="error",
            primary_label="Localization unavailable",
            confidence=0.0,
            details={"channels_detected": channels, **(details or {})},
            warnings=[message],
        )

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs: Any) -> PredictionResult:
        if self.model is None:
            self.load_model()
        settings = self.model

        data = np.asarray(audio)
        if data.ndim == 1:
            channels, samples = 1, data.shape[0]
        elif data.ndim == 2:
            channels, samples = data.shape
        else:
            return self._error_result(
                "Audio must be mono or channel-first multichannel samples.", 0
            )
        if channels < 2:
            return self._error_result(
                "Sound source localization requires at least two microphone channels.",
                channels,
            )
        if samples < 2:
            return self._error_result("Audio is too short to estimate a time delay.", channels)
        try:
            data = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError):
            return self._error_result("Audio samples must be numeric.", channels)
        if not np.isfinite(data).all():
            return self._error_result("Audio contains non-finite samples.", channels)
        try:
            sr = int(sample_rate)
        except (TypeError, ValueError, OverflowError):
            return self._error_result("Sample rate must be a positive integer.", channels)
        if sr <= 0 or sr != sample_rate:
            return self._error_result("Sample rate must be a positive integer.", channels)

        warnings: list[str] = []
        max_samples = max(2, int(settings["max_duration_s"] * sr))
        if samples > max_samples:
            data = data[:, :max_samples]
            samples = max_samples
            warnings.append(
                f"Only the first {settings['max_duration_s']:g} seconds were analyzed."
            )
        if channels > 2:
            warnings.append(
                "Only the first two channels are used; configure a calibrated microphone array "
                "to combine additional channels."
            )
        left, right = data[0], data[1]
        spacing = kwargs.get("mic_spacing_m", settings["mic_spacing_m"])
        speed = kwargs.get("speed_of_sound_mps", settings["speed_of_sound_mps"])
        try:
            spacing = _positive_float(spacing, "mic_spacing_m")
            speed = _positive_float(speed, "speed_of_sound_mps")
        except ValueError as exc:
            return self._error_result(str(exc), channels)
        if min(float(np.sqrt(np.mean(left**2))), float(np.sqrt(np.mean(right**2)))) < settings[
            "silence_rms"
        ]:
            return self._error_result(
                "One or both microphone channels are silent; no source direction can be estimated.",
                channels,
            )

        fft_size = 1 << (2 * samples - 1).bit_length()
        cross_spectrum = np.fft.rfft(left, n=fft_size) * np.conj(
            np.fft.rfft(right, n=fft_size)
        )
        cross_spectrum /= np.maximum(np.abs(cross_spectrum), 1e-12)
        correlation = np.fft.irfft(cross_spectrum, n=fft_size)
        max_lag = min(
            math.ceil(spacing * sr / speed),
            fft_size // 2 - 1,
        )
        if max_lag == 0:
            correlation = correlation[:1]
        else:
            correlation = np.concatenate(
                (correlation[-max_lag:], correlation[: max_lag + 1])
            )
        lags = np.arange(-max_lag, max_lag + 1, dtype=np.float64)
        absolute = np.abs(correlation)
        peak_index = int(np.argmax(absolute))
        lag_samples = float(lags[peak_index])
        if 0 < peak_index < len(absolute) - 1:
            before, peak, after = absolute[peak_index - 1 : peak_index + 2]
            denominator = before - 2.0 * peak + after
            if abs(denominator) > 1e-12:
                lag_samples += float(
                    np.clip(0.5 * (before - after) / denominator, -0.5, 0.5)
                )

        sin_theta = float(np.clip((lag_samples / sr) * speed / spacing, -1.0, 1.0))
        azimuth_deg = float(np.degrees(np.arcsin(sin_theta)))
        sidelobes = absolute.copy()
        sidelobes[max(0, peak_index - 1) : peak_index + 2] = 0.0
        second_peak = float(sidelobes.max(initial=0.0))
        peak = float(absolute[peak_index])
        confidence = float(np.clip((peak - second_peak) / max(peak, 1e-12), 0.0, 1.0))
        if peak_index in (0, len(absolute) - 1):
            warnings.append(
                "Estimated delay reached the microphone-pair limit; the azimuth may be clipped."
            )

        side = "Right" if azimuth_deg > 0 else "Left" if azimuth_deg < 0 else "Center"
        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"{abs(azimuth_deg):.1f} deg {side}",
            confidence=round(confidence, 3),
            scores={"Azimuth estimate": round(confidence, 3)},
            details={
                "azimuth_deg": round(azimuth_deg, 1),
                "elevation_deg": None,
                "time_delay_samples": round(lag_samples, 3),
                "time_delay_s": round(lag_samples / sr, 7),
                "analyzed_duration_sec": round(samples / sr, 3),
                "channels_detected": channels,
                "mic_spacing_m": spacing,
                "speed_of_sound_mps": speed,
                "method": "GCC-PHAT with physical time-delay bounds",
                "confidence_method": "relative peak-to-sidelobe gap",
                "owner": "Anthony-Charbel Rouhana Younes",
                "model_state": "Classical two-microphone baseline; no trained weights required",
            },
            warnings=warnings,
        )

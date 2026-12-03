"""
Tool: localization
Owner: Anthony-Charbel Rouhana Younes
Planned Dataset(s): TAU Spatial Sound Events / pyroomacoustics simulated array
Planned Model(s): GCC-PHAT baseline + CRNN / SELDnet
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class SoundLocalizationTool(BaseAudioTool):
    tool_name = "localization"
    requires_multichannel = True

    def load_model(self) -> None:
        # Member extension point: load optional SELDnet weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        num_channels = audio.shape[0] if audio.ndim == 2 else 1
        warnings = []
        if num_channels < 2:
            warnings.append(
                "Mono audio detected; Sound Source Localization expects multichannel (>=2 ch) microphone-array audio."
            )
            azimuth_deg, confidence = 0.0, 0.0
        else:
            left = np.asarray(audio[0], dtype=np.float32)
            right = np.asarray(audio[1], dtype=np.float32)
            n = 1 << (len(left) + len(right) - 1).bit_length()
            f_left = np.fft.rfft(left, n=n)
            f_right = np.fft.rfft(right, n=n)
            cross = f_left * np.conj(f_right)
            cross /= np.maximum(np.abs(cross), 1e-12)
            correlation = np.fft.irfft(cross, n=n)
            correlation = np.fft.fftshift(correlation)
            lag = int(np.argmax(correlation) - n // 2)
            speed_of_sound = 343.0
            mic_spacing_m = 0.10
            sin_theta = max(-1.0, min(1.0, (lag / sample_rate) * speed_of_sound / mic_spacing_m))
            azimuth_deg = float(np.degrees(np.arcsin(sin_theta)))
            peak = float(np.max(np.abs(correlation)))
            confidence = min(0.95, max(0.1, 0.45 + peak * 0.05))
        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"{abs(azimuth_deg):.1f} deg {'Right' if azimuth_deg > 0 else 'Left' if azimuth_deg < 0 else 'Center'}",
            confidence=round(confidence, 3),
            scores={
                "Azimuth estimate": round(confidence, 3),
            },
            details={
                "azimuth_deg": round(azimuth_deg, 1),
                "elevation_deg": None,
                "channels_detected": num_channels,
                "owner": "Anthony-Charbel Rouhana Younes",
                "method": "GCC-PHAT pairwise time-delay estimation",
                "mic_spacing_m": 0.10,
                "speed_of_sound_mps": 343.0,
                "model_state": "Classical demo; elevation requires a microphone array",
            },
            warnings=warnings,
        )

"""
Tool: deepfake
Owner: Christophe Al Kassis
Planned Dataset(s): ASVspoof / WaveFake / Fake-or-Real (FoR)
Planned Model(s): wav2vec 2.0 + classifier head
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class DeepfakeDetectionTool(BaseAudioTool):
    tool_name = "deepfake"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load trained ASVspoof 2021 spoofing weights here.
        pass

    def _error_result(self, message: str) -> PredictionResult:
        return PredictionResult(
            tool=self.tool_name,
            status="error",
            primary_label="Detection unavailable",
            confidence=0.0,
            warnings=[message],
        )

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        try:
            mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return self._error_result("Audio samples must be numeric.")
        if mono.size == 0:
            return self._error_result("The uploaded audio contains no samples.")
        if not np.isfinite(mono).all():
            return self._error_result("Audio contains non-finite samples.")
        try:
            sr = int(sample_rate)
        except (TypeError, ValueError, OverflowError):
            return self._error_result("Sample rate must be a positive integer.")
        if sr <= 0 or sr != sample_rate:
            return self._error_result("Sample rate must be a positive integer.")

        duration_sec = round(len(mono) / sr, 3)
        rms = float(np.sqrt(np.mean(mono * mono)))
        if rms < 1e-6:
            return self._error_result("Audio is silent; spoof detection is unavailable.")
        spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) if len(mono) > 1 else np.array([0.0])
        spectral_flatness = float(np.exp(np.mean(np.log(spectrum + 1e-10))) /
                                  max(np.mean(spectrum), 1e-10))
        risk = min(1.0, max(0.0, spectral_flatness * 0.65 + abs(rms - 0.08)))
        label = "Spoofed / AI Cloned Voice" if risk >= 0.50 else "Bonafide (Human Speech)"
        bonafide_score = 1.0 - risk
        return PredictionResult(
            tool=self.tool_name,
            status="prototype",
            primary_label=label,
            confidence=round(risk if risk >= 0.50 else bonafide_score, 3),
            scores={
                "Bonafide (Human Speech)": round(bonafide_score, 3),
                "Spoofed / AI Cloned Voice": round(risk, 3),
            },
            details={
                "duration_sec": duration_sec,
                "owner": "Christophe Al Kassis",
                "primary_metric": "Equal Error Rate (EER)",
                "target": "< 5% on official ASVspoof 2021 DF evaluation set",
                "external_tests": ["ASVspoof 2021 DF", "In-the-Wild", "consented team-member voice clones"],
                "model_state": "Heuristic fallback; trained ASVspoof 2021 detector still pending",
                "spectral_flatness": round(spectral_flatness, 4),
            },
            warnings=["Prototype only. Do not use this output as security verification."],
        )

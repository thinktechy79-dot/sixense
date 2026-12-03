"""
Tool: street_sounds
Owner: Anthony Tabet
Planned Dataset(s): UrbanSound8K / ESC-50
Planned Model(s): YAMNet / PANNs
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class StreetSoundsTool(BaseAudioTool):
    tool_name = "street_sounds"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load fine-tuned UrbanSound8K/YAMNet/PANNs weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        if audio.size == 0:
            raise ValueError("The uploaded audio contains no samples.")

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration_sec = round(len(mono) / sample_rate, 3)
        rms = float(np.sqrt(np.mean(mono * mono)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(mono)).astype(np.float32))))
        spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) if len(mono) > 1 else np.array([0.0])
        centroid = float(np.sum(np.fft.rfftfreq(len(mono), 1 / sample_rate) * spectrum) /
                         max(np.sum(spectrum), 1e-8))

        if rms < 0.015:
            label, confidence = "Quiet / No Street Event", 0.72
        elif zcr > 0.12 or centroid > 2400:
            label, confidence = "Siren / Alarm", min(0.92, 0.58 + zcr)
        elif centroid > 1200:
            label, confidence = "Car Horn", 0.68
        else:
            label, confidence = "Street Traffic / Engine", 0.61

        scores = {
            "Siren / Alarm": float(confidence) if label == "Siren / Alarm" else 0.12,
            "Car Horn": float(confidence) if label == "Car Horn" else 0.12,
            "Street Traffic / Engine": float(confidence) if label == "Street Traffic / Engine" else 0.10,
            "Quiet / No Street Event": float(confidence) if label == "Quiet / No Street Event" else 0.08,
        }
        return PredictionResult(
            tool=self.tool_name,
            status="prototype",
            primary_label=label,
            confidence=min(1.0, max(0.0, confidence)),
            scores=scores,
            details={
                "duration_sec": duration_sec,
                "sample_rate": sample_rate,
                "owner": "Anthony Tabet",
                "primary_metric": "macro-F1",
                "target": ">= 80% on UrbanSound8K predefined folds",
                "dataset": "UrbanSound8K",
                "spectral_features": {"rms": round(rms, 4), "zero_crossing_rate": round(zcr, 4), "spectral_centroid_hz": round(centroid, 1)},
                "model_state": "Spectral-prototype fallback; fine-tuned UrbanSound8K model still pending",
            },
            warnings=["This is not a trained UrbanSound8K result. Train and evaluate on predefined folds before use."],
        )

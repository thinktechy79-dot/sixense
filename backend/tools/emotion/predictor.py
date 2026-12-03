"""
Tool: emotion
Owner: Christy Khalifé
Planned Dataset(s): RAVDESS, CREMA-D, TESS
Planned Model(s): wav2vec 2.0
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class SpeechEmotionTool(BaseAudioTool):
    tool_name = "emotion"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load speaker-independent trained emotion weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")

        duration_sec = round(len(mono) / sample_rate, 3)
        rms = float(np.sqrt(np.mean(mono * mono)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(mono)).astype(np.float32))))
        if rms < 0.015:
            label, confidence = "Neutral", 0.70
        elif rms > 0.12 and zcr > 0.10:
            label, confidence = "Angry", 0.64
        elif rms < 0.04:
            label, confidence = "Sad", 0.61
        else:
            label, confidence = "Happy", 0.58

        fixed_scores = {"Neutral": 0.12, "Happy": 0.12, "Sad": 0.12, "Angry": 0.12}
        fixed_scores[label] = confidence
        return PredictionResult(
            tool=self.tool_name,
            status="prototype",
            primary_label=label,
            confidence=confidence,
            scores=fixed_scores,
            details={
                "duration_sec": duration_sec,
                "owner": "Christy Khalifé",
                "primary_metric": "macro-F1",
                "target": ">= 60% with speaker-independent train/validation/test splits",
                "datasets": ["RAVDESS", "CREMA-D", "IEMOCAP (if access is granted)"],
                "model_state": "Spectral fallback; trained speaker-independent emotion model still pending",
                "rms": round(rms, 4),
                "zero_crossing_rate": round(zcr, 4),
            },
            warnings=["Not trained evidence. Use only for interface testing until speaker-independent evaluation is completed."],
        )

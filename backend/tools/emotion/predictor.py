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
        # TODO (Christy Khalifé): Load your fine-tuned wav2vec 2.0 weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        # TODO (Christy Khalifé): Replace dummy response below with real model inference.
        duration_sec = round(len(audio) / sample_rate, 2) if audio.ndim == 1 else 0.0
        return PredictionResult(
            tool=self.tool_name,
            primary_label="Happy",
            confidence=0.81,
            scores={
                "Happy": 0.81,
                "Neutral": 0.11,
                "Surprised": 0.05,
                "Sad": 0.02,
                "Angry": 0.01,
            },
            details={
                "duration_sec": duration_sec,
                "note": "Dummy stub — replace with wav2vec 2.0 SER model.",
            },
        )

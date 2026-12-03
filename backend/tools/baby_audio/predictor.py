"""
Tool: baby_audio
Owner: Anthony Tabet
Planned Dataset(s): Donate-a-Cry / ESC-50 crying baby
Planned Model(s): YAMNet / PANNs
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class BabyAudioTool(BaseAudioTool):
    tool_name = "baby_audio"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load a pretrained baby-cry AudioSet/YAMNet/PANNs model here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")

        duration_sec = round(len(mono) / sample_rate, 3)
        window = max(1, int(0.5 * sample_rate))
        rms_windows = [
            float(np.sqrt(np.mean(mono[i:i + window] ** 2)))
            for i in range(0, len(mono), window)
        ]
        mean_rms = float(np.mean(rms_windows))
        rms_variation = float(np.std(rms_windows))
        cry_score = min(1.0, max(0.0, mean_rms * 2.2 + rms_variation * 4.0))
        is_cry = cry_score >= 0.55 and mean_rms >= 0.025
        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label="Baby Cry Detected" if is_cry else "No Baby Cry Detected",
            confidence=round(cry_score if is_cry else 1.0 - cry_score, 3),
            scores={
                "Baby Cry": round(cry_score, 3),
                "No Baby Cry": round(1.0 - cry_score, 3),
            },
            details={
                "duration_sec": duration_sec,
                "owner": "Anthony Tabet",
                "mode": "cry detection only",
                "mean_rms": round(mean_rms, 4),
                "rms_variation": round(rms_variation, 4),
                "model_state": "Sliding-window spectral-energy demo; not a cry-reason classifier",
            },
            warnings=["Demo only. It does not identify why a baby is crying."],
        )

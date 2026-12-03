"""
Tool: pronunciation
Owner: Mohammad Assaf
Planned Dataset(s): L2-ARCTIC / Mozilla Common Voice
Planned Model(s): Wav2Vec2 phoneme recognition model
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class PronunciationCoachTool(BaseAudioTool):
    tool_name = "pronunciation"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load a pretrained phoneme-recognition model and optional LLM client here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        reference_text = kwargs.get("reference_text") or "The quick brown fox jumps over the lazy dog."
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")

        duration_sec = round(len(mono) / sample_rate, 3)
        rms = float(np.sqrt(np.mean(mono * mono)))
        silence_ratio = float(np.mean(np.abs(mono) < 0.01))
        if rms < 0.015:
            overall = 0.20
            feedback = ["No clear speech was detected. Record closer to the microphone."]
        elif silence_ratio > 0.65:
            overall = 0.45
            feedback = ["The recording contains long silent sections. Repeat the target phrase continuously."]
        else:
            overall = min(0.85, 0.55 + (1.0 - silence_ratio) * 0.30)
            feedback = [
                f"Keep each word in '{reference_text}' clear and evenly paced.",
                "Use the target phrase as the only reference; avoid adding feedback for unmeasured sounds.",
            ]
        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"Signal Readiness ({round(overall * 100):d}/100)",
            confidence=round(overall, 3),
            scores={
                "Speech signal": round(1.0 - silence_ratio, 3),
                "Recording level": round(min(1.0, rms * 8), 3),
            },
            details={
                "reference_text": reference_text,
                "owner": "Mohammad Assaf",
                "duration_sec": duration_sec,
                "phoneme_model": "Not loaded",
                "feedback": feedback,
                "model_state": "Signal-readiness demo; no generated score is derived from unmeasured phonemes",
            },
            warnings=["Pretrained phoneme recognition and LLM feedback are not loaded. This result does not assess individual phonemes."],
        )

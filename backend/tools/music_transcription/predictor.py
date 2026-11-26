"""
Tool: music_transcription
Owner: Michael Osta
Planned Dataset(s): MAESTRO / Slakh
Planned Model(s): Basic Pitch / Onsets and Frames
"""

import numpy as np
from core.interface import BaseAudioTool, PredictionResult


class MusicTranscriptionTool(BaseAudioTool):
    tool_name = "music_transcription"
    requires_multichannel = False

    def load_model(self) -> None:
        # TODO (Michael Osta): Load your fine-tuned Basic Pitch / Onsets and Frames weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        # TODO (Michael Osta): Replace dummy response below with real model inference.
        duration_sec = round(len(audio) / sample_rate, 2) if audio.ndim == 1 else 0.0
        notes = [
            {"pitch": "C4", "midi": 60, "start_sec": 0.10, "end_sec": 0.55, "velocity": 88},
            {"pitch": "E4", "midi": 64, "start_sec": 0.55, "end_sec": 1.00, "velocity": 84},
            {"pitch": "G4", "midi": 67, "start_sec": 1.00, "end_sec": 1.50, "velocity": 91},
            {"pitch": "C5", "midi": 72, "start_sec": 1.50, "end_sec": 2.20, "velocity": 95},
        ]
        return PredictionResult(
            tool=self.tool_name,
            primary_label="4 Notes Detected (C Major Arpeggio)",
            confidence=0.88,
            scores={
                "Note Onset Precision": 0.90,
                "Frame F1": 0.88,
            },
            details={
                "duration_sec": duration_sec,
                "estimated_tempo_bpm": 120,
                "notes": notes,
                "note": "Dummy stub — replace with pretrained music transcription model.",
            },
        )

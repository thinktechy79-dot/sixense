"""
Tool: music_transcription
Owner: Michael Osta
Planned Dataset(s): MAESTRO / Slakh
Planned Model(s): Basic Pitch / Onsets and Frames
"""

import numpy as np
import librosa
from core.interface import BaseAudioTool, PredictionResult


class MusicTranscriptionTool(BaseAudioTool):
    tool_name = "music_transcription"
    requires_multichannel = False

    def load_model(self) -> None:
        # Member extension point: load pretrained Basic Pitch or Onsets-and-Frames weights here.
        pass

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")

        duration_sec = round(len(mono) / sample_rate, 3)
        hop_length = 512
        onsets = librosa.onset.onset_detect(y=mono, sr=sample_rate, units="time", hop_length=hop_length)
        pitches, magnitudes = librosa.piptrack(y=mono, sr=sample_rate, hop_length=hop_length)
        notes = []
        for onset_index in range(len(onsets)):
            frame = int(onsets[onset_index] * sample_rate / hop_length)
            frame = min(frame, pitches.shape[1] - 1)
            if pitches.shape[1] == 0:
                break
            bins = magnitudes[:, frame]
            bin_index = int(np.argmax(bins)) if bins.size else 0
            midi = int(round(librosa.hz_to_midi(pitches[bin_index, frame]))) if bins[bin_index] > 0.01 else None
            if midi is not None:
                end = onsets[onset_index + 1] if onset_index + 1 < len(onsets) else duration_sec
                notes.append({
                    "pitch": librosa.midi_to_note(midi),
                    "midi": midi,
                    "start_sec": round(float(onsets[onset_index]), 3),
                    "end_sec": round(float(end), 3),
                    "velocity": int(round(min(127, bins[bin_index] * 127))),
                })

        confidence = min(1.0, len(notes) / max(1, len(onsets))) if onsets.size else 0.0
        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"{len(notes)} Note{'s' if len(notes) != 1 else ''} Detected",
            confidence=round(confidence, 3),
            scores={
                "Detected note coverage": round(confidence, 3),
            },
            details={
                "duration_sec": duration_sec,
                "owner": "Michael Osta",
                "method": "librosa onset and pitch-pipe estimates",
                "notes": notes,
                "model_state": "Classical preprocess demo; Basic Pitch integration optional",
            },
            warnings=[] if notes else ["No clear pitched onsets were detected."],
        )

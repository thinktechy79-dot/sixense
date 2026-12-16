"""
Tool: music_transcription
Owner: Michael Osta
Model: Basic Pitch (pretrained, no training)

The four values below are Basic Pitch's post-processing settings. They are the
library defaults until you run tune.py on the VALIDATION clips; then paste the
best values here and report the final score on the separate TEST clips.
"""
import os
import tempfile

import librosa
import numpy as np
import soundfile as sf
from core.interface import BaseAudioTool, PredictionResult

BP_SR = 22050  # Basic Pitch's native sample rate

# ---- tunable settings (see tune.py) ----------------------------------------
ONSET_THRESHOLD = 0.5        # higher = fewer, more certain note starts
FRAME_THRESHOLD = 0.3        # higher = shorter notes, fewer weak sustains
MIN_NOTE_LENGTH_MS = 127.7   # notes shorter than this are dropped
MIN_VELOCITY = 0             # drop notes weaker than this (0-127 scale)
# -----------------------------------------------------------------------------


class MusicTranscriptionTool(BaseAudioTool):
    tool_name = "music_transcription"
    requires_multichannel = False

    onset_threshold = ONSET_THRESHOLD
    frame_threshold = FRAME_THRESHOLD
    minimum_note_length = MIN_NOTE_LENGTH_MS
    min_velocity = MIN_VELOCITY

    def load_model(self) -> None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model
        self.model = Model(ICASSP_2022_MODEL_PATH)

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        from basic_pitch.inference import predict as bp_predict

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")
        duration_sec = round(len(mono) / sample_rate, 3)

        # Basic Pitch wants 22.05 kHz; the backend gives us 16 kHz
        y = librosa.resample(mono, orig_sr=sample_rate, target_sr=BP_SR)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            sf.write(tmp_path, y, BP_SR)
            _, _, note_events = bp_predict(
                tmp_path,
                self.model,
                onset_threshold=self.onset_threshold,
                frame_threshold=self.frame_threshold,
                minimum_note_length=self.minimum_note_length,
            )
        finally:
            os.remove(tmp_path)

        notes = []
        for start, end, midi, amp, *_ in sorted(note_events, key=lambda n: n[0]):
            velocity = int(round(min(1.0, float(amp)) * 127))
            if velocity < self.min_velocity:
                continue
            midi = int(midi)
            notes.append({
                "pitch": librosa.midi_to_note(midi),
                "midi": midi,
                "start_sec": round(float(start), 3),
                "end_sec": round(float(end), 3),
                "velocity": velocity,
            })

        mean_amp = float(np.mean([n["velocity"] for n in notes]) / 127) if notes else 0.0

        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"{len(notes)} Note{'s' if len(notes) != 1 else ''} Detected",
            confidence=round(mean_amp, 3),
            scores={"Mean note strength": round(mean_amp, 3)},
            details={
                "duration_sec": duration_sec,
                "owner": "Michael Osta",
                "method": "Basic Pitch (pretrained)",
                "settings": {
                    "onset_threshold": self.onset_threshold,
                    "frame_threshold": self.frame_threshold,
                    "minimum_note_length_ms": self.minimum_note_length,
                    "min_velocity": self.min_velocity,
                },
                "notes": notes,
                "model_state": "Pretrained demo (no training)",
            },
            warnings=[] if notes else ["No notes were detected."],
        )
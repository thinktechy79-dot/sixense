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
ONSET_THRESHOLD = 0.6        # tuned on the MAESTRO validation split
FRAME_THRESHOLD = 0.2
MIN_NOTE_LENGTH_MS = 58.0
MIN_VELOCITY = 40
MIN_STEM_RMS_RATIO = 0.01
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

    def _transcribe_notes(self, audio: np.ndarray, sample_rate: int):
        from basic_pitch.inference import predict as bp_predict

        waveform = np.asarray(audio, dtype=np.float32)
        mono = np.mean(waveform, axis=0) if waveform.ndim == 2 else waveform.reshape(-1)
        if mono.size == 0:
            raise ValueError("The uploaded audio contains no samples.")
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
        return notes

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        instrument_mode = str(kwargs.get("instrument_mode", "mix")).lower()
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.size == 0:
            raise ValueError("The uploaded audio contains no samples.")
        duration_sec = round(waveform.shape[-1] / sample_rate, 3)

        staff_modes = {
            "piano": ("Piano", "grand"),
            "guitar": ("Guitar", "treble"),
            "bass": ("Bass", "bass"),
            "vocals": ("Vocals", "treble"),
            "other": ("Other", "grand"),
        }
        if instrument_mode == "mix":
            part_notes = {"Piano": self._transcribe_notes(waveform, sample_rate)}
            stem_rms_ratios = {}
        elif instrument_mode == "all":
            from tools.music_transcription.separator import separate_stems

            stems = separate_stems(waveform, sample_rate)
            mix_rms = float(np.sqrt(np.mean(np.square(waveform))))
            mix_rms = max(mix_rms, 1e-8)
            part_notes = {}
            stem_rms_ratios = {}
            for name in ("piano", "guitar", "bass", "vocals", "other"):
                if name not in stems:
                    continue
                stem_rms = float(np.sqrt(np.mean(np.square(stems[name]))))
                rms_ratio = stem_rms / mix_rms
                label = staff_modes[name][0]
                stem_rms_ratios[label] = round(rms_ratio, 4)
                if rms_ratio < MIN_STEM_RMS_RATIO:
                    continue
                part_notes[label] = self._transcribe_notes(stems[name], 44100)
        elif instrument_mode in staff_modes:
            from tools.music_transcription.separator import separate_stems

            stem_name = instrument_mode
            stems = separate_stems(waveform, sample_rate)
            part_notes = {
                staff_modes[stem_name][0]: self._transcribe_notes(stems[stem_name], 44100)
            }
            stem_rms_ratios = {}
        else:
            raise ValueError(
                "instrument_mode must be mix, all, piano, guitar, bass, vocals, or other."
            )

        for part_name, notes in part_notes.items():
            for note_event in notes:
                note_event["instrument"] = part_name
        notes = [note_event for part in part_notes.values() for note_event in part]

        mean_amp = float(np.mean([n["velocity"] for n in notes]) / 127) if notes else 0.0
        warnings = [] if notes else ["No notes were detected in the selected instrument stem(s)."]

        note_count = len(notes)
        part_counts = {name: len(part) for name, part in part_notes.items()}
        method = "Basic Pitch (pretrained)"
        if instrument_mode != "mix":
            method = "HTDemucs 6-stem separation + Basic Pitch (pretrained)"

        return PredictionResult(
            tool=self.tool_name,
            status="demo",
            primary_label=f"{note_count} Note{'s' if note_count != 1 else ''} Detected",
            confidence=round(mean_amp, 3),
            scores={"Mean note strength": round(mean_amp, 3)},
            details={
                "duration_sec": duration_sec,
                "owner": "Michael Osta",
                "method": method,
                "instrument_mode": instrument_mode,
                "parts": part_counts,
                "stem_rms_ratio": stem_rms_ratios,
                "settings": {
                    "onset_threshold": self.onset_threshold,
                    "frame_threshold": self.frame_threshold,
                    "minimum_note_length_ms": self.minimum_note_length,
                    "min_velocity": self.min_velocity,
                    "minimum_stem_rms_ratio": MIN_STEM_RMS_RATIO,
                },
                "notes": notes,
                "model_state": "Pretrained demo (no training)",
            },
            warnings=warnings,
        )

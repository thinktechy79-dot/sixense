import unittest
from unittest.mock import patch

import numpy as np

from tools.music_transcription.predictor import MusicTranscriptionTool


def _note(midi=60, velocity=96):
    return {
        "pitch": "C4",
        "midi": midi,
        "start_sec": 0.0,
        "end_sec": 0.5,
        "velocity": velocity,
    }


class MusicTranscriptionPredictorTests(unittest.TestCase):
    def test_load_model_uses_basic_pitch_checkpoint(self):
        from basic_pitch import ICASSP_2022_MODEL_PATH
        import basic_pitch.inference

        loaded_paths = []

        class FakeModel:
            def __init__(self, path):
                loaded_paths.append(path)

        with patch.object(basic_pitch.inference, "Model", FakeModel):
            tool = MusicTranscriptionTool()
            tool.load_model()

        self.assertIsInstance(tool.model, FakeModel)
        self.assertEqual(loaded_paths, [ICASSP_2022_MODEL_PATH])

    def test_predict_mix_returns_midi_notes_and_note_strength(self):
        tool = MusicTranscriptionTool()
        with patch.object(tool, "_transcribe_notes", return_value=[_note(60, 96), _note(64, 64)]):
            result = tool.predict(np.zeros(44100, dtype=np.float32), 44100)

        self.assertEqual(result.tool, "music_transcription")
        self.assertEqual(result.primary_label, "2 Notes Detected")
        self.assertEqual(result.details["notes"][0]["midi"], 60)
        self.assertEqual(result.details["notes"][0]["instrument"], "Mix")
        self.assertEqual(result.details["parts"], {"Mix": 2})
        self.assertNotIn("owner", result.details)
        self.assertEqual(result.scores["Mean note strength"], round(((96 + 64) / 2 / 127), 3))
        self.assertNotIn("sheet_music_xml", result.model_dump())

    def test_predict_all_separated_parts_skips_drums(self):
        from tools.music_transcription import separator

        stem_names = ("piano", "guitar", "bass", "vocals", "other", "drums")
        stems = {
            name: np.zeros((2, 44100), dtype=np.float32) for name in stem_names
        }
        stems["piano"][:] = 1.0
        stems["drums"][:] = 1.0
        transcribed = []
        tool = MusicTranscriptionTool()

        def fake_transcribe(audio, sample_rate):
            transcribed.append(sample_rate)
            return [_note()]

        with patch.object(separator, "separate_stems", return_value=stems), patch.object(
            tool, "_transcribe_notes", side_effect=fake_transcribe
        ):
            result = tool.predict(
                np.ones((2, 44100), dtype=np.float32),
                44100,
                instrument_mode="all",
            )

        self.assertEqual(len(transcribed), 1)
        self.assertEqual(set(result.details["parts"]), {"Piano"})
        self.assertEqual(result.details["stem_rms_ratio"]["Piano"], 1.0)
        self.assertEqual(result.details["stem_rms_ratio"]["Guitar"], 0.0)
        self.assertTrue(all(note["instrument"] != "Drums" for note in result.details["notes"]))
        self.assertTrue(result.details["method"].startswith("HTDemucs 6-stem separation"))


if __name__ == "__main__":
    unittest.main()

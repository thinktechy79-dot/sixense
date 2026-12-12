# Music transcription tool

This tool uses Basic Pitch's pretrained ICASSP 2022 note detector. `load_model()` loads the model shipped by the installed `basic-pitch` package. No project-specific checkpoint or fine-tuning dataset is needed for inference.

## Setup

From the repository's `backend` directory, install the tool dependencies into the backend virtual environment:

```powershell
.\.venv311\Scripts\python.exe -m pip install -r tools/music_transcription/requirements.txt
```

The standard mode transcribes the uploaded mix into MIDI note events. Its `details.notes` entries include pitch, MIDI number, start/end seconds, and velocity. `Mean note strength` is the mean predicted velocity normalized to 0–1; it is not an accuracy score.

The result card can export these events as a Standard MIDI File (`.mid`). In separated modes, each detected instrument is written to its own MIDI track.

## Optional instrument separation

To enable the piano, guitar, bass, vocal, and all-parts modes, install the optional Demucs dependencies:

```powershell
.\.venv311\Scripts\python.exe -m pip install -r tools/music_transcription/requirements_separation.txt
```

The first separated-parts request loads Demucs `htdemucs_6s`; its pretrained weights are downloaded to the PyTorch cache if they are not already present. Inference uses CUDA when available and otherwise runs on CPU. The separated drums stem is omitted from pitched MIDI note detection.

In **All separated parts** mode, a stem is transcribed only when its RMS level is at least 1% of the input mix's RMS level. This suppresses near-silent leakage (for example, the residual stems from a piano-only clip); explicitly selecting a single instrument still processes that stem regardless of its relative level. The reported `stem_rms_ratio` values show the measured ratios.

## Focused tests

From the `backend` directory, run:

```powershell
.\.venv311\Scripts\python.exe -m unittest discover -s tools/music_transcription/tests -v
```

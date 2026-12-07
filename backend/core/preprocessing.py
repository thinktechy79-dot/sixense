import io
import os
import subprocess
import tempfile
import numpy as np
import soundfile as sf
import librosa
import imageio_ffmpeg

def load_and_preprocess(
    file_bytes: bytes,
    target_sr: int = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    try:
        audio, sr = sf.read(io.BytesIO(file_bytes), dtype="float32", always_2d=True)
    except Exception:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        input_path = None
        output_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".input", delete=False) as input_file:
                input_file.write(file_bytes)
                input_path = input_file.name
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output_file:
                output_path = output_file.name
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", input_path, "-vn", "-acodec", "pcm_s16le", output_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            audio, sr = sf.read(output_path, dtype="float32", always_2d=True)
        finally:
            for path in (input_path, output_path):
                if path and os.path.exists(path):
                    os.unlink(path)

    # audio shape is (samples, channels) -> transpose to (channels, samples)
    audio = audio.T

    if mono and audio.shape[0] > 1:
        audio = np.mean(audio, axis=0, keepdims=True)

    if sr != target_sr:
        resampled = [
            librosa.resample(ch, orig_sr=sr, target_sr=target_sr)
            for ch in audio
        ]
        audio = np.stack(resampled, axis=0)
        sr = target_sr

    if mono:
        audio = audio[0]

    return audio, sr


# Backward-compatible name used by the FastAPI entrypoint.
load_audio_bytes = load_and_preprocess
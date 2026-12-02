import io
import numpy as np
import soundfile as sf
import librosa
import imageio_ffmpeg
from pydub import AudioSegment

AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()

def load_and_preprocess(
    file_bytes: bytes,
    target_sr: int = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    try:
        audio, sr = sf.read(io.BytesIO(file_bytes), dtype="float32", always_2d=True)
    except Exception:
        seg = AudioSegment.from_file(io.BytesIO(file_bytes))
        sr = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        samples /= float(1 << (8 * seg.sample_width - 1))
        audio = samples.reshape((-1, seg.channels))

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


# main.py imports this name; keep both names working.
load_audio_bytes = load_and_preprocess
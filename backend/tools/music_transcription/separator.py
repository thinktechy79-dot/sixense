"""Optional six-stem instrument separation used by the transcription modes."""

from functools import lru_cache

import librosa
import numpy as np


@lru_cache(maxsize=1)
def _load_separator():
    try:
        import torch
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise RuntimeError(
            "Instrument separation is not installed. From backend, run "
            ".\\.venv311\\Scripts\\python.exe -m pip install -r "
            "tools/music_transcription/requirements_separation.txt"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(name="htdemucs_6s")
    model.to(device)
    model.eval()
    return model, device


def separate_stems(audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
    """Return stereo float32 stems at Demucs' native sample rate."""
    model, device = _load_separator()
    import torch
    from demucs.apply import apply_model
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 1:
        waveform = np.stack((waveform, waveform), axis=0)
    elif waveform.shape[0] == 1:
        waveform = np.repeat(waveform, 2, axis=0)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]

    if sample_rate != model.samplerate:
        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=model.samplerate,
            axis=-1,
        )

    mix = torch.from_numpy(np.ascontiguousarray(waveform)).unsqueeze(0).to(device)
    with torch.inference_mode():
        estimates = apply_model(
            model,
            mix,
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )[0]

    return {
        source: estimates[index].detach().cpu().numpy().astype(np.float32, copy=False)
        for index, source in enumerate(model.sources)
    }

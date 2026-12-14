"""Load a PANNs backbone once and run it over sliding windows (shared by street_sounds and baby_audio).

Environment variables
    SIXENSE_DEVICE      unset (default): the CUDA GPU when torch sees one, else the CPU; or force "cpu" / "cuda:N"
    SIXENSE_PANNS_DIR   folder holding the PANNs .pth files (default: tools/audio_events/weights/)
"""
from __future__ import annotations

import csv
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio import check_input, resample, to_mono_float32

PACKAGE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = PACKAGE_DIR / "weights"
BACKEND_SR = 16000  # what core.preprocessing hands every tool


def default_device() -> str:
    """The GPU whenever torch can use one (SIXENSE_DEVICE=cpu forces the CPU)."""
    import torch

    want = os.environ.get("SIXENSE_DEVICE", "").strip().lower()
    if want == "cpu" or not torch.cuda.is_available():
        return "cpu"
    return want if want.startswith("cuda") else "cuda"


def find_backbone_checkpoint(name: str) -> Path:
    from .panns import CHECKPOINT_FILES

    fname = CHECKPOINT_FILES[name]
    folders = ([Path(os.environ["SIXENSE_PANNS_DIR"])] if os.environ.get("SIXENSE_PANNS_DIR") else []) + [WEIGHTS_DIR]
    for folder in folders:
        if (folder / fname).is_file():
            return folder / fname
    raise FileNotFoundError(f"PANNs checkpoint '{fname}' not found in {', '.join(map(str, folders))}. "
                            "From backend/, run: python -m tools.audio_events.download_weights")


@lru_cache(maxsize=None)
def audioset_labels() -> tuple[str, ...]:
    with open(PACKAGE_DIR / "audioset_labels.csv", newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["index"]))
    return tuple(r["display_name"] for r in rows)


def top_tags(clip_probs: np.ndarray, k: int = 3, min_score: float = 0.2) -> list[dict]:
    names = audioset_labels()
    order = np.argsort(clip_probs)[::-1][:k]
    return [{"tag": names[i], "score": round(float(clip_probs[i]), 3)} for i in order if clip_probs[i] >= min_score]


class Backbone:
    """A frozen PANNs CNN14. Calling it on windows returns (embeddings (n, 2048), AudioSet probabilities (n, 527))."""

    def __init__(self, name: str, device: str | None = None, batch_size: int | None = None):
        import torch

        from .panns import CNN14_CONFIGS, load_cnn14

        self.name = name
        self.sample_rate = CNN14_CONFIGS[name]["sample_rate"]
        self.device = torch.device(device or default_device())
        self.batch_size = batch_size or (32 if self.device.type == "cuda" else 8)
        self.model = load_cnn14(name, find_backbone_checkpoint(name), self.device)
        self._lock = threading.Lock()  # tools may share one instance across API worker threads
        if self.device.type == "cuda":  # pay CUDA/cuDNN start-up at server boot, not on the first request
            self(np.zeros((1, 4 * self.sample_rate), np.float32))

    def __call__(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import contextlib

        import torch
        import torch.backends.cudnn as cudnn

        # Full float32 on the GPU: the heads were trained on embeddings computed without TF32, and with
        # PyTorch's default TF32 convolutions the street probabilities moved by up to 0.1 (checked).
        # The flags are restored on exit, so other tools in the same process keep their settings.
        exact = (cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic,
                             benchmark_limit=getattr(cudnn, "benchmark_limit", 10), allow_tf32=False)
                 if self.device.type == "cuda" else contextlib.nullcontext())
        embeddings, probs = [], []
        with self._lock, torch.inference_mode(), exact:
            for i in range(0, len(windows), self.batch_size):
                x = torch.from_numpy(np.array(windows[i:i + self.batch_size], dtype=np.float32)).to(self.device)
                emb, logits = self.model(x)
                embeddings.append(emb.float().cpu().numpy())
                probs.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.concatenate(embeddings), np.concatenate(probs)


_SHARED: dict[tuple[str, str], Backbone] = {}
_SHARED_LOCK = threading.Lock()


def shared_backbone(name: str) -> Backbone:
    """One Backbone per (network, device) for the whole process, so tools on the same network load it once."""
    key = (name, default_device())
    with _SHARED_LOCK:
        if key not in _SHARED:
            _SHARED[key] = Backbone(name, device=key[1])
        return _SHARED[key]


def prepare_audio(audio: np.ndarray, sample_rate: int, target_sr: int, max_s: float) -> tuple[np.ndarray, list[str], dict]:
    """Mono float32 -> duration cap + quality warnings -> the model's sample rate.

    Audio is first brought to 16 kHz (what the backend loader delivers, and what the training caches
    went through), then to `target_sr`, so direct calls follow the same path as API calls.
    """
    x = to_mono_float32(audio)
    x, warnings, info = check_input(x, int(sample_rate), max_s)
    x = resample(x, int(sample_rate), BACKEND_SR)
    if target_sr != BACKEND_SR:
        x = resample(x, BACKEND_SR, target_sr)
    return x, warnings, info

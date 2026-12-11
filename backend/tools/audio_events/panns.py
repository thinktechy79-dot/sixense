"""PANNs CNN14 backbones (16 kHz and 8 kHz variants) for inference and fine-tuning.

Model code adapted from qiuqiangkong/audioset_tagging_cnn, pytorch/models.py (Cnn14_16k, Cnn14_8k),
MIT License, Copyright (c) 2020 Qiuqiang Kong. Layer names are unchanged so the published
checkpoints load with strict=True.
Pretrained weights: Zenodo record 3987831 (CC BY 4.0).
Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition",
IEEE/ACM TASLP 28 (2020).

Changes from the reference code: one class for both sample rates, forward() returns the 2048-d
embedding plus AudioSet logits, and the log-mel front end always runs in float32 (under float16
autocast the 1e-10 floor of the log would underflow).
"""
from __future__ import annotations

import importlib
import pickle
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

CNN14_CONFIGS = {
    "Cnn14_16k": dict(sample_rate=16000, window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000),
    "Cnn14_8k": dict(sample_rate=8000, window_size=256, hop_size=80, mel_bins=64, fmin=50, fmax=4000),
}
CHECKPOINT_FILES = {"Cnn14_16k": "Cnn14_16k_mAP=0.438.pth", "Cnn14_8k": "Cnn14_8k_mAP=0.416.pth"}
CHECKPOINT_MD5 = {"Cnn14_16k": "362fc5ff18f1d6ad2f6d464b45893f2c", "Cnn14_8k": "8960dff76bce262a9253183015ad171e"}
CHECKPOINT_URLS = {
    "Cnn14_16k": "https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1",
    "Cnn14_8k": "https://zenodo.org/records/3987831/files/Cnn14_8k_mAP%3D0.416.pth?download=1",
}
EMBEDDING_DIM = 2048
AUDIOSET_CLASSES = 527


def _init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.0)


def _init_bn(bn: nn.Module) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        _init_layer(self.conv1)
        _init_layer(self.conv2)
        _init_bn(self.bn1)
        _init_bn(self.bn2)

    def forward(self, x: torch.Tensor, pool_size=(2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14(nn.Module):
    """CNN14 for one sample rate. forward(waveform) -> (embedding (B, 2048), AudioSet logits (B, 527))."""

    def __init__(self, sample_rate: int, window_size: int, hop_size: int, mel_bins: int, fmin: int, fmax: int,
                 classes_num: int = AUDIOSET_CLASSES):
        super().__init__()
        self.sample_rate = sample_rate
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size,
                                                 window="hann", center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
                                                 ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)
        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)
        _init_bn(self.bn0)
        _init_layer(self.fc1)
        _init_layer(self.fc_audioset)

    def logmel(self, waveform: torch.Tensor) -> torch.Tensor:
        """(B, samples) -> (B, 1, frames, mel_bins), always computed in float32."""
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            return self.logmel_extractor(self.spectrogram_extractor(waveform.float()))

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.logmel(waveform)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        if self.training:
            x = self.spec_augmenter(x)
        blocks = (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4, self.conv_block5)
        for block in blocks:
            x = F.dropout(block(x, pool_size=(2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block6(x, pool_size=(1, 1)), p=0.2, training=self.training)
        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        x = F.dropout(x, p=0.5, training=self.training)
        embedding = F.relu_(self.fc1(x))
        return embedding, self.fc_audioset(embedding)


class Cnn14Classifier(nn.Module):
    """CNN14 body + a new task head (level 3b: fine-tuning). forward(waveform) -> task logits."""

    def __init__(self, base: Cnn14, n_classes: int, dropout: float = 0.5):
        super().__init__()
        self.base = base
        self.dropout = dropout
        self.head = nn.Linear(EMBEDDING_DIM, n_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        embedding, _ = self.base(waveform)
        return self.head(F.dropout(embedding, p=self.dropout, training=self.training))


# --------------------------------------------------------------------------- safe checkpoint loading
_GLOBAL_PATTERNS = (r"Unsupported global: GLOBAL ([\w.]+)", r"but got <class '([\w.]+)'>")


def _resolve(qualname: str):
    module, _, attr = qualname.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def safe_torch_load(path: str | Path, max_rounds: int = 12):
    """torch.load(weights_only=True), allow-listing only the numpy types the legacy PANNs files contain.

    The published checkpoints also store the training sampler state as numpy arrays, which the
    weights-only unpickler rejects by default. We allow numpy.* globals one by one and refuse anything else,
    so no arbitrary code from a checkpoint can run.
    """
    allowed: list[tuple[object, str]] = []
    for _ in range(max_rounds):
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(str(path), map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as exc:
            names = [m.group(1) for pat in _GLOBAL_PATTERNS for m in [re.search(pat, str(exc))] if m]
            if not names or not names[0].startswith("numpy.") or names[0] in {n for _, n in allowed}:
                raise
            allowed.append((_resolve(names[0]), names[0]))
    raise RuntimeError(f"{path}: too many non-tensor globals in checkpoint")


def load_cnn14(name: str, checkpoint: str | Path, device: str | torch.device = "cpu") -> Cnn14:
    """Build CNN14 for `name` ("Cnn14_16k" or "Cnn14_8k") and load pretrained weights (strict)."""
    model = Cnn14(**CNN14_CONFIGS[name])
    state = safe_torch_load(checkpoint)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_classifier(checkpoint: str | Path, device: str | torch.device = "cpu") -> tuple[Cnn14Classifier, dict]:
    """Load a fine-tuned classifier saved by training/src/train_nets.py (tensors + plain metadata only)."""
    blob = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    meta = blob["meta"]
    model = Cnn14Classifier(Cnn14(**CNN14_CONFIGS[meta["backbone"]]), n_classes=len(meta["classes"]))
    model.load_state_dict(blob["state_dict"], strict=True)
    return model.to(device).eval(), meta

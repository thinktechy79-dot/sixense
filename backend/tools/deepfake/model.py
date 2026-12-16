"""The deepfake detector network, used by both the training scripts and the API.

How it works, from sound to answer:

    4 s of speech (16 kHz)
      -> XLS-R 300M          a wav2vec 2.0 network already trained on real speech in 128 languages (frozen)
         + LoRA              small extra layers inside it, the part we train ("fine-tuning")
      -> average + spread    one summary vector for the 4 s window
      -> linear layer        one number: above 0 means "AI-generated", below 0 means "human"

Why LoRA (Low-Rank Adaptation)? Fine-tuning all of XLS-R would change 300 million numbers and give a 1.2 GB
file. LoRA keeps the original network as it is and trains a small correction next to each linear layer, so the
trained file is a few MB and fits in the repository.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

BACKBONE = "facebook/wav2vec2-xls-r-300m"  # Apache-2.0
BACKBONE_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"  # pinned, so everyone gets the same weights
SAMPLE_RATE = 16000
HIDDEN = 1024  # size of the XLS-R hidden vectors


class LoRALinear(nn.Module):
    """A frozen linear layer plus a small trainable correction: y = W x + scale * B(A x)."""

    def __init__(self, base: nn.Linear, rank: int, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)  # A: squeeze to a few numbers
        self.up = nn.Linear(rank, base.out_features, bias=False)  # B: back to full size
        nn.init.normal_(self.down.weight, std=1.0 / rank)
        nn.init.zeros_(self.up.weight)  # start as "no change", so training begins from the pretrained network
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.up(self.down(x))


def load_xlsr(n_layers: int, local_only: bool = False):
    """The pretrained XLS-R network with only its first `n_layers` transformer layers."""
    import warnings

    from transformers import Wav2Vec2Config, Wav2Vec2Model
    from transformers.utils import logging

    logging.set_verbosity_error()  # it would warn about the layers we leave out on purpose
    cfg = Wav2Vec2Config.from_pretrained(BACKBONE, revision=BACKBONE_REVISION, local_files_only=local_only)
    cfg.num_hidden_layers = n_layers
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = Wav2Vec2Model.from_pretrained(BACKBONE, revision=BACKBONE_REVISION, config=cfg,
                                            local_files_only=local_only, attn_implementation="sdpa")
    return net.eval().requires_grad_(False)


def normalise(x: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit variance per window, as XLS-R expects. It also removes loudness differences."""
    return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-7)


def frontend(net, x: torch.Tensor) -> torch.Tensor:
    """Waveform -> the input of the first transformer layer (one 1024-d vector every 20 ms)."""
    h, _ = net.feature_projection(net.feature_extractor(normalise(x)).transpose(1, 2))
    return h + net.encoder.pos_conv_embed(h)


def pool(h: torch.Tensor) -> torch.Tensor:
    """Average and spread (standard deviation) over time: (batch, time, 1024) -> (batch, 2048)."""
    h = h.float()
    return torch.cat([h.mean(1), torch.sqrt(h.var(1, unbiased=False) + 1e-6)], dim=-1)


class DeepfakeNet(nn.Module):
    """XLS-R (frozen) + LoRA (optional) + pooling + one linear layer.

    rank = 0 means no LoRA: XLS-R is used as it is and only the linear layer is trained (level 3a of the report).
    """

    def __init__(self, n_layers: int, rank: int = 0, local_only: bool = False):
        super().__init__()
        self.settings = {"n_layers": n_layers, "rank": rank}
        self.net = load_xlsr(n_layers, local_only)
        for layer in self.net.encoder.layers if rank else ():
            att, ff = layer.attention, layer.feed_forward
            for module, names in ((att, ("q_proj", "k_proj", "v_proj", "out_proj")),
                                  (ff, ("intermediate_dense", "output_dense"))):
                for name in names:
                    setattr(module, name, LoRALinear(getattr(module, name), rank))
        self.register_buffer("mean", torch.zeros(2 * HIDDEN))  # used to put all 2048 numbers on the same scale
        self.register_buffer("std", torch.ones(2 * HIDDEN))
        self.out = nn.Linear(2 * HIDDEN, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Windows (batch, samples) -> score per window. Above 0 = AI-generated, below 0 = human."""
        with torch.no_grad():  # everything before the first transformer layer is frozen
            h = frontend(self.net, x)
        for layer in self.net.encoder.layers:
            h = layer(h)[0]
        return self.out((pool(h) - self.mean) / self.std).squeeze(-1)

    # ---- only our own part is saved; the pretrained part is downloaded from Hugging Face
    def own_state(self) -> dict[str, torch.Tensor]:
        return {k: p for k, p in self.named_parameters() if p.requires_grad} | {"mean": self.mean, "std": self.std}

    def save(self, path: Path) -> None:
        arrays = {k: p.detach().cpu().numpy().astype(np.float32) for k, p in self.own_state().items()}
        settings = {f"setting:{k}": np.array(v) for k, v in self.settings.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays, **settings)

    @classmethod
    def load(cls, path: Path, device: str = "cpu", local_only: bool = True) -> "DeepfakeNet":
        """Rebuild the network from our small file plus the pretrained XLS-R."""
        with np.load(path, allow_pickle=False) as f:
            settings = {k.split(":", 1)[1]: int(f[k]) for k in f.files if k.startswith("setting:")}
            arrays = {k: torch.from_numpy(f[k]) for k in f.files if not k.startswith("setting:")}
        model = cls(**settings, local_only=local_only)
        wanted = set(model.own_state())
        if wanted != set(arrays):
            raise ValueError(f"{path.name} does not match the network ({len(wanted ^ set(arrays))} differences)")
        model.load_state_dict(arrays, strict=False)
        return model.to(device).eval()

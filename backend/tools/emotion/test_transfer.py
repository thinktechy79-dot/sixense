"""Shape, training and serving parity for a miniature random encoder. No download."""

import pytest
import torch

from .ser.transfer import Prefix, Tail, bucket


@pytest.mark.parametrize(("n", "target"), [(4000, 4000), (4001, 8000), (64000, 64000)])
def test_padding(n, target):
    assert bucket(n) == target


def test_pair_and_training():
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    cfg = Wav2Vec2Config(
        hidden_size=768,
        intermediate_size=32,
        num_hidden_layers=12,
        num_attention_heads=12,
        conv_dim=(4, 4, 4),
        conv_stride=(5, 4, 4),
        conv_kernel=(8, 8, 8),
        num_conv_pos_embedding_groups=384,
        num_conv_pos_embeddings=4,
    )
    base = Wav2Vec2Model(cfg).eval().requires_grad_(False)
    tail = Tail(base).eval()
    prefix = Prefix(base).eval()
    assert len(prefix.base.encoder.layers) == 10 and len(tail.layers) == 2
    assert not any(p.requires_grad for p in prefix.parameters())
    x = torch.randn(2, 4000)
    with torch.no_grad():
        z = prefix(x, torch.tensor([3980, 4000]))
        one = prefix(x[:1], torch.tensor([3980]))
        assert z.shape == (2, 14, 768)
        torch.testing.assert_close(tail(z)[:1], tail(one), atol=1e-4, rtol=1e-4)
    tail.train()
    logits = tail(z)
    assert logits.shape == (2, 6)
    logits.sum().backward()
    assert all(layer.attention.k_proj.weight.grad.norm() > 0 for layer in tail.layers)

"""Step 5 - level 3a: the pretrained XLS-R network as it is, plus a simple classifier on top.

    python probe_frozen.py

Two questions are answered with validation data only, never with the test sets:

1. Which layer? XLS-R has 24. The early ones describe sound details, the last ones describe words.
2. Does a second source of training data (Fake-or-Real) help?

How: hide one attack (say A03) from training, then test on A03 with the dev speakers, who are not in training
either. This imitates a new voice generator. Repeat for the six attacks and average.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from batches import score_clips
from common import CACHE, RUNS, Clips, eer, log, save_json, save_scores, seed_everything, shared_cutoff_error
from tools.deepfake.model import DeepfakeNet, frontend, load_xlsr, pool

ATTACKS = ["A01", "A02", "A03", "A04", "A05", "A06"]
STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1, 1)  # C of the logistic regression: smaller = simpler model


class Layers(nn.Module):
    """Windows -> summary vectors of the chosen XLS-R layers, shape (batch, layers, 2048)."""

    def __init__(self, layers: list[int]):
        super().__init__()
        self.layers, self.net = layers, load_xlsr(max(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, out = frontend(self.net, x), []
        for i, layer in enumerate(self.net.encoder.layers, start=1):
            h = layer(h)[0]
            if i in self.layers:
                out.append(pool(h))
        return torch.stack(out, dim=1)


def vectors(split: str, layers: list[int], tag: str) -> np.ndarray:
    f = RUNS / "xlsr" / f"{split}_{tag}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, score_clips(Layers(layers).cuda(), split).astype(np.float32 if len(layers) == 1 else np.float16))
        log(f"{split}: XLS-R vectors saved ({tag})")
    return np.load(f, mmap_mode="r")


class Logistic:
    """Logistic regression on the GPU: standardise each feature, then learn one weight per feature.

    The same formula as scikit-learn's LogisticRegression(C=c, class_weight="balanced"), but hundreds of fits
    take minutes instead of hours.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, c: float):
        self.mean, self.std = x.mean(0), x.std(0, unbiased=False) + 1e-8
        x, y = (x - self.mean) / self.std, y.float()
        importance = torch.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))  # both classes count the same
        self.w = torch.zeros(x.shape[1] + 1, device=x.device, requires_grad=True)
        optimiser = torch.optim.LBFGS([self.w], max_iter=300, line_search_fn="strong_wolfe", tolerance_grad=1e-4)

        def loss():
            optimiser.zero_grad()
            z = x @ self.w[1:] + self.w[0]
            value = (c * (importance * nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum()
                     + 0.5 * self.w[1:].square().sum()) / (c * len(y))
            value.backward()
            return value

        optimiser.step(loss)

    @torch.inference_mode()
    def score(self, x: torch.Tensor) -> np.ndarray:
        return (((x - self.mean) / self.std) @ self.w[1:] + self.w[0]).cpu().numpy()


def gpu(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).cuda()


def to_network(head: Logistic, layers: int, rank: int = 0) -> DeepfakeNet:
    """XLS-R + this logistic regression as one network, the form the app uses."""
    model = DeepfakeNet(layers, rank).cuda()
    with torch.no_grad():
        model.mean.copy_(head.mean), model.std.copy_(head.std)
        model.out.weight.copy_(head.w[None, 1:]), model.out.bias.copy_(head.w[:1])
    return model


def hidden_attacks(x_train, train, x_dev, dev, c, x_extra=None, y_extra=None, other=None, keep_scores=None) -> dict:
    """Mean result over the six runs, each with one attack left out of training.

    `keep_scores` (an array, one value per dev clip) receives the scores: each AI clip is scored by the model that
    never saw its attack, and each human clip gets its average over the six models.
    """
    per_attack, other_eer, shared = {}, [], []
    a_train, a_dev = train.meta["attack"].to_numpy(), dev.meta["attack"].to_numpy()
    for attack in ATTACKS:
        keep = torch.from_numpy(a_train != attack).cuda()
        x, y = x_train[keep], gpu(train.label)[keep]
        if x_extra is not None:
            x, y = torch.cat([x, x_extra]), torch.cat([y, y_extra])
        head = Logistic(x, y, c)
        test = (dev.label == 0) | (a_dev == attack)
        s = head.score(x_dev)
        if keep_scores is not None:
            keep_scores[a_dev == attack] = s[a_dev == attack]
            keep_scores[dev.label == 0] += s[dev.label == 0] / len(ATTACKS)
        s = s[test]
        per_attack[attack] = eer(dev.label[test], s)[0]
        if other is not None:
            s_other = head.score(other[0])
            other_eer.append(eer(other[1], s_other)[0])
            shared.append(shared_cutoff_error((dev.label[test], s), (other[1], s_other))[0])
    row = {"C": c, "hidden_attack_eer": float(np.mean(list(per_attack.values()))), "per_attack": per_attack}
    return row if other is None else row | {"other_source_eer": float(np.mean(other_eer)),
                                            "shared_cutoff_error": float(np.mean(shared))}


def main() -> None:
    seed_everything()
    train, dev, every = Clips("la_train"), Clips("la_dev"), list(range(1, 25))
    all_train, all_dev = vectors("la_train", every, "all"), vectors("la_dev", every, "all")
    torch.cuda.empty_cache()

    # ---- question 1: which layer?
    table = []
    for layer in every:
        xt, xd = gpu(all_train[:, layer - 1]), gpu(all_dev[:, layer - 1])
        table += [{"layer": layer} | hidden_attacks(xt, train, xd, dev, c) for c in STRENGTHS]
        log(f"layer {layer:2d}: hidden-attack EER " +
            ", ".join(f"{r['hidden_attack_eer']:.2%} (C={r['C']:g})" for r in table[-len(STRENGTHS):]))
    best = min(table, key=lambda r: r["hidden_attack_eer"])
    layer, tag = best["layer"], f"layer{best['layer']}"
    log(f"chosen: layer {layer}, C={best['C']:g}, per attack {best['per_attack']}")

    # ---- question 2: does Fake-or-Real help?
    extra, other = Clips("for_train"), Clips("for_val")
    xt, xd, xe, ye = gpu(all_train[:, layer - 1]), gpu(all_dev[:, layer - 1]), gpu(vectors("for_train", [layer], tag)[:, 0]), gpu(extra.label)
    val = (gpu(vectors("for_val", [layer], tag)[:, 0]), other.label)
    sources = {"asvspoof": [hidden_attacks(xt, train, xd, dev, c, other=val) for c in STRENGTHS],
               "asvspoof + fake_or_real": [hidden_attacks(xt, train, xd, dev, c, xe, ye, val) for c in STRENGTHS]}
    for name, rows in sources.items():
        for r in rows:
            log(f"{name}, C={r['C']:g}: hidden-attack EER {r['hidden_attack_eer']:.2%}, Fake-or-Real validation EER "
                f"{r['other_source_eer']:.2%}, error with one cut-off for both {r['shared_cutoff_error']:.2%}")
    best_two = min(sources["asvspoof + fake_or_real"], key=lambda r: r["hidden_attack_eer"])
    save_json(RUNS / "level3a.json", {"layers": table, "chosen": best, "sources": sources, "chosen_two_sources": best_two})

    # ---- train both versions on all training clips, save them and score every split
    y = gpu(train.label)
    for name, c, more in (("level3a_frozen", best["C"], ()), ("level3a_for", best_two["C"], (xe, ye))):
        hidden = np.zeros(len(dev))  # scores on attacks the model never saw, used by export_model.py
        hidden_attacks(xt, train, xd, dev, c, *more, keep_scores=hidden)
        save_scores(name, "la_dev_hidden", hidden)
        head = Logistic(torch.cat([xt, xe]), torch.cat([y, ye]), c) if more else Logistic(xt, y, c)
        to_network(head, layer).save(RUNS / "models" / f"{name}.npz")
        for split in ("la_dev", "for_val", "for_test", "la_eval", "itw"):
            if (CACHE / f"{split}.csv").exists():
                s = head.score(gpu(vectors(split, [layer], tag)[:, 0]))
                save_scores(name, split, s)
                log(f"{name} {split}: EER {eer(Clips(split).label, s)[0]:.2%}")


if __name__ == "__main__":
    main()

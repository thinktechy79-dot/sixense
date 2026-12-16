"""Step 7 - put the chosen model into the app.

    python export_model.py --name level3c_lora_for --check check_for_lora

1. Copies the trained part to tools/deepfake/weights/ (the pretrained XLS-R network is downloaded separately).
2. Calibration: turns the raw network score into a probability with two numbers (slope and offset, fitted with
   logistic regression). Human and AI clips get the same total weight, and so does each validation set.

The calibration uses validation clips only, never the test sets. The ASVspoof dev scores come from the validation
run (`--check`), whose model never saw attacks A04 and A06. On attacks it was trained on, a model is almost always
right, so it would learn to be far too sure of itself with new voice generators.
Two training runs never give scores on exactly the same scale. Both models score the same human dev clips (new
speakers for both), so the scores of the validation run are first moved to the scale where these clips match.
(For a level 3a model leave out --check: probe_frozen.py already saved scores where every attack was hidden in turn.)
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np

from common import RUNS, TOOL, Clips, eer, load_scores, log


def same_scale(check: np.ndarray, final: np.ndarray, human: np.ndarray) -> np.ndarray:
    """Move the scores of the validation run so that its human clips get the average and spread of the final model."""
    z = (check - check[human].mean()) / check[human].std()
    return z * final[human].std() + final[human].mean()


def main() -> None:
    from sklearn.linear_model import LogisticRegression

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="the final model")
    ap.add_argument("--check", help="its validation run, trained without some attacks")
    args = ap.parse_args()

    if args.check:
        dev_scores = same_scale(load_scores(args.check, "la_dev"), load_scores(args.name, "la_dev"), Clips("la_dev").label == 0)
    else:
        dev_scores = load_scores(args.name, "la_dev_hidden")
    score, label, weight = [], [], []
    for split, s in (("la_dev", dev_scores), ("for_val", load_scores(args.name, "for_val"))):
        y = Clips(split).label
        score.append(s), label.append(y), weight.append(np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum()))
        log(f"{split}: EER {eer(y, s)[0]:.2%}")
    s, y, w = map(np.concatenate, (score, label, weight))
    fit = LogisticRegression(C=1e6).fit(s[:, None], y, sample_weight=w * len(y) / w.sum())
    slope, offset = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    log(f"P(AI) = sigmoid({slope:.4f} x score + {offset:.4f}); 50% is at score {-offset / slope:.2f}")

    cfg_file = TOOL / "config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg["calibration"] = {"slope": round(slope, 4), "offset": round(offset, 4)}
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    target = TOOL / cfg["weights"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RUNS / "models" / f"{args.name}.npz", target)
    log(f"exported {target.name}, {target.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()

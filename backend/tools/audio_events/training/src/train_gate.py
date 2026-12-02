"""Street-sound gate: "is this one of the 10 street sounds at all?" on the frozen PANNs embedding.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/train_gate.py [--export]

Why: a closed-set 10-class model is confident on anything (out-of-fold, a max-probability threshold
rejected only 8% of unrelated audio, and pure noise came out as "Car Horn"). The gate is a separate
binary head, so the 10-class UrbanSound8K benchmark is unchanged.

    positives  UrbanSound8K windows (official folds; training folds also use the 2 augmented views)
    negatives  ESC-50 non-street classes + LibriSpeech speech (street_unrelated), Donate-a-Cry cries,
               more LibriSpeech, and synthetic steady noise from -75 to -20 dBFS (room tone, hiss)
Negatives get one of 10 folds by group (ESC-50 source recording, speaker, app ID), so no group is
split. The threshold keeps 97% of out-of-fold street windows. With --export, a gate trained on
everything is written to tools/street_sounds/weights/street_gate.npz.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import METRICS_DIR, STREET_CLASSES, TOOLS, AudioStore, data_root, log, save_json, seed_everything  # noqa: E402

KEEP = 0.97


def fold_of(group: str) -> int:
    return zlib.crc32(group.encode()) % 10 + 1


def build_extra_negatives(root: Path, device: str) -> pd.DataFrame:
    """Embed extra 'not a street sound' windows once: Donate-a-Cry, more LibriSpeech, synthetic noise."""
    from augment import colored_noise
    from make_tasks import loudest_window
    from tools.audio_events.audio import make_windows
    from tools.audio_events.pipeline import Backbone

    emb_path = root / "cache" / "emb" / "street_gate_extra_eval.npy"
    csv_path = root / "cache" / "tasks" / "street_gate_extra.csv"
    if emb_path.exists() and csv_path.exists():
        return pd.read_csv(csv_path)
    rng = np.random.default_rng(7)
    windows, rows = [], []
    dac = AudioStore(root, "donateacry", 16000)
    for i, r in dac.meta.iterrows():
        windows.append(loudest_window(dac[i], 16000)[0])
        rows.append({"source": "donateacry", "group": f"dac:{r['app_id']}", "detail": "baby cry"})
    used = set(pd.read_csv(root / "cache" / "tasks" / "street_unrelated.csv")["file"])
    lib = AudioStore(root, "librispeech", 16000)
    for spk, idx in lib.meta.groupby("speaker").groups.items():
        free = [i for i in idx if Path(lib.meta.loc[i, "path"]).name not in used]
        for i in rng.choice(np.asarray(free), size=min(10, len(free)), replace=False):
            windows.append(make_windows(lib[int(i)], 16000, 4.0, 4.0)[0][0])
            rows.append({"source": "librispeech", "group": f"libri:{spk}", "detail": "speech"})
    for k in range(600):
        level = float(rng.uniform(-75, -20))
        windows.append(colored_noise(64000, rng) * np.float32(10 ** (level / 20)))
        rows.append({"source": "synthetic_noise", "group": f"noise:{k}", "detail": f"{level:.0f} dBFS"})
    emb, _ = Backbone("Cnn14_16k", device=device, batch_size=64)(np.stack(windows))
    np.save(emb_path, emb)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    log(f"gate negatives: embedded {len(df)} extra windows")
    return df


def main() -> None:
    import torch

    from cv import run_cv
    from tasks import Task
    from train_heads import HeadModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    root = data_root(args.data_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(0)
    emb = root / "cache" / "emb"
    torch.backends.cudnn.allow_tf32 = False
    extra = build_extra_negatives(root, device)

    street = pd.read_csv(root / "cache" / "tasks" / "street.csv")
    unrel = pd.read_csv(root / "cache" / "tasks" / "street_unrelated.csv")
    esc = pd.read_csv(root / "cache" / "audio" / "esc50.csv").set_index("filename")["src_file"]
    unrel["group"] = [f"esc:{esc[f]}" if s == "esc50" else f"libri:{f.split('-')[0]}" for s, f in zip(unrel["source"], unrel["file"])]
    unrel["detail"] = unrel["label"]
    neg = pd.concat([unrel[["source", "group", "detail"]], extra[["source", "group", "detail"]]], ignore_index=True)
    neg["fold"] = neg["group"].map(fold_of)
    e_neg = np.concatenate([np.load(emb / "street_unrelated_eval.npy"), np.load(emb / "street_gate_extra_eval.npy")])
    views = [np.concatenate([np.load(emb / f"street_{v}.npy"), e_neg]) for v in ("eval", "aug1", "aug2")]
    y = np.concatenate([np.ones(len(street), int), np.zeros(len(neg), int)])
    folds = np.concatenate([street["fold"].to_numpy(), neg["fold"].to_numpy()])
    df = pd.concat([street.assign(source="us8k", detail=street["label"]), neg], ignore_index=True)
    task = Task("street_gate", "street", 16000, ["not_street", "street"], 10, np.arange(len(y)), y, folds, None, df)

    res = run_cv(task, lambda x, yy, wd: HeadModel("linear", wd, device).fit(x, yy, 2), [0.3, 3.0, 10.0, 30.0],
                 views[0], views, label="street_gate")
    p = res["oof"][:, 1]
    thr = float(np.quantile(p[y == 1], 1 - KEEP))
    kept = p >= thr
    per_fold = [{"fold": k, "street_kept": float(kept[(folds == k) & (y == 1)].mean()),
                 "unrelated_rejected": float((~kept[(folds == k) & (y == 0)]).mean())} for k in range(1, 11)]
    by_source = df.assign(kept=kept)[y == 0].groupby("source")["kept"].apply(lambda s: float(1 - s.mean())).to_dict()
    by_class = df.assign(kept=kept)[y == 1].groupby("label")["kept"].mean().reindex(STREET_CLASSES).round(4).to_dict()
    esc_rows = df.assign(kept=kept)[(y == 0) & (df["source"] == "esc50")]
    worst = esc_rows.groupby("detail")["kept"].mean().sort_values(ascending=False).head(8).round(3).to_dict()
    noise = df.assign(kept=kept)[df["source"] == "synthetic_noise"]
    out = {"threshold": thr, "keep_target": KEEP, "chosen": res["chosen"],
           "street_kept": float(kept[y == 1].mean()), "unrelated_rejected": float((~kept[y == 0]).mean()),
           "per_fold": per_fold, "rejected_by_source": by_source, "street_kept_by_class": by_class,
           "esc50_classes_most_often_let_through": worst,
           "synthetic_noise_rejected": float((~noise["kept"]).mean()), "train_seconds": res["train_seconds"]}
    save_json(METRICS_DIR / "street_gate.json", out)
    log(f"gate: keeps {out['street_kept']:.1%} of street windows, rejects {out['unrelated_rejected']:.1%} of unrelated "
        f"(by source {', '.join(f'{k} {v:.0%}' for k, v in by_source.items())})")
    log(f"street kept by class: {by_class}")
    if args.export:
        from tools.audio_events.heads import save_head

        f = res["final"]
        path = TOOLS / "street_sounds" / "weights" / "street_gate.npz"
        save_head(path, ["not_street", "street"], f.mean, f.scale, f.layers(),
                  {"task": "street_gate", "threshold": thr, "keep_target": KEEP, "weight_decay": f.wd, "backbone": "Cnn14_16k"})
        log(f"exported gate -> {path}")


if __name__ == "__main__":
    main()

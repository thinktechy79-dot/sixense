"""Spot-check of the Baby Cry Detection demo (pretrained PANNs, nothing trained), as the team plan asks:
cry vs. not-cry F1 on about 50 labelled sample clips, target >= 0.80.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/baby_demo_spotcheck.py --calibrate
    .venv/Scripts/python -I backend/tools/audio_events/training/src/baby_demo_spotcheck.py

Sample (50 clips, fixed with seed 0 before any score was looked at):
    25 cries      13 ESC-50 crying_baby + 12 Donate-a-Cry, each from a different recording / app installation
    25 non-cries  5 LibriSpeech speakers + one ESC-50 clip from each of 20 household, human and pet classes
Calibration pool: more clips from the same sources that share no recording, app installation or speaker with
the sample. --calibrate uses it, and only it, to pick the network (16 or 8 kHz) and the single decision
threshold (best F1). Then put both in tools/baby_audio/config.json and run without --calibrate to score the sample
through the served predictor, end to end.

Writes reports/baby_demo/sample_clips.csv and reports/metrics/baby_demo_spotcheck.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import METRICS_DIR, REPORTS, AudioStore, data_root, log, save_json  # noqa: E402

NEG_CLASSES = [  # ESC-50 sounds heard at home: human non-speech, interior / domestic, a pet
    "laughing", "coughing", "sneezing", "snoring", "breathing", "footsteps", "clapping", "brushing_teeth",
    "drinking_sipping", "door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks", "can_opening",
    "washing_machine", "vacuum_cleaner", "clock_alarm", "clock_tick", "glass_breaking", "cat"]
SAMPLE_PLAN = {"esc50:crying_baby": 13, "donateacry": 12, "librispeech": 5}  # + 1 per NEG_CLASS
OUT_DIR = REPORTS / "baby_demo"


def pick(meta: pd.DataFrame, rows: np.ndarray, n: int, rng, exclude: set, distinct: bool) -> list[int]:
    """n rows (shuffled) whose group is not excluded; with distinct, at most one row per group."""
    chosen, seen = [], set()
    for i in rng.permutation(rows):
        g = str(meta["group"].iloc[i])
        if g in exclude or (distinct and g in seen):
            continue
        chosen.append(int(i))
        seen.add(g)
        if len(chosen) == n:
            break
    return chosen


def build_sets(root: Path):
    stores = {"esc50": AudioStore(root, "esc50", 16000), "donateacry": AudioStore(root, "donateacry", 16000),
              "librispeech": AudioStore(root, "librispeech", 16000)}
    esc = stores["esc50"].meta
    rng = np.random.default_rng(0)
    sample, used = [], {k: set() for k in stores}

    def add(src: str, idx: list[int], cry: int, out: list, what: str):
        meta = stores[src].meta
        for i in idx:
            used[src].add(str(meta["group"].iloc[i]))
            name = meta["filename"].iloc[i] if "filename" in meta else Path(meta["path"].iloc[i]).name
            out.append({"source": src, "index": i, "file": name, "what": what, "cry": cry})

    cry_rows = np.flatnonzero(esc["label"].to_numpy() == "crying_baby")
    add("esc50", pick(esc, cry_rows, SAMPLE_PLAN["esc50:crying_baby"], rng, set(), True), 1, sample, "crying_baby")
    dac = stores["donateacry"].meta
    add("donateacry", pick(dac, np.arange(len(dac)), SAMPLE_PLAN["donateacry"], rng, set(), True), 1, sample, "cry")
    lib = stores["librispeech"].meta
    add("librispeech", pick(lib, np.arange(len(lib)), SAMPLE_PLAN["librispeech"], rng, set(), True), 0, sample, "speech")
    for cls in NEG_CLASSES:
        add("esc50", pick(esc, np.flatnonzero(esc["label"].to_numpy() == cls), 1, rng, set(), True), 0, sample, cls)

    calib: list[dict] = []
    sample_groups = {k: set(v) for k, v in used.items()}
    add("esc50", pick(esc, cry_rows, 999, rng, sample_groups["esc50"], False), 1, calib, "crying_baby")
    add("donateacry", pick(dac, np.arange(len(dac)), 100, rng, sample_groups["donateacry"], False), 1, calib, "cry")
    add("librispeech", pick(lib, np.arange(len(lib)), 40, rng, sample_groups["librispeech"], False), 0, calib, "speech")
    for cls in NEG_CLASSES:
        add("esc50", pick(esc, np.flatnonzero(esc["label"].to_numpy() == cls), 4, rng, sample_groups["esc50"], False),
            0, calib, cls)
    return stores, pd.DataFrame(sample), pd.DataFrame(calib)


def score(tool, stores, clips: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    scores, labels = [], []
    for r in clips.itertuples():
        res = tool.predict(stores[r.source][int(r.index)], 16000)
        scores.append(float(res.details.get("audioset_cry_probability", 0.0)))  # raw tagger output, before any threshold
        labels.append(res.primary_label)
    return np.array(scores), labels


def binary(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"f1": 2 * p * r / (p + r) if p + r else 0.0, "precision": p, "recall": r,
            "accuracy": (tp + tn) / len(y), "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def load_tool(backbone: str | None = None):
    from tools.baby_audio import BabyAudioTool

    tool = BabyAudioTool()
    if backbone:
        tool.cfg = {**tool.cfg, "backbone": backbone}
    tool.load_model()
    if tool.backbone is None:
        raise SystemExit(f"model not available: {tool.load_error}")
    return tool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--calibrate", action="store_true", help="choose network and threshold on the calibration pool")
    args = ap.parse_args()
    root = data_root(args.data_root)
    stores, sample, calib = build_sets(root)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample.drop(columns="index").to_csv(OUT_DIR / "sample_clips.csv", index=False)
    log(f"sample: {len(sample)} clips ({sample['cry'].sum()} cries); calibration pool: {len(calib)} clips "
        f"({calib['cry'].sum()} cries), no shared recording / app / speaker")
    out_path = METRICS_DIR / "baby_demo_spotcheck.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}

    if args.calibrate:
        from sklearn.metrics import average_precision_score

        y = calib["cry"].to_numpy()
        # log-spaced: the tagger's "Baby cry" probability is tiny on phone-quality cries, so the useful range is low
        grid = np.unique(np.round(np.geomspace(1e-4, 0.9, 160), 4))
        res = {}
        for backbone in ("Cnn14_16k", "Cnn14_8k"):
            s, _ = score(load_tool(backbone), stores, calib)
            f1s = [binary(y, s >= t)["f1"] for t in grid]
            best = int(np.argmax(f1s))
            near = [float(t) for t, f in zip(grid, f1s) if f >= f1s[best] - 0.01]  # thresholds within 0.01 of the best
            # The middle (log scale) of that plateau, not its edge: homes have sounds the pool does not cover.
            thr = float(f"{np.sqrt(min(near) * max(near)):.2g}")
            q = lambda m: np.round(np.quantile(s[m], [0.05, 0.5, 0.95]), 4).tolist()  # noqa: E731
            res[backbone] = {"threshold": thr, **binary(y, s >= thr), "best_f1": f1s[best],
                             "best_f1_threshold": float(grid[best]),
                             "pr_auc": float(average_precision_score(y, s)), "f1_at_0.5": binary(y, s >= 0.5)["f1"],
                             "within_0.01_of_best": [min(near), max(near)],
                             "score_quantiles_5_50_95": {"esc50 cries": q((calib["source"] == "esc50").to_numpy() & (y == 1)),
                                                         "donateacry cries": q((calib["source"] == "donateacry").to_numpy()),
                                                         "not-cry": q(y == 0)}}
            log(f"calibration {backbone}: chosen threshold {thr} (F1 {res[backbone]['f1']:.3f}); best F1 {f1s[best]:.3f} at "
                f"{grid[best]:.4f}, within 0.01 of best: {min(near):.4f}-{max(near):.4f}; PR-AUC {res[backbone]['pr_auc']:.3f}, "
                f"F1 at 0.5 {res[backbone]['f1_at_0.5']:.3f}, score quantiles {res[backbone]['score_quantiles_5_50_95']}")
        out["calibration"] = {"clips": int(len(calib)), "cries": int(y.sum()), "by_network": res}
        save_json(out_path, out)
        return

    tool = load_tool()
    y = sample["cry"].to_numpy()
    s, labels = score(tool, stores, sample)
    pred = np.array([lab == "Baby crying" for lab in labels])
    m = binary(y, pred)
    sample = sample.assign(score=np.round(s, 5), predicted=labels)
    errors = sample[(pred.astype(int) != y)]
    by_source = {f"{src}:{'cry' if c else 'not-cry'}": f"{int((g['predicted'] == 'Baby crying').eq(bool(c)).sum())}/{len(g)}"
                 for (src, c), g in sample.groupby(["source", "cry"])}
    out["spotcheck"] = {"network": tool.cfg["backbone"], "threshold": float(tool.cfg["cry_threshold"]),
                        "clips": int(len(y)), "cries": int(y.sum()), **m, "correct_by_source": by_source,
                        "errors": errors[["source", "file", "what", "cry", "score", "predicted"]].to_dict("records"),
                        "target_f1": 0.80, "target_met": bool(m["f1"] >= 0.80)}
    save_json(out_path, out)
    sample.drop(columns="index").to_csv(OUT_DIR / "sample_clips.csv", index=False)
    log(f"spot-check ({tool.cfg['backbone']}, threshold {tool.cfg['cry_threshold']}): F1 {m['f1']:.3f}, "
        f"precision {m['precision']:.3f}, recall {m['recall']:.3f}, {m['confusion']}; by source {by_source}")
    for e in out["spotcheck"]["errors"]:
        log(f"  error: {e['source']} {e['file']} ({e['what']}) score {e['score']:.3f} -> {e['predicted']}")


if __name__ == "__main__":
    main()

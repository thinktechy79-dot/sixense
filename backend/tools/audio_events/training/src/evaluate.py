"""Score every model's out-of-fold predictions with one protocol; write metrics, figures and the comparison table.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/evaluate.py

Input   data/runs/oof/<task>__<model>.npz  (from zeroshot.py, train_classical.py, train_heads.py, train_nets.py)
Output  reports/metrics/<task>__<model>.json
        reports/figures/confusion_<task>__<model>.png
        reports/comparison.csv and reports/figures/comparison_<task>.png
Metrics are computed per test fold and reported as mean +- std over folds; confusion matrices pool all folds.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (BLUE, FIGURES_DIR, INK, INK2, METRICS_DIR, REPORTS, DETECTOR_CLASSES, binary_metrics,  # noqa: E402
                    classification_metrics, data_root, fold_summary, log, mpl_style, plot_confusion, save_json, titles)
from tasks import TASK_NAMES, load_oof, load_task  # noqa: E402

MODEL_ORDER = ["L0_zeroshot", "L1_mfcc_svm", "L1_mfcc_rf", "L2_cnn", "L3a_panns_linear", "L3a_panns_mlp",
               "L3b_panns_finetune"]
MODEL_NAMES = {"L0_zeroshot": "L0 zero-shot (AudioSet tagger)", "L1_mfcc_svm": "L1 MFCC + SVM",
               "L1_mfcc_rf": "L1 MFCC + random forest", "L2_cnn": "L2 small CNN (log-mel)",
               "L3a_panns_linear": "L3a PANNs embedding + linear", "L3a_panns_mlp": "L3a PANNs embedding + MLP",
               "L3b_panns_finetune": "L3b PANNs fine-tuned"}
TASK_TITLES = {"street": "Street sounds (UrbanSound8K, 10 classes, official 10-fold CV)",
               "baby_det": "Baby cry detector (cry / adult speech / other, 5 grouped folds)",
               "baby_reason": "Cry reason (Donate-a-Cry, 5 reasons, 5 folds grouped by app ID)",
               "baby_reason3": "Cry reason, merged (hungry / pain-discomfort / tired)"}


def mean_std(values) -> dict:
    v = [x for x in values if x == x]
    return {"mean": float(np.mean(v)) if v else float("nan"), "std": float(np.std(v)) if v else float("nan")}


def fold_masks(task):
    return [(k, task.folds == k) for k in range(1, task.n_folds + 1)]


def eval_street(root: Path, task, meta: dict, a: dict) -> dict:
    probs = a["probs"]
    pred = probs.argmax(1)
    pf = [classification_metrics(task.y[m], pred[m], task.classes) for _, m in fold_masks(task)]
    sal = task.df["salience"].to_numpy()
    out = {"summary": fold_summary(pf),
           "per_fold": [{"fold": k, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]} for (k, _), m in zip(fold_masks(task), pf)],
           "pooled": classification_metrics(task.y, pred, task.classes),
           "accuracy_foreground": float(np.mean(pred[sal == 1] == task.y[sal == 1])),
           "accuracy_background": float(np.mean(pred[sal == 2] == task.y[sal == 2]))}
    out["noise_macro_f1"] = {}
    for snr in (20, 10, 0):
        if f"snr{snr}" in a:
            pn = a[f"snr{snr}"].argmax(1)
            out["noise_macro_f1"][str(snr)] = mean_std([classification_metrics(task.y[m], pn[m], task.classes)["macro_f1"]
                                                        for _, m in fold_masks(task)])
    if "unrelated" in a:
        best = probs.max(1)
        t = float(np.percentile(best, 5))
        u = a["unrelated"].max(1)
        src = pd.read_csv(root / "cache" / "tasks" / "street_unrelated.csv")["source"].to_numpy()
        accepted = Counter(task.classes[i] for i in a["unrelated"].argmax(1)[u >= t])
        out["open_set"] = {"threshold": t, "street_kept": float(np.mean(best >= t)),
                           "unrelated_rejected": float(np.mean(u < t)),
                           "esc50_rejected": float(np.mean(u[src == "esc50"] < t)),
                           "speech_rejected": float(np.mean(u[src == "librispeech"] < t)),
                           "accepted_as": dict(accepted.most_common())}
    return out


def eval_baby_det(root: Path, task, meta: dict, a: dict) -> dict:
    probs, pos = a["probs"], DETECTOR_CLASSES.index("baby_cry")
    pred = probs.argmax(1)
    thr = {int(k): float(v) for k, v in meta["thresholds"].items()}
    pf = [classification_metrics(task.y[m], pred[m], task.classes) for _, m in fold_masks(task)]
    bf = [binary_metrics((task.y[m] == pos).astype(int), probs[m, pos], thr[k], hop_s=4.0) for k, m in fold_masks(task)]
    out = {"summary": fold_summary(pf), "pooled": classification_metrics(task.y, pred, task.classes),
           "cry": {k: mean_std([b[k] for b in bf]) for k in ("precision", "recall", "f1", "pr_auc", "false_alarms_per_hour")},
           "cry_thresholds": thr}
    # which negatives raise false cry alarms (pooled over folds, each at its own fold threshold)
    fired = np.zeros(len(task.y), bool)
    for k, m in fold_masks(task):
        fired[m] = probs[m, pos] >= thr[k]
    neg = task.y != pos
    source = task.df["source"].astype(str)
    src = np.where(source.isin(["esc50", "us8k"]), source + ":" + task.df["esc_class"].astype(str), source)
    fa = pd.Series(fired[neg]).groupby(src[neg]).agg(["mean", "size"])
    out["false_alarm_rate_by_source"] = {s: {"rate": float(r["mean"]), "n": int(r["size"])}
                                         for s, r in fa.sort_values("mean", ascending=False).head(10).iterrows()}
    out["noise"] = {}
    for snr in (20, 10, 0):
        if f"snr{snr}" in a:
            pn = a[f"snr{snr}"]
            out["noise"][str(snr)] = {
                "macro_f1": mean_std([classification_metrics(task.y[m], pn[m].argmax(1), task.classes)["macro_f1"] for _, m in fold_masks(task)]),
                "cry_recall": mean_std([binary_metrics((task.y[m] == pos).astype(int), pn[m, pos], thr[k])["recall"] for k, m in fold_masks(task)])}
    if "ext" in a and meta.get("final_threshold") is not None:
        ext = pd.read_csv(root / "cache" / "tasks" / "baby_ext.csv")
        s = pd.Series(a["ext"][:, pos]).groupby(ext["clip"].to_numpy()).max()
        t = float(meta["final_threshold"])
        out["external_esc50_crying_baby"] = {"clips": int(len(s)), "threshold": t, "clip_recall": float(np.mean(s >= t)),
                                             "window_recall": float(np.mean(a["ext"][:, pos] >= t))}
    return out


def eval_reason(root: Path, task, meta: dict, a: dict) -> dict:
    cp, cy, cf = task.clip_view(a["probs"])
    pred = cp.argmax(1)
    masks = [(k, cf == k) for k in range(1, task.n_folds + 1)]
    pf = [classification_metrics(cy[m], pred[m], task.classes) for _, m in masks]
    rng = np.random.default_rng(0)
    maj, rnd = [], []
    for k, m in masks:
        counts = np.bincount(cy[~m], minlength=task.n_classes)
        maj.append(classification_metrics(cy[m], np.full(m.sum(), counts.argmax()), task.classes)["macro_f1"])
        draws = [classification_metrics(cy[m], rng.choice(task.n_classes, m.sum(), p=counts / counts.sum()), task.classes)["macro_f1"]
                 for _ in range(200)]
        rnd.append(float(np.mean(draws)))
    return {"summary": fold_summary(pf), "pooled": classification_metrics(cy, pred, task.classes), "clips": int(len(cy)),
            "baselines": {"majority_macro_f1": mean_std(maj), "stratified_random_macro_f1": mean_std(rnd)}}


def comparison_row(name: str, model: str, meta: dict, m: dict) -> dict:
    s = m["summary"]
    row = {"task": name, "level": meta.get("level", ""), "model": model, "family": meta.get("family", ""),
           "macro_f1": s["macro_f1"]["mean"], "macro_f1_std": s["macro_f1"]["std"],
           "accuracy": s["accuracy"]["mean"], "accuracy_std": s["accuracy"]["std"],
           "balanced_accuracy": s["balanced_accuracy"]["mean"],
           "params": meta.get("params"), "train_minutes": round(meta.get("train_seconds", 0.0) / 60, 1)}
    if "noise_macro_f1" in m:
        for snr, v in m["noise_macro_f1"].items():
            row[f"macro_f1_snr{snr}"] = v["mean"]
    if "open_set" in m:
        row["unrelated_rejected"] = m["open_set"]["unrelated_rejected"]
    if "cry" in m:
        for k in ("precision", "recall", "f1", "pr_auc", "false_alarms_per_hour"):
            row[f"cry_{k}"] = m["cry"][k]["mean"]
        for snr, v in m.get("noise", {}).items():
            row[f"macro_f1_snr{snr}"] = v["macro_f1"]["mean"]
            row[f"cry_recall_snr{snr}"] = v["cry_recall"]["mean"]
        if "external_esc50_crying_baby" in m:
            row["external_cry_recall"] = m["external_esc50_crying_baby"]["clip_recall"]
    if "baselines" in m:
        row["majority_macro_f1"] = m["baselines"]["majority_macro_f1"]["mean"]
        row["random_macro_f1"] = m["baselines"]["stratified_random_macro_f1"]["mean"]
    return row


def comparison_figure(df: pd.DataFrame, name: str) -> None:
    plt = mpl_style()
    d = df[df["task"] == name].copy()
    if d.empty:
        return
    d["order"] = d["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    d = d.sort_values("order", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(d) + 1.0))
    y = np.arange(len(d))
    ax.barh(y, d["macro_f1"], height=0.5, color=BLUE, xerr=d["macro_f1_std"],
            error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
    for yi, (v, s) in enumerate(zip(d["macro_f1"], d["macro_f1_std"])):
        ax.text(v + s + 0.012, yi, f"{v:.3f}", va="center", fontsize=8, color=INK, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})  # keeps baseline lines off the digits
    baselines = []
    for col, label, dash in (("majority_macro_f1", "always 'hungry'", (0, (3, 3))),
                             ("random_macro_f1", "random guess in the label proportions", (0, (1, 1.5)))):
        if col in d and d[col].notna().any():
            base = float(d[col].dropna().iloc[0])
            baselines.append(ax.axvline(base, color=INK2, lw=0.9, ls=dash, zorder=3, label=f"{label} = {base:.2f}"))
    if baselines:
        ax.legend(handles=baselines, loc="lower right", frameon=False, fontsize=7.5, title="Baselines",
                  title_fontsize=7.5, alignment="left")
    ax.set_yticks(y, [MODEL_NAMES.get(m, m) for m in d["model"]])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("macro-F1 (mean over test folds, whisker = 1 std)")
    ax.xaxis.grid(True, color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    titles(fig, TASK_TITLES[name], "Same windows, folds and metric for every level")
    fig.savefig(FIGURES_DIR / f"comparison_{name}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    args = ap.parse_args()
    root = data_root(args.data_root)
    rows = []
    for name in TASK_NAMES:
        task = load_task(root, name)
        for path in sorted((root / "runs" / "oof").glob(f"{name}__*.npz")):
            model = path.stem.split("__", 1)[1]
            meta, a = load_oof(path)
            fn = {"street": eval_street, "baby_det": eval_baby_det}.get(name, eval_reason)
            m = fn(root, task, meta, a)
            save_json(METRICS_DIR / f"{name}__{model}.json", {"task": name, "model": model, "meta": meta, **m})
            cm = m["pooled"]["confusion"]
            plot_confusion(cm, task.classes, f"{MODEL_NAMES.get(model, model)}", TASK_TITLES[name] + " - all test folds pooled, % of each true class",
                           FIGURES_DIR / f"confusion_{name}__{model}.png")
            rows.append(comparison_row(name, model, meta, m))
            log(f"{name:13s} {model:20s} macro-F1 {m['summary']['macro_f1']['mean']:.3f} +- {m['summary']['macro_f1']['std']:.3f}"
                f"  acc {m['summary']['accuracy']['mean']:.3f}")
    df = pd.DataFrame(rows)
    df["order"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df = df.sort_values(["task", "order"]).drop(columns="order")
    df.to_csv(REPORTS / "comparison.csv", index=False, float_format="%.4f")
    for name in TASK_NAMES:
        comparison_figure(df, name)
    log(f"wrote {REPORTS / 'comparison.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()

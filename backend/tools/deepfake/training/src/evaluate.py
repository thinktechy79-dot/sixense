"""Step 8 - compare the models and write the report tables and figures.

    python evaluate.py --final level3c_lora_for

Reads the scores saved by the training scripts, so it runs in seconds. Writes training/reports/results.md,
metrics/results.json and the figures, and puts the final numbers in tools/deepfake/config.json (shown by the app).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import REPORTS, RUNS, TOOL, Clips, eer, load_scores, log, save_json

MODELS = [
    ("level1_rf", "1", "MFCC + Random Forest"),
    ("level1_svm", "1", "MFCC + SVM"),
    ("level2_cnn", "2", "Small CNN on Mel spectrograms"),
    ("level3a_frozen", "3a", "XLS-R, not fine-tuned"),
    ("level3a_for", "3a+", "XLS-R, not fine-tuned, two sources"),
    ("level3b_lora", "3b", "XLS-R + LoRA"),
    ("level3c_lora_for", "3c", "XLS-R + LoRA, two sources"),
]
# Validation runs of finetune.py with two attacks hidden from training: (file, model, which check of the run)
CHECKS = [
    ("check_lora", "3a: XLS-R, not fine-tuned", 0),
    ("check_lora", "3b: XLS-R + LoRA", -1),
    ("check_for_lora", "3a+: XLS-R, not fine-tuned, two training sources", 0),
    ("check_for_lora", "3c: XLS-R + LoRA, two training sources", -1),
]
# How each attack of the test set was made (ASVspoof 2019 paper, Wang et al. 2020)
ATTACKS = {
    "A07": "TTS, vocoder + GAN", "A08": "TTS, neural waveform", "A09": "TTS, vocoder", "A10": "TTS, neural waveform",
    "A11": "TTS, Griffin-Lim", "A12": "TTS, neural waveform", "A13": "TTS + VC, waveform joining",
    "A14": "TTS + VC, vocoder", "A15": "TTS + VC, neural waveform", "A16": "TTS, waveform joining (same method as A04)",
    "A17": "VC, waveform filtering", "A18": "VC, vocoder", "A19": "VC, spectral filtering (same method as A06)",
}
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#eb6834", "#191919", "#666666", "#e7e7e7"


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": "#c2c2c2",
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
    return plt


def save(plt, fig, name: str) -> None:
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures" / f"{name}.png")
    plt.close(fig)


def hbars(ax, names, values, target=None, highlight=None, decimals=1) -> None:
    """Horizontal bars with the value written at the end of each bar."""
    y = np.arange(len(names))[::-1]
    colors = [BLUE if highlight is None or n == highlight else "#a8c8ee" for n in names]
    ax.barh(y, values, height=0.6, color=colors)
    for yy, v in zip(y, values):
        ax.text(v + max(values) * 0.015, yy, f"{v:.{decimals}f}%", va="center", color=INK, fontsize=8.5, zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(y, names)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, max(max(values), target or 0) * 1.15)
    if target:
        ax.axvline(target, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(target, len(names) - 0.45, f" target {target:g}%", color=INK2, fontsize=8, va="bottom", ha="left")


def figures(rows: list[dict], final: str, attack: dict, cfg: dict) -> None:
    plt = style()
    title = next(r["title"] for r in rows if r["name"] == final)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.42 * len(rows) + 1.1), sharey=True)
    for ax, key, head, target in ((axes[0], "la_eval", "ASVspoof 2019 LA eval (mostly new attacks, new speakers)", 5),
                                  (axes[1], "itw", "In-the-Wild (real-world clones)", 20)):
        hbars(ax, [r["title"] for r in rows], [100 * r["eer"][key] for r in rows], target, title)
        ax.set_title(head, loc="left", fontsize=9.5, color=INK, pad=16)
        ax.set_xlabel("Equal Error Rate (%), lower is better")
    fig.tight_layout(w_pad=2)
    save(plt, fig, "1_model_comparison")

    study = RUNS / "level3a.json"
    if study.exists():
        s = json.loads(study.read_text())
        best = {layer: min(r["hidden_attack_eer"] for r in s["layers"] if r["layer"] == layer) for layer in range(1, 25)}
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        ax.plot(list(best), [100 * v for v in best.values()], color=BLUE, lw=2, marker="o", ms=4.5)
        k = s["chosen"]["layer"]
        ax.annotate(f"best: layer {k}, {100 * best[k]:.1f}%", (k, 100 * best[k]), (k, 100 * best[k] * 0.45),
                    ha="center", color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
        ax.set(xlabel="XLS-R layer (1 = closest to the sound, 24 = closest to the words)", xticks=range(1, 25, 2), ylim=(0, None),
               ylabel="EER on a hidden attack (%)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        save(plt, fig, "2_best_layer")

    fig, ax = plt.subplots(figsize=(7, 3.9))
    order = sorted(attack, key=attack.get, reverse=True)
    hbars(ax, [f"{a}  {ATTACKS[a]}" for a in order], [100 * attack[a] for a in order], decimals=2)
    ax.set_xlabel("Equal Error Rate (%), lower is better")
    save(plt, fig, "3_error_per_attack")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.7), sharey=True)
    bins = np.linspace(0, 1, 41)
    for ax, split, head in ((axes[0], "la_eval", "ASVspoof 2019 LA eval"), (axes[1], "itw", "In-the-Wild")):
        p, y = probability(load_scores(final, split), cfg), Clips(split).label
        for c, color, text in ((0, BLUE, "Human"), (1, ORANGE, "AI-generated")):
            share = np.histogram(p[y == c], bins)[0] / (y == c).sum() * 100
            ax.stairs(share, bins, fill=True, color=color, alpha=0.55, label=text)
            ax.stairs(share, bins, color=color, lw=1.2)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
        ax.set_title(head, loc="left", fontsize=9.5)
        ax.set_xlabel("AI probability given by the tool")
        ax.axvspan(*cfg["uncertain_between"], color="#000000", alpha=0.06, lw=0)
        ax.text(np.mean(cfg["uncertain_between"]), 60, 'shown as "Uncertain"', ha="center", color=INK2, fontsize=8)
    axes[0].set_ylabel("% of clips (log scale)")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.88))
    save(plt, fig, "4_probability_distribution")


def validation_table() -> list[str]:
    """The numbers used to choose the final model. They come from training and validation clips only."""
    md = ["## How the final model was chosen (validation data only, no test clips)", "",
          "- **Hidden attacks**: A04 and A06 are removed from the training data, then the model is tested on them with "
          "speakers it never heard. This imitates a new voice generator.",
          "- **Other source**: the validation part of Fake-or-Real, a dataset recorded elsewhere. For the models trained "
          "with Fake-or-Real it is no longer a new source, so that number is easier for them.",
          "- **One cut-off for both**: the error when both sets are judged with the same cut-off, as the app does.", "",
          "| Model | Hidden attacks, EER | Other source, EER | One cut-off for both, error |", "|---|---:|---:|---:|"]
    for file, title, k in CHECKS:
        f = RUNS / f"{file}.json"
        if f.exists():
            h = json.loads(f.read_text())["history"][k]
            md.append(f"| {title} | {h['dev_eer']:.2%} | {h['other_source_eer']:.2%} | {h['shared_cutoff_error']:.2%} |")
    return md + ["", "The XLS-R layer was chosen the same way, hiding each of the six attacks in turn:", "",
                 "![Best layer](figures/2_best_layer.png)", ""]


def probability(score, cfg):
    c = cfg["calibration"]
    return 1 / (1 + np.exp(-(c["slope"] * np.asarray(score, dtype=np.float64) + c["offset"])))


def verdicts(y: np.ndarray, p: np.ndarray, cfg: dict) -> dict:
    """What the user would see: secondary metrics of the plan (accuracy, F1, confusion matrix) at 50%."""
    ai = p >= 0.5
    tp, fp, fn, tn = [int(v.sum()) for v in (ai & (y == 1), ai & (y == 0), ~ai & (y == 1), ~ai & (y == 0))]
    low, high = cfg["uncertain_between"]
    clear = (p <= low) | (p >= high)
    f1_ai, f1_human = 2 * tp / (2 * tp + fp + fn), 2 * tn / (2 * tn + fp + fn)
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
            "macro_f1": (f1_ai + f1_human) / 2, "f1_ai": f1_ai,
            "confusion": {"human_as_human": tn, "human_as_ai": fp, "ai_as_human": fn, "ai_as_ai": tp},
            "uncertain_share": float(1 - clear.mean()), "accuracy_when_not_uncertain": float((ai == (y == 1))[clear].mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", required=True)
    args = ap.parse_args()
    cfg = json.loads((TOOL / "config.json").read_text(encoding="utf-8"))
    splits = ("la_dev", "la_eval", "itw")
    label = {s: Clips(s).label for s in splits}

    rows = []
    for name, level, title in MODELS:
        if load_scores(name, "itw") is not None:
            rows.append({"name": name, "level": level, "title": title,
                         "eer": {s: eer(label[s], load_scores(name, s))[0] for s in splits}})
    md = ["# Results: voice cloning / deepfake detection", "", "Written by `training/src/evaluate.py`.", "",
          "**EER (Equal Error Rate)**: the error rate when \"fake accepted as human\" and \"human called fake\" are equally "
          "frequent. 0% is perfect and 50% is guessing.", "", "## Model comparison", "",
          "| Level | Model | Dev EER (seen attacks) | **ASVspoof eval EER** (target < 5%) | **In-the-Wild EER** (goal <= 20%) |",
          "|---|---|---:|---:|---:|"]
    for r in rows:
        b = "**" if r["name"] == args.final else ""
        md.append(f"| {r['level']} | {b}{r['title']}{b} | {r['eer']['la_dev']:.2%} | {b}{r['eer']['la_eval']:.2%}{b} | {b}{r['eer']['itw']:.2%}{b} |")
    final = next(r for r in rows if r["name"] == args.final)
    for r in rows:
        if all(r["eer"][x] < final["eer"][x] for x in ("la_eval", "itw")):
            md += ["", f"Note: on both test sets, {r['level']} is slightly better than the final model {final['level']}. The final model "
                   "was chosen with validation data only (below), before its own test results were known. Changing the choice "
                   "because of the test results would make them too optimistic, so we kept it."]
    md += ["", "![Model comparison](figures/1_model_comparison.png)", ""]

    md += validation_table()

    y, s, meta = label["la_eval"], load_scores(args.final, "la_eval"), Clips("la_eval").meta
    attack = {a: eer(y[keep], s[keep])[0] for a in ATTACKS
              for keep in [((y == 0) | (meta["attack"] == a)).to_numpy()]}
    md += ["## Error per attack (final model)", "", "| Attack | How it was made | EER |", "|---|---|---:|"]
    md += [f"| {a} | {ATTACKS[a]} | {attack[a]:.2%} |" for a in sorted(attack, key=attack.get, reverse=True)]
    md += ["", "TTS = text to speech, VC = voice conversion (changing one person's voice into another's).", "",
           "![Error per attack](figures/3_error_per_attack.png)", ""]

    seen = {x: verdicts(label[x], probability(load_scores(args.final, x), cfg), cfg) for x in splits}
    low, high = cfg["uncertain_between"]
    md += ["## What the user sees (final model)", "", "Secondary metrics, with the cut-off at 50%:", "",
           "| Test set | Accuracy | Balanced accuracy | Macro-F1 | Human called AI | AI called human |",
           "|---|---:|---:|---:|---:|---:|"]
    for x, title in (("la_eval", "ASVspoof 2019 LA eval"), ("itw", "In-the-Wild")):
        v, c = seen[x], seen[x]["confusion"]
        md.append(f"| {title} | {v['accuracy']:.1%} | {v['balanced_accuracy']:.1%} | {v['macro_f1']:.3f} "
                  f"| {c['human_as_ai']:,} of {c['human_as_ai'] + c['human_as_human']:,} "
                  f"| {c['ai_as_human']:,} of {c['ai_as_human'] + c['ai_as_ai']:,} |")
    md += ["", f"The app is more careful: it gives a verdict only when it is at least {high:.0%} sure, and says \"Uncertain\" otherwise.",
           "", "| Test set | Shown as \"Uncertain\" | Accuracy when a verdict is given |", "|---|---:|---:|"]
    md += [f"| {title} | {seen[x]['uncertain_share']:.1%} | {seen[x]['accuracy_when_not_uncertain']:.1%} |"
           for x, title in (("la_eval", "ASVspoof 2019 LA eval"), ("itw", "In-the-Wild"))]
    md += ["", "![Probabilities](figures/4_probability_distribution.png)"]
    figures(rows, args.final, attack, cfg)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(REPORTS / "metrics" / "results.json", {"final": args.final, "models": rows, "per_attack_eer": attack, "verdicts": seen})
    main_eer, wild_eer = final["eer"]["la_eval"], final["eer"]["itw"]
    cfg["evaluation"]["result"] = f"{main_eer:.2%} (target {'met' if main_eer < 0.05 else 'missed'})"
    cfg["evaluation"]["real_world_test"] = (f"In-the-Wild EER {wild_eer:.2%} (goal <= 20%, "
                                            f"{'met' if wild_eer <= 0.20 else 'missed'})")
    (TOOL / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log("\n" + "\n".join(md[8:8 + len(rows) + 2]))


if __name__ == "__main__":
    main()

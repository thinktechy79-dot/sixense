"""Step 9 - test the tool exactly as the app runs it: in difficult conditions, and for speed.

    python check_served.py

Conditions: the same test clips are scored clean, without the silence at the ends, with background noise, after MP3
compression, with phone-like quality, and cut to 2 seconds. The EER shows how much each change hurts.
It also counts how many of these voices the speech check would wrongly refuse ("No speech detected").
Writes training/reports/robustness.md and metrics/served_checks.json.
"""
from __future__ import annotations

import json
import os
import platform
import time

import numpy as np

from batches import compress, phone
from common import REPORTS, Clips, eer, log, save_json
from tools.deepfake import DeepfakeDetectionTool
from tools.deepfake.audio import make_windows

N = 1000  # clips per class and test set


def noisy(snr_db: float):
    def apply(x, rng):
        noise = rng.standard_normal(len(x))
        return x + noise * np.sqrt(np.mean(x ** 2) / np.mean(noise ** 2)) * 10 ** (-snr_db / 20)
    return apply


CONDITIONS = {
    "Clean (original clip)": lambda x, rng: x,
    "Silence at the ends removed": None,  # handled below
    "Background noise, 20 dB below the voice": noisy(20),
    "Background noise, 10 dB below the voice": noisy(10),
    "MP3 / OGG compression": compress,
    "Phone-like quality": phone,
    "Only 2 seconds": lambda x, rng: x[:32000],
}


def write_report() -> None:
    d = json.loads((REPORTS / "metrics" / "served_checks.json").read_text(encoding="utf-8"))
    md = ["# Robustness and speed of the tool in the app", "", "Written by `training/src/check_served.py`.", "",
          f"Random sample of {d['clips_per_class']:,} human and {d['clips_per_class']:,} AI clips per test set, so the clean numbers differ a little "
          "from the full test sets in [results.md](results.md). The last columns use the app's cut-off (50%).", "",
          "| Condition | ASVspoof eval: EER | Human called AI | AI called human | In-the-Wild: EER | Human called AI | AI called human |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in d["conditions"].items():
        md.append(f"| {name} | " + " | ".join(f"{r[s][k]:.1%}" for s in ("la_eval", "itw") for k in ("eer", "human_called_ai", "ai_called_human")) + " |")
    refused = d["voices_refused_by_speech_check"]
    md += ["", f"The speech check wrongly refuses {refused['la_eval']:.1%} of the ASVspoof clips and {refused['itw']:.1%} of the In-the-Wild clips.",
           "", "| Computing time | Seconds |", "|---|---:|"]
    md += [f"| {name.replace('cuda', 'GPU').replace('cpu', 'CPU')} | {v:.2f} |" for name, v in d["seconds"].items()]
    (REPORTS / "robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    tool = DeepfakeDetectionTool()
    tool.load_model()
    assert tool.model is not None, tool.load_error
    table, refused = {}, {}
    for split in ("la_eval", "itw"):
        clips, rng = Clips(split), np.random.default_rng(0)
        rows = np.concatenate([rng.choice(np.flatnonzero(clips.label == c), N, replace=False) for c in (0, 1)])
        for name, change in CONDITIONS.items():
            score = []
            for i in rows:
                x = clips.trimmed(i) if change is None else change(clips[i], np.random.default_rng(int(i)))
                score.append(tool.window_scores(make_windows(x.astype(np.float32))[0]).mean())
            p = tool.probability(np.array(score))
            table.setdefault(name, {})[split] = {
                "eer": eer(clips.label[rows], np.array(score))[0],
                "human_called_ai": float((p[clips.label[rows] == 0] >= 0.5).mean()),
                "ai_called_human": float((p[clips.label[rows] == 1] < 0.5).mean())}
            log(f"{split} | {name}: EER {table[name][split]['eer']:.2%}")
        speech = [tool.speech_tagger(make_windows(clips[i])[0])[1][:, tool.cfg["speech_audioset_index"]].max() for i in rows]
        refused[split] = float((np.array(speech) < tool.cfg["speech_threshold"]).mean())
        log(f"{split}: {refused[split]:.2%} of the voices refused by the speech check")

    speed, voice = {}, np.concatenate([Clips("itw")[i] for i in range(60)])
    for device in ("cuda", "cpu"):
        os.environ["SIXENSE_DEVICE"] = device
        tool = DeepfakeDetectionTool()
        tool.load_model()
        for seconds in (10, 60):
            x, took = voice[:seconds * 16000], []
            for _ in range(5):
                t0 = time.perf_counter()
                tool.predict(x, 16000)
                took.append(time.perf_counter() - t0)
            speed[f"{device}, {seconds} s clip"] = float(np.median(took))
            log(f"speed on {device}, {seconds} s clip: {np.median(took):.2f} s")
    save_json(REPORTS / "metrics" / "served_checks.json", {"clips_per_class": N, "conditions": table,
                                                           "voices_refused_by_speech_check": refused, "seconds": speed,
                                                           "machine": platform.processor()})
    write_report()


if __name__ == "__main__":
    main()

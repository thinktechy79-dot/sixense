"""End-to-end checks of the models the API actually serves (the real predictors, full post-processing).

    .venv/Scripts/python -I backend/tools/audio_events/training/src/check_deployed.py

1. Latency: predict() on 10 s and 60 s clips, median of 5 runs after a warm-up, on the CPU and (when torch
   sees one) the GPU. Run it while nothing else uses the GPU.
2. Street, cross-dataset: ESC-50 dog / siren / car_horn / engine clips (another dataset, never used to
   train the street model) -> share given the matching UrbanSound8K label.
3. Baby (pretrained demo): the 40 ESC-50 crying_baby clips -> share flagged "Baby crying"; and ESC-50 baby-like
   sounds (laughing, coughing, sneezing, cat, ...) -> false-alarm share. Nothing is trained; the one fitted number,
   the cry threshold, was picked by baby_demo_spotcheck.py on a pool that holds 27 of these cry clips and 4 clips
   of most decoy classes, so both shares are slightly optimistic. The spot-check sample is the reported number.
Writes reports/metrics/deployed_checks.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402

from common import METRICS_DIR, AudioStore, data_root, log, save_json  # noqa: E402

ESC_TO_STREET = {"dog": "Dog Bark", "siren": "Siren (Emergency Vehicle)", "car_horn": "Car Horn", "engine": "Engine Idling"}
BABY_DECOYS = ["laughing", "coughing", "sneezing", "cat", "snoring", "breathing", "crow", "rooster", "hen"]


def load_tools(device: str | None = None):
    """Both served tools, loaded the way the API loads them (SIXENSE_DEVICE picks the device)."""
    from tools.baby_audio import BabyAudioTool
    from tools.street_sounds import StreetSoundsTool

    before = os.environ.get("SIXENSE_DEVICE")
    if device:
        os.environ["SIXENSE_DEVICE"] = device
    try:
        street, baby = StreetSoundsTool(), BabyAudioTool()
        street.load_model()
        baby.load_model()
    finally:
        if before is None:
            os.environ.pop("SIXENSE_DEVICE", None)
        else:
            os.environ["SIXENSE_DEVICE"] = before
    return street, baby


def latency_ms(street, baby) -> dict:
    rng = np.random.default_rng(0)
    res: dict = {}
    for secs in (10, 60):
        x = (rng.standard_normal(secs * 16000) * 0.05).astype(np.float32)
        for name, tool in (("street_sounds", street), ("baby_audio", baby)):
            tool.predict(x, 16000)
            times = []
            for _ in range(5):
                t = time.perf_counter()
                tool.predict(x, 16000)
                times.append(time.perf_counter() - t)
            res.setdefault(name, {})[f"{secs}s_clip"] = round(1000 * float(np.median(times)))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    args = ap.parse_args()
    root = data_root(args.data_root)
    import torch

    out: dict = {"latency_ms": {}}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        tools = load_tools(device)
        out["latency_ms"][device] = latency_ms(*tools)
        log(f"latency on {device} (ms): {out['latency_ms'][device]}")
        del tools
    street, baby = load_tools()  # the checks below use the API's default device
    out["device"] = str(street.backbone.device)

    esc = AudioStore(root, "esc50", 16000)
    res = {}
    for cls, want in ESC_TO_STREET.items():
        idx = np.flatnonzero(esc.meta["label"].to_numpy() == cls)
        labels = [street.predict(esc[int(i)], 16000).primary_label for i in idx]
        res[cls] = {"expected": want, "clips": len(idx), "correct": float(np.mean([lab == want for lab in labels])),
                    "unknown": float(np.mean([lab == "No known street sound" for lab in labels])),
                    "top_labels": {k: int(v) for k, v in zip(*np.unique(labels, return_counts=True))}}
    out["street_cross_dataset_esc50"] = res
    log("street on ESC-50: " + ", ".join(f"{k} {v['correct']:.0%}" for k, v in res.items()))

    idx = np.flatnonzero(esc.meta["label"].to_numpy() == "crying_baby")
    labels = [baby.predict(esc[int(i)], 16000).primary_label for i in idx]
    out["baby_external_crying_baby"] = {"clips": len(idx), "flagged_crying": float(np.mean([lab == "Baby crying" for lab in labels]))}
    decoys = {}
    for cls in BABY_DECOYS:
        idx = np.flatnonzero(esc.meta["label"].to_numpy() == cls)
        decoys[cls] = float(np.mean([baby.predict(esc[int(i)], 16000).primary_label == "Baby crying" for i in idx]))
    out["baby_decoys_false_alarm"] = decoys
    log(f"baby: ESC-50 crying_baby flagged {out['baby_external_crying_baby']['flagged_crying']:.0%}; decoys {decoys}")
    save_json(METRICS_DIR / "deployed_checks.json", out)


if __name__ == "__main__":
    main()

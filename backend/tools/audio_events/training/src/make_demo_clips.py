"""Write a small set of demo WAVs for trying both tools in the dashboard (outside the repo; *.wav is git-ignored).

    .venv/Scripts/python -I backend/tools/audio_events/training/src/make_demo_clips.py --out "<project>/demo_clips"

Every clip comes from ESC-50, which the street model never trained on (the baby tool is a pretrained demo and
trained on nothing), plus two composed scenes that show the event timeline. A README lists what each tool
returns for each clip, produced by running the real predictors.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import AudioStore, data_root, log  # noqa: E402

SR = 16000


def pick(esc: AudioStore, label: str, k: int = 0) -> tuple[np.ndarray, str]:
    idx = np.flatnonzero(esc.meta["label"].to_numpy() == label)
    i = int(idx[k])
    return esc[i], str(esc.meta.loc[i, "filename"])


def trim(x: np.ndarray, thresh: float = 1e-4) -> np.ndarray:
    nz = np.flatnonzero(np.abs(x) > thresh)
    return x[nz[0]: nz[-1] + 1] if nz.size else x


def scene(parts: list[tuple[float, np.ndarray, float]], seconds: float, bed: np.ndarray, bed_gain: float) -> np.ndarray:
    """Lay sounds (start_s, audio, gain) over a looped background bed."""
    n = int(seconds * SR)
    out = np.resize(bed, n).astype(np.float32) * bed_gain
    for start, x, g in parts:
        s = int(start * SR)
        e = min(n, s + len(x))
        out[s:e] += g * x[: e - s]
    return np.clip(out, -1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = data_root(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    esc = AudioStore(root, "esc50", SR)
    clips, sources = {}, {}
    for name, label, k in [("street_siren", "siren", 3), ("street_car_horn", "car_horn", 3), ("street_dog", "dog", 3),
                           ("street_engine", "engine", 3), ("baby_crying", "crying_baby", 3),
                           ("baby_not_crying_laughter", "laughing", 3)]:
        clips[name], sources[name] = pick(esc, label, k)
    wind, _ = pick(esc, "wind", 2)
    clips["street_scene_20s"] = scene([(4.0, trim(pick(esc, "siren", 5)[0]), 0.8), (11.0, trim(pick(esc, "car_horn", 6)[0]), 0.8),
                                       (15.5, trim(pick(esc, "dog", 6)[0]), 0.8)], 20.0, wind, 0.3)
    sources["street_scene_20s"] = "ESC-50 wind bed + siren (4 s), car horn (11 s), dog (15.5 s)"
    room = (np.random.default_rng(0).standard_normal(SR * 30) * 10 ** (-55 / 20)).astype(np.float32)
    clips["baby_room_30s"] = scene([(12.0, trim(pick(esc, "crying_baby", 7)[0]), 1.0)], 30.0, room, 1.0)
    sources["baby_room_30s"] = "quiet room tone (-55 dBFS) with an ESC-50 baby cry from 12 s"
    clips["silence_3s"] = np.zeros(3 * SR, np.float32)
    sources["silence_3s"] = "digital silence"

    from tools.baby_audio import BabyAudioTool
    from tools.street_sounds import StreetSoundsTool

    street, baby = StreetSoundsTool(), BabyAudioTool()
    street.load_model()
    baby.load_model()
    lines = ["Demo clips for street_sounds and baby_audio (16 kHz WAV). Upload them in the dashboard.",
             "All clips come from ESC-50, which the street model never trained on. baby_audio is a pretrained",
             "demo (cry vs. not crying only, nothing trained). Speak into the mic to try speech.", ""]
    for name, x in clips.items():
        sf.write(out / f"{name}.wav", x, SR)
        lines.append(f"{name}.wav  [{sources.get(name, '')}]")
        for tool in ([street, baby] if name.startswith("silence") else [street] if name.startswith("street") else [baby]):
            r = tool.predict(x, SR)
            extra = ""
            if tool is street and r.details.get("events"):
                extra = "; events " + ", ".join(f"{e['label']} {e['start_s']}-{e['end_s']}s" for e in r.details["events"])
            if tool is baby and r.details.get("cry_segments"):
                extra = "; cry " + ", ".join(f"{e['start_s']}-{e['end_s']}s" for e in r.details["cry_segments"])
            lines.append(f"    {tool.tool_name}: {r.primary_label} ({r.confidence:.0%}){extra}")
            log(f"{name}: {lines[-1].strip()}")
    (out / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

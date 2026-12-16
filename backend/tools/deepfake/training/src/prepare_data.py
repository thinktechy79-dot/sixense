"""Step 2 - check every clip, store the audio in a fast cache, and write the data investigation report.

    python prepare_data.py

For each split this writes  data/cache/deepfake/<split>.csv  (one row per clip) and  <split>.npy  (the audio,
16 kHz mono). Clips are decoded with the API's own loader, so training sees what the app will see.
The official splits are used as they are: nothing is shuffled between training and test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from common import CACHE, DATA, REPORTS, SPLITS, log

SR = 16000
MAX_S = 30  # longer clips are cut to 30 s


def list_asvspoof(part: str) -> pd.DataFrame:
    """The official protocol file gives speaker, file, attack and label for every clip."""
    base = DATA / "raw" / "asvspoof2019_la" / "LA"
    name = {"train": "train.trn", "dev": "dev.trl", "eval": "eval.trl"}[part]
    rows = pd.read_csv(base / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{name}.txt", sep=" ", header=None,
                       names=["speaker", "file", "unused", "attack", "key"])
    folder = base / f"ASVspoof2019_LA_{part}" / "flac"
    return pd.DataFrame({"path": [str(folder / f"{f}.flac") for f in rows["file"]], "speaker": rows["speaker"],
                         "attack": rows["attack"], "label": (rows["key"] == "spoof").astype(int)})


def list_in_the_wild() -> pd.DataFrame:
    meta = next((DATA / "raw" / "in_the_wild").rglob("meta.csv"))
    rows = pd.read_csv(meta)
    return pd.DataFrame({"path": [str(meta.parent / f) for f in rows["file"]], "speaker": rows["speaker"],
                         "attack": np.where(rows["label"] == "spoof", "unknown", "-"),
                         "label": (rows["label"] == "spoof").astype(int)})


def list_fake_or_real(part: str) -> pd.DataFrame:
    base = next(p for p in (DATA / "raw" / "fake_or_real").rglob(part) if (p / "fake").is_dir())
    files = [(f, int(kind == "fake")) for kind in ("real", "fake") for f in sorted((base / kind).glob("*.wav"))]
    return pd.DataFrame({"path": [str(f) for f, _ in files], "speaker": "", "label": [y for _, y in files],
                         "attack": ["unknown" if y else "-" for _, y in files]})


LISTS = {
    "la_train": lambda: list_asvspoof("train"), "la_dev": lambda: list_asvspoof("dev"),
    "la_eval": lambda: list_asvspoof("eval"), "itw": list_in_the_wild,
    "for_train": lambda: list_fake_or_real("training"), "for_val": lambda: list_fake_or_real("validation"),
    "for_test": lambda: list_fake_or_real("testing"),
}


def probe(path: str) -> tuple[int, int, int]:
    """(samples, sample rate, channels); zeros when the file is missing or unreadable."""
    try:
        info = sf.info(path)
        return info.frames, info.samplerate, info.channels
    except Exception:
        return 0, 0, 0


def decode(job: tuple[list[str], np.ndarray, np.ndarray, str]) -> list[tuple[int, int, int, float]]:
    """Decode a batch of clips into the cache. Returns (samples, speech start, speech end, level in dBFS)."""
    from core.preprocessing import load_audio_bytes
    from tools.deepfake.audio import speech_bounds

    paths, offsets, rooms, out = job
    store = np.load(out, mmap_mode="r+")
    done = []
    for path, offset, room in zip(paths, offsets, rooms):
        try:
            x = load_audio_bytes(Path(path).read_bytes())[0][:room]
            level = 20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12) if len(x) else -240.0
            if level < -90:  # digital silence: nothing to learn from
                raise ValueError("silent")
            store[offset:offset + len(x)] = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
            done.append((len(x), *speech_bounds(x), level))
        except Exception:
            done.append((0, 0, 0, -240.0))
    store.flush()
    return done


def prepare(split: str, pool: ProcessPoolExecutor) -> None:
    table, audio = CACHE / f"{split}.csv", CACHE / f"{split}.npy"
    if table.exists():
        return log(f"{split}: already cached")
    rows = LISTS[split]()
    log(f"{split}: {len(rows)} clips listed")
    rows["source_samples"], rows["source_sr"], rows["channels"] = zip(*pool.map(probe, rows["path"], chunksize=200))
    room = np.ceil(rows["source_samples"] / rows["source_sr"].clip(lower=1) * SR).astype(int).clip(upper=MAX_S * SR) + 8
    offset = np.concatenate(([0], np.cumsum(room)[:-1]))
    store = np.lib.format.open_memmap(audio, mode="w+", dtype=np.int16, shape=(int(room.sum()),))
    store.flush()
    del store
    batches = [range(i, min(i + 200, len(rows))) for i in range(0, len(rows), 200)]
    jobs = [(rows["path"].iloc[b].tolist(), offset[b], room.to_numpy()[b], str(audio)) for b in map(list, batches)]
    results = [r for batch in pool.map(decode, jobs) for r in batch]
    rows["offset"] = offset
    rows["length"], rows["speech_start"], rows["speech_end"], rows["level_dbfs"] = zip(*results)
    rows["path"] = [Path(p).name for p in rows["path"]]  # file names only, no personal folders
    bad = rows["length"] < SR // 10  # missing, unreadable, silent, or shorter than 0.1 s
    rows[bad].to_csv(CACHE / f"{split}_removed.csv", index=False)
    rows[~bad].to_csv(table, index=False)
    log(f"{split}: {int((~bad).sum())} clips cached, {int(bad.sum())} removed")


def investigate() -> None:
    """The plan's data investigation: size, classes, balance, length, sample rate, bad files."""
    lines = ["# Data investigation: voice cloning / deepfake detection", "",
             "Written by `training/src/prepare_data.py`. Label 0 = human (bona fide), 1 = AI-generated (spoof).", "",
             "| Split | Clips | Human | AI-generated | AI share | Speakers | Attacks | Median length | Total | Sample rate | Removed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    silence = ["", "## Silence at the start and end of clips", "",
               "If one class has more silence than the other, a model can cheat by measuring silence instead of "
               "listening to the voice.", "",
               "| Split | Human: median silence | AI-generated: median silence |", "|---|---:|---:|"]
    attacks = ["", "## Clips per attack (ASVspoof 2019 LA)", "", "| Split | Attacks and clip counts |", "|---|---|"]
    for split, title in SPLITS.items():
        if not (CACHE / f"{split}.csv").exists():
            continue
        m = pd.read_csv(CACHE / f"{split}.csv", keep_default_na=False)
        removed = len(pd.read_csv(CACHE / f"{split}_removed.csv"))
        fake = m["label"] == 1
        rates = ", ".join(f"{r / 1000:g} kHz" for r in sorted(m["source_sr"].unique()))
        speakers = m["speaker"].nunique() if (m["speaker"] != "").all() else "not given"
        kinds = m.loc[fake, "attack"].nunique() if (m.loc[fake, "attack"] != "unknown").all() else "not given"
        lines.append(f"| {title} | {len(m):,} | {(~fake).sum():,} | {fake.sum():,} | {fake.mean():.0%} | {speakers} | {kinds} "
                     f"| {m['length'].median() / SR:.1f} s | {m['length'].sum() / SR / 3600:.1f} h | {rates} | {removed} |")
        quiet = (m["speech_start"] + m["length"] - m["speech_end"]) / SR
        silence.append(f"| {title} | {quiet[~fake].median():.2f} s | {quiet[fake].median():.2f} s |")
        if split.startswith("la_"):
            counts = m.loc[fake, "attack"].value_counts().sort_index()
            attacks.append(f"| {split} | {', '.join(f'{a}: {n:,}' for a, n in counts.items())} |")
    overlap = []
    la = {s: set(pd.read_csv(CACHE / f"{s}.csv")["speaker"]) for s in ("la_train", "la_dev", "la_eval")
          if (CACHE / f"{s}.csv").exists()}
    for a, b in (("la_train", "la_dev"), ("la_train", "la_eval"), ("la_dev", "la_eval")):
        if a in la and b in la:
            overlap.append(f"- `{a}` and `{b}` share {len(la[a] & la[b])} speakers.")
    out = REPORTS / "data_investigation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines + silence + attacks + ["", "## Leakage check", ""] + overlap) + "\n", encoding="utf-8")
    log(f"wrote {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(LISTS), default=list(LISTS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.only:
            prepare(split, pool)
    investigate()


if __name__ == "__main__":
    main()

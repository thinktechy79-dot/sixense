import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from . import LABELS, SEED

RAV = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
}
CREMA = dict(
    ANG="angry", DIS="disgust", FEA="fearful", HAP="happy", NEU="neutral", SAD="sad"
)
TESS = dict(
    angry="angry",
    disgust="disgust",
    fear="fearful",
    fearful="fearful",
    happy="happy",
    neutral="neutral",
    sad="sad",
)


def parse(corpus, path):
    stem = path.stem
    if corpus == "ravdess":
        p = stem.split("-")
        if len(p) == 7 and p[:2] == ["03", "01"] and p[2] in RAV and p[6].isdigit():
            return "ravdess_" + p[6], RAV[p[2]]
    elif corpus == "cremad":
        p = stem.split("_")
        if len(p) == 4 and p[0].isdigit() and p[2] in CREMA:
            return "cremad_" + p[0], CREMA[p[2]]
    elif corpus == "tess":
        p = stem.lower().split("_")
        if len(p) >= 3 and p[0] in ("oaf", "yaf") and p[-1] in TESS:
            return "tess_" + p[0], TESS[p[-1]]
    return None


def assign_splits(df, seed=SEED):
    df = df.copy()
    df["split"] = "train"
    for corpus, g in df.groupby("corpus", sort=True):
        if corpus == "tess":
            continue
        actors = np.array(sorted(g.speaker.unique()))
        if len(actors) < 5:
            raise ValueError(f"{corpus}: need >=5 speakers for splits")
        # Each corpus contributes unseen speakers to validation and test.
        rng = np.random.default_rng(seed)
        rng.shuffle(actors)
        n = max(1, round(len(actors) * 0.15))
        df.loc[df.speaker.isin(actors[:n]), "split"] = "test"
        df.loc[df.speaker.isin(actors[n : 2 * n]), "split"] = "val"
    assert df.groupby("speaker").split.nunique().max() == 1
    assert (df.loc[df.corpus == "tess", "split"] == "train").all()
    for s in ["train", "val", "test"]:
        if set(df.loc[df.split == s, "label"]) != set(LABELS):
            raise ValueError(f"Missing class in {s}")
    return df


def build(root, out, allow_missing=False):
    root = Path(root).resolve()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    excluded = []
    counts = {}
    unique_counts = {}
    by_digest = defaultdict(list)
    for corpus in ["ravdess", "cremad", "tess"]:
        files = sorted(
            p
            for p in (root / corpus).rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav"
        )
        counts[corpus] = len(files)
        unique_counts[corpus] = len({p.name.lower() for p in files})
        for p in files:
            rel = str(p.relative_to(root))
            parsed = parse(corpus, p)
            if parsed is None:
                excluded.append(
                    dict(
                        path=rel,
                        reason="outside shared six labels or filename not recognized",
                    )
                )
                continue
            actor, label = parsed
            try:
                info = sf.info(p)
                if info.duration < 0.25:
                    raise ValueError("shorter than 0.25 seconds")
                x, _ = sf.read(p, dtype="float32", always_2d=True)
                if not np.isfinite(x).all() or np.sqrt(np.mean(x * x)) < 1e-5:
                    raise ValueError("silent/nonfinite audio")
                mono = x.mean(axis=1)
                window = 4 * info.samplerate
                if len(mono) > window:
                    start = (len(mono) - window) // 2
                    mono = mono[start : start + window]
                if np.sqrt(np.mean(mono * mono)) < 1e-5:
                    raise ValueError("silent analyzed segment")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                by_digest[digest].append(
                    dict(
                        path=rel,
                        corpus=corpus,
                        speaker=actor,
                        label=label,
                        duration=info.duration,
                        sample_rate=info.samplerate,
                        channels=info.channels,
                        sha256=digest,
                    )
                )
            except Exception as e:
                excluded.append(dict(path=rel, reason=str(e)))
    for group in by_digest.values():
        if len({(r["speaker"], r["label"]) for r in group}) > 1:
            # Quarantine all copies. Do not guess which label or speaker is correct.
            excluded.extend(
                dict(
                    path=r["path"],
                    reason="conflicting exact duplicate: all copies quarantined",
                )
                for r in group
            )
        else:
            rows.append(group[0])
            excluded.extend(
                dict(path=r["path"], reason="exact duplicate") for r in group[1:]
            )
    if not allow_missing:
        for corpus in ["ravdess", "cremad", "tess"]:
            if not any(r["corpus"] == corpus for r in rows):
                raise ValueError(f"No usable {corpus} WAVs under {root / corpus}")
    if not rows:
        raise ValueError("No valid audio found")
    df = assign_splits(pd.DataFrame(rows))
    df.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(excluded, columns=["path", "reason"]).to_csv(
        out / "excluded.csv", index=False
    )
    df.groupby(["corpus", "split", "label"]).size().rename(
        "clips"
    ).reset_index().to_csv(out / "class_counts.csv", index=False)
    stats = df.groupby("corpus").agg(
        clips=("path", "size"),
        speakers=("speaker", "nunique"),
        mean_seconds=("duration", "mean"),
        min_seconds=("duration", "min"),
        max_seconds=("duration", "max"),
        sample_rates=("sample_rate", lambda x: ",".join(map(str, sorted(set(x))))),
    )
    stats.to_csv(out / "dataset_stats.csv")
    split = df.groupby("split").agg(
        clips=("path", "size"), speakers=("speaker", "nunique")
    )
    split.to_csv(out / "split_stats.csv")
    (out / "data_summary.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "raw_wavs": counts,
                "unique_wav_names": unique_counts,
                "kept": len(df),
                "excluded": len(excluded),
                "labels": list(LABELS),
                "speaker_overlap": False,
                "retained_by_corpus": {
                    k: int(v) for k, v in df.groupby("corpus").size().items()
                },
            },
            indent=2,
        )
    )
    print(stats.to_string())
    print(split.to_string())
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--allow-missing", action="store_true", help="Exploratory runs only")
    a = p.parse_args()
    build(a.data, a.out, a.allow_missing)

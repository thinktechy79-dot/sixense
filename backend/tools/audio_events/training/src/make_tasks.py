"""Build the model-ready 4-s windows for every task. Every model level reads these same windows.

    .venv/Scripts/python -I backend/tools/audio_events/training/src/make_tasks.py --jobs 16

Windows come from tools.audio_events.audio.make_windows, the function the API uses, so a test window
looks exactly like what the predictor would build from that audio.

Tasks (data/cache/tasks/, not committed); each has <task>.csv (one row per window) + <task>_eval.npy
    street            UrbanSound8K, one 4-s window per clip at 16 kHz, official folds 1-10   (+ _aug1, _aug2)
    street_unrelated  ESC-50 classes that are not street sounds + LibriSpeech speech, 16 kHz
                      (calibrates and tests the "no known street sound" answer)
    baby              8 kHz windows: Donate-a-Cry -> baby_cry, LibriSpeech -> adult_speech,
                      ESC-50 (not crying_baby) + 1,000 US8K clips -> other_sound            (+ _aug1, _aug2)
                      fold_det: 5 grouped folds (app ID / speaker / src_file / fsID); fold_reason: 5 folds by app ID
    baby_ext          ESC-50 crying_baby, 8 kHz, never trained on (cross-source cry test)
    noise_16000/8000  ambient ESC-50 recordings, used only for the noise-robustness test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this src/ folder (python -I leaves it out)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import STREET_CLASSES, AudioStore, cache_dir, data_root, log  # noqa: E402
from tools.audio_events.audio import make_windows, rms_dbfs  # noqa: E402

WIN_S = 4.0
# ESC-50 classes too close to an UrbanSound8K class to count as "unrelated" to street sounds
ESC50_STREET_LIKE = {"dog", "siren", "car_horn", "engine", "chainsaw", "hand_saw", "fireworks", "helicopter", "airplane", "train"}
ESC50_AMBIENT = ["rain", "wind", "sea_waves", "crickets", "insects", "chirping_birds", "crackling_fire",
                 "washing_machine", "vacuum_cleaner"]


def loudest_window(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """The API's windowing at a fine hop, keeping the window with the most energy."""
    w, starts = make_windows(x, sr, WIN_S, 0.5)
    k = int(np.argmax(np.square(w, dtype=np.float64).sum(axis=1))) if len(w) > 1 else 0
    return w[k], float(starts[k])


def segment(x: np.ndarray, sr: int, start_s: float, margin_s: float = 0.5) -> tuple[np.ndarray, int]:
    """Audio around a window (for augmentation) and the window's start inside it."""
    s = int(start_s * sr)
    s0 = max(0, s - int(margin_s * sr))
    return np.asarray(x[s0: s + int((WIN_S + margin_s) * sr)], dtype=np.float32), s - s0


def build_aug(out: Path, task: str, segs, anchors, sr: int, jobs: int, salt: int) -> None:
    from joblib import Parallel, delayed

    from augment import augment_many

    n = int(WIN_S * sr)
    for k in (1, 2):
        t = time.perf_counter()
        seeds = [salt * 1_000_000 + k * 100_000 + i for i in range(len(segs))]
        batches = [slice(b, b + 64) for b in range(0, len(segs), 64)]
        parts = Parallel(n_jobs=jobs)(delayed(augment_many)(segs[b], anchors[b], sr, n, seeds[b]) for b in batches)
        np.save(out / f"{task}_aug{k}.npy", np.concatenate(parts))
        log(f"{task}: aug{k} built in {time.perf_counter() - t:.0f}s")


def build_street(root: Path, out: Path, jobs: int) -> None:
    st = AudioStore(root, "us8k", 16000)
    meta = st.meta
    x_eval, segs, anchors, rows = [], [], [], []
    for i in range(len(meta)):
        x = st[i]
        w, start = loudest_window(x, 16000)
        x_eval.append(w)
        seg, anchor = segment(x, 16000, start)
        segs.append(seg)
        anchors.append(anchor)
        r = meta.iloc[i]
        rows.append({"src_index": i, "file": r["slice_file_name"], "label": r["label"], "y": STREET_CLASSES.index(r["label"]),
                     "fold": int(r["fold"]), "group": f"us8k:{r['fsID']}", "salience": int(r["salience"]),
                     "duration_s": len(x) / 16000, "start_s": start})
    pd.DataFrame(rows).to_csv(out / "street.csv", index=False)
    np.save(out / "street_eval.npy", np.stack(x_eval))
    log(f"street: {len(rows)} windows")
    build_aug(out, "street", segs, anchors, 16000, jobs, salt=1)


def build_street_unrelated(root: Path, out: Path) -> None:
    rng = np.random.default_rng(0)
    esc, lib = AudioStore(root, "esc50", 16000), AudioStore(root, "librispeech", 16000)
    x_eval, rows = [], []
    for i, r in esc.meta.iterrows():
        if r["label"] in ESC50_STREET_LIKE:
            continue
        w, start = loudest_window(esc[i], 16000)
        x_eval.append(w)
        rows.append({"source": "esc50", "label": r["label"], "file": r["filename"], "start_s": start})
    for spk, idx in lib.meta.groupby("speaker").groups.items():
        for i in rng.choice(np.asarray(idx), size=min(10, len(idx)), replace=False):
            w, starts = make_windows(lib[int(i)], 16000, WIN_S, WIN_S)
            x_eval.append(w[0])
            rows.append({"source": "librispeech", "label": "speech", "file": Path(lib.meta.loc[i, "path"]).name, "start_s": 0.0})
    pd.DataFrame(rows).to_csv(out / "street_unrelated.csv", index=False)
    np.save(out / "street_unrelated_eval.npy", np.stack(x_eval))
    log(f"street_unrelated: {len(rows)} windows")


def build_baby(root: Path, out: Path, jobs: int) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    sr, rng = 8000, np.random.default_rng(0)
    x_eval, segs, anchors, rows = [], [], [], []

    def add(w, x, start, **row):
        x_eval.append(w)
        seg, anchor = segment(x, sr, start)
        segs.append(seg)
        anchors.append(anchor)
        rows.append({"start_s": float(start), **row})

    # Donate-a-Cry: every 4-s window (hop 1 s, as the API) within 10 dB of the clip's loudest window
    dac = AudioStore(root, "donateacry", sr)
    for i, r in dac.meta.iterrows():
        x = dac[i]
        w, starts = make_windows(x, sr, WIN_S, 1.0)
        lv = np.array([rms_dbfs(v) for v in w])
        for v, s in zip(w[lv >= lv.max() - 10], starts[lv >= lv.max() - 10]):
            add(v, x, s, source="donateacry", clip=f"dac:{i}", label="baby_cry", reason=r["label"],
                group=f"dac:{r['app_id']}", file=r["filename"])

    # LibriSpeech: up to 2 non-overlapping windows per utterance, at most 50 windows per speaker
    lib = AudioStore(root, "librispeech", sr)
    for spk, idx in lib.meta.groupby("speaker").groups.items():
        cand = []
        for i in idx:
            x = lib[int(i)]
            w, starts = make_windows(x, sr, WIN_S, WIN_S)
            cand += [(int(i), k, float(starts[k])) for k in range(min(2, len(w)))]
        for j in rng.choice(len(cand), size=min(50, len(cand)), replace=False):
            i, k, s = cand[j]
            x = lib[i]
            w, _ = make_windows(x, sr, WIN_S, WIN_S)
            add(w[k], x, s, source="librispeech", clip=f"libri:{i}", label="adult_speech", reason="",
                group=f"libri:{spk}", file=Path(lib.meta.loc[i, "path"]).name)

    # ESC-50 (all classes except crying_baby): loudest window per clip
    esc = AudioStore(root, "esc50", sr)
    ext_x, ext_rows = [], []
    for i, r in esc.meta.iterrows():
        x = esc[i]
        if r["label"] == "crying_baby":
            w, starts = make_windows(x, sr, WIN_S, 1.0)
            for v, s in zip(w, starts):
                ext_x.append(v)
                ext_rows.append({"clip": f"esc:{i}", "file": r["filename"], "start_s": float(s), "label": "baby_cry",
                                 "group": f"esc:{r['src_file']}"})
            continue
        w, s = loudest_window(x, sr)
        add(w, x, s, source="esc50", clip=f"esc:{i}", label="other_sound", reason="", group=f"esc:{r['src_file']}",
            file=r["filename"], esc_class=r["label"])

    # UrbanSound8K: 100 random clips per class as more "other_sound"
    us = AudioStore(root, "us8k", sr)
    for cls, idx in us.meta.groupby("label").groups.items():
        for i in rng.choice(np.asarray(idx), size=100, replace=False):
            x = us[int(i)]
            w, s = loudest_window(x, sr)
            add(w, x, s, source="us8k", clip=f"us8k:{i}", label="other_sound", reason="",
                group=f"us8k:{us.meta.loc[i, 'fsID']}", file=us.meta.loc[i, "slice_file_name"], esc_class=cls)

    df = pd.DataFrame(rows)
    df["fold_det"] = 0
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, df["label"], df["group"]), 1):
        df.loc[df.index[te], "fold_det"] = f
    clips = df[df["source"] == "donateacry"].drop_duplicates("clip")
    fold_of_clip = {}
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(clips, clips["reason"], clips["group"]), 1):
        fold_of_clip.update({c: f for c in clips["clip"].iloc[te]})
    df["fold_reason"] = df["clip"].map(fold_of_clip).fillna(0).astype(int)
    df.to_csv(out / "baby.csv", index=False)
    np.save(out / "baby_eval.npy", np.stack(x_eval))
    pd.DataFrame(ext_rows).to_csv(out / "baby_ext.csv", index=False)
    np.save(out / "baby_ext_eval.npy", np.stack(ext_x))
    log(f"baby: {len(df)} windows {df['label'].value_counts().to_dict()}; baby_ext: {len(ext_rows)} windows")
    build_aug(out, "baby", segs, anchors, sr, jobs, salt=2)


def build_noise(root: Path, out: Path) -> None:
    for sr in (16000, 8000):
        esc = AudioStore(root, "esc50", sr)
        bank = [loudest_window(esc[i], sr)[0] for i, r in esc.meta.iterrows() if r["label"] in ESC50_AMBIENT]
        np.save(out / f"noise_{sr}.npy", np.stack(bank))
    log(f"noise banks: {len(bank)} ambient recordings ({', '.join(ESC50_AMBIENT)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", nargs="*", choices=["street", "street_unrelated", "baby", "noise"])
    args = ap.parse_args()
    root = data_root(args.data_root)
    out = cache_dir(root, "tasks")
    steps = {"noise": build_noise, "street_unrelated": build_street_unrelated,
             "baby": lambda r, o: build_baby(r, o, args.jobs), "street": lambda r, o: build_street(r, o, args.jobs)}
    for name in args.only or steps:
        steps[name](root, out)


if __name__ == "__main__":
    main()

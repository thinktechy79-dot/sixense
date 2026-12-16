"""Data investigation for the audio-event tools (Day 2 / checkpoint CP1).

Reports, per dataset: number of clips (rows), classes, balance, clip length, sample rate,
channels, bit depth, corrupt / missing / silent / clipped files, exact duplicates, and the
grouping keys we need for leakage-safe splits (US8K fsID + folds, ESC-50 src_file + folds,
Donate-a-Cry app-instance ID, LibriSpeech speaker).

    .venv/Scripts/python backend/tools/audio_events/training/src/investigate.py --data-root "<project>/data"

Outputs
    training/reports/data_investigation/summary.md       tables for the report's data section
    training/reports/data_investigation/figures/*.png    a few charts (light theme, for the report)
    <data-root>/cache/inventory/<dataset>.csv            one row per audio file (not committed)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

TRAINING_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = TRAINING_DIR / "reports" / "data_investigation"

DONATEACRY_REASONS = {"hu": "hungry", "bu": "burping", "bp": "belly_pain", "dc": "discomfort", "ti": "tired",
                      "lo": "lonely", "ch": "cold_hot", "sc": "scared", "dk": "dont_know"}
DONATEACRY_AGES = {"04": "0-4 weeks", "48": "4-8 weeks", "26": "2-6 months", "72": "7 months-2 years", "22": "over 2 years"}
DONATEACRY_RE = re.compile(
    r"^(?P<app_id>[0-9A-Fa-f-]{36})-(?P<ts>\d+)-(?P<version>[\d.]+)-(?P<gender>[mf])-(?P<age>\d{2})-(?P<reason>[a-z]{2})\.wav$")

# ESC-50 classes used by the baby tool as negatives that sound "human/baby-like" (hard negatives).
ESC50_HARD_NEGATIVES = ["cat", "laughing", "coughing", "sneezing", "snoring", "breathing", "crow", "rooster", "hen"]


# --------------------------------------------------------------------------- per-file probe
def probe(path_str: str, signal_stats: bool = True) -> dict:
    """Header + (optional) signal statistics for one audio file. Top-level so it pickles on Windows."""
    path = Path(path_str)
    rec: dict = {"path": path_str, "exists": path.exists(), "readable": False}
    if not rec["exists"]:
        return rec
    try:
        raw = path.read_bytes()
        rec["bytes"] = len(raw)
        rec["md5"] = hashlib.md5(raw).hexdigest()
        info = sf.info(io.BytesIO(raw))
        rec.update(sr=int(info.samplerate), channels=int(info.channels), frames=int(info.frames),
                   duration=info.frames / info.samplerate if info.samplerate else np.nan,
                   subtype=info.subtype, container=info.format)
        if signal_stats:
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            rec["has_nan"] = bool(np.isnan(x).any())
            x = np.nan_to_num(x)
            peak = float(np.max(np.abs(x))) if x.size else 0.0
            rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
            rec["peak"] = peak
            rec["rms_dbfs"] = float(20 * np.log10(rms + 1e-12))
            rec["clip_frac"] = float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
            frame = max(1, int(0.05 * sr))  # 50 ms frames
            n = x.size // frame
            if n:
                f_rms = np.sqrt(np.mean(np.square(x[: n * frame].reshape(n, frame)), axis=1))
                rec["silent_frac"] = float(np.mean(20 * np.log10(f_rms + 1e-12) < -60))
            else:
                rec["silent_frac"] = 1.0
            rec["all_zero"] = peak == 0.0
        rec["readable"] = True
    except Exception as exc:  # unreadable by libsndfile -> backend would fall back to ffmpeg
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return rec


def probe_many(paths: list[str], jobs: int, signal_stats: bool) -> pd.DataFrame:
    from joblib import Parallel, delayed
    recs = Parallel(n_jobs=jobs, batch_size=32)(delayed(probe)(p, signal_stats) for p in paths)
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- dataset readers
def find_one(base: Path, pattern: str) -> Path | None:
    hits = sorted(base.glob(pattern)) if base.exists() else []
    return hits[0] if hits else None


def load_us8k(raw: Path) -> pd.DataFrame | None:
    meta = find_one(raw / "urbansound8k", "**/metadata/UrbanSound8K.csv")
    if meta is None:
        return None
    df = pd.read_csv(meta)
    audio_dir = meta.parent.parent / "audio"
    df["path"] = [str(audio_dir / f"fold{f}" / n) for f, n in zip(df["fold"], df["slice_file_name"])]
    df["label"] = df["class"]
    df["group"] = df["fsID"].astype(str)
    return df


def load_esc50(raw: Path) -> pd.DataFrame | None:
    meta = find_one(raw / "esc50", "**/meta/esc50.csv")
    if meta is None:
        return None
    df = pd.read_csv(meta)
    df["path"] = [str(meta.parent.parent / "audio" / n) for n in df["filename"]]
    df["label"] = df["category"]
    df["group"] = df["src_file"].astype(str)
    return df


def load_donateacry(raw: Path) -> pd.DataFrame | None:
    base = find_one(raw / "donateacry", "**/donateacry_corpus_cleaned_and_updated_data")
    if base is None:
        return None
    rows = []
    for wav in sorted(base.glob("*/*.wav")):
        m = DONATEACRY_RE.match(wav.name)
        row = {"path": str(wav), "folder_label": wav.parent.name, "filename": wav.name, "parsed": bool(m)}
        if m:
            d = m.groupdict()
            row.update(app_id=d["app_id"].lower(), timestamp=int(d["ts"]), app_version=d["version"],
                       gender=d["gender"], age=DONATEACRY_AGES.get(d["age"], d["age"]),
                       filename_label=DONATEACRY_REASONS.get(d["reason"], d["reason"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["label"] = df["folder_label"]
    df["group"] = df.get("app_id")
    return df


def load_librispeech(raw: Path) -> pd.DataFrame | None:
    base = find_one(raw / "librispeech", "**/dev-clean")
    if base is None:
        return None
    rows = [{"path": str(p), "speaker": p.parent.parent.name, "chapter": p.parent.name}
            for p in sorted(base.glob("*/*/*.flac"))]
    df = pd.DataFrame(rows)
    speakers_txt = find_one(raw / "librispeech", "**/SPEAKERS.TXT")
    if speakers_txt is not None:
        sex = {}
        for line in speakers_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(";") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                sex[parts[0]] = parts[1]
        df["sex"] = df["speaker"].map(sex)
    df["label"] = "adult_speech"
    df["group"] = df["speaker"]
    return df


# --------------------------------------------------------------------------- markdown helpers
def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def counts_table(series: pd.Series, name: str) -> pd.DataFrame:
    vc = series.value_counts(dropna=False)
    out = pd.DataFrame({name: vc.index.astype(str), "clips": vc.values})
    out["share %"] = 100 * out["clips"] / out["clips"].sum()
    return out


def audio_format_section(inv: pd.DataFrame) -> list[str]:
    ok = inv[inv["readable"]]
    lines = []
    lines.append(f"- Files listed: **{len(inv):,}** · missing on disk: **{int((~inv['exists']).sum())}** · "
                 f"unreadable by libsndfile: **{int((inv['exists'] & ~inv['readable']).sum())}**")
    if len(ok):
        d = ok["duration"]
        lines.append(f"- Duration (s): min {d.min():.2f} · 5th pct {d.quantile(.05):.2f} · median {d.median():.2f} · "
                     f"max {d.max():.2f} · total {d.sum() / 3600:.2f} h")
        lines.append("- Sample rates: " + ", ".join(f"{int(k):,} Hz × {v:,}" for k, v in ok["sr"].value_counts().items()))
        lines.append("- Channels: " + ", ".join(f"{int(k)} ch × {v:,}" for k, v in ok["channels"].value_counts().items()))
        lines.append("- Sample format: " + ", ".join(f"{k} × {v:,}" for k, v in ok["subtype"].value_counts().items()))
        if "rms_dbfs" in ok:
            lines.append(f"- Loudness (RMS dBFS): median {ok['rms_dbfs'].median():.1f} · "
                         f"near-silent files (< −60 dBFS): **{int((ok['rms_dbfs'] < -60).sum())}** · "
                         f"all-zero: **{int(ok['all_zero'].sum())}** · NaN: **{int(ok['has_nan'].sum())}**")
            lines.append(f"- Clipping (> 1% of samples at full scale): **{int((ok['clip_frac'] > 0.01).sum())}** files · "
                         f"median silent share of a clip (50 ms frames < −60 dBFS): {100 * ok['silent_frac'].median():.0f}%")
    dup = inv.dropna(subset=["md5"]) if "md5" in inv else pd.DataFrame()
    if len(dup):
        groups = dup.groupby("md5").filter(lambda g: len(g) > 1)
        lines.append(f"- Exact duplicate files (identical bytes): **{len(groups):,}** files in "
                     f"**{groups['md5'].nunique():,}** groups")
    return lines


def duplicate_detail(inv: pd.DataFrame, meta: pd.DataFrame, cols: list[str]) -> str:
    if "md5" not in inv:
        return ""
    m = meta.merge(inv[["path", "md5"]], on="path", how="left")
    groups = m.dropna(subset=["md5"]).groupby("md5").filter(lambda g: len(g) > 1)
    if groups.empty:
        return ""
    lines = []
    for col in cols:
        if col in groups:
            crossing = groups.groupby("md5")[col].nunique()
            lines.append(f"  - duplicate groups spanning more than one `{col}`: **{int((crossing > 1).sum())}**")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200, "axes.axisbelow": True,
    })
    return plt


def _titles(fig, title: str, subtitle: str):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=12, fontweight="semibold", color=INK)
    fig.text(0.01, 0.985 - 0.075 * (3.4 / fig.get_figheight()), subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def hbar_counts(counts: pd.Series, title: str, subtitle: str, out: Path, label_keys: list[str]):
    """Single-series horizontal bars (one colour), sorted, values labelled only where the story is."""
    plt = _style()
    counts = counts.sort_values()
    slot_in = 0.26
    fig_h = 1.25 + slot_in * len(counts)
    fig, ax = plt.subplots(figsize=(7.2, fig_h))
    y = np.arange(len(counts))
    ax.barh(y, counts.values, height=0.5, color=BLUE, edgecolor="none")
    ax.set_yticks(y, [str(k).replace("_", " ") for k in counts.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    vmax = counts.max()
    for yi, (k, v) in zip(y, counts.items()):
        if k in label_keys:
            ax.text(v + vmax * 0.012, yi, f"{int(v):,}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_xlim(0, vmax * 1.1)
    ax.set_xlabel("clips")
    _titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / fig_h))
    fig.savefig(out)
    plt.close(fig)


def histogram(values: np.ndarray, bins, title: str, subtitle: str, xlabel: str, out: Path,
              ylabel: str = "clips", logy: bool = False, label_tallest: bool = False):
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    counts, edges, _ = ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=1.0)
    if logy:
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000, 3000, 10000]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    if label_tallest:
        i = int(np.argmax(counts))
        ax.annotate(f"{int(counts[i]):,}", xy=((edges[i] + edges[i + 1]) / 2, counts[i]), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
        if logy:
            ax.set_ylim(bottom=max(1.0, counts[counts > 0].min() * 0.6), top=counts[i] * 2.0)
        else:
            ax.set_ylim(0, counts[i] * 1.12)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel + (" (log scale)" if logy else ""))
    _titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--no-signal-stats", action="store_true")
    args = ap.parse_args()

    raw = args.data_root / "raw"
    inv_dir = args.data_root / "cache" / "inventory"
    fig_dir = args.out / "figures"
    for d in (inv_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    sig = not args.no_signal_stats

    md: list[str] = ["# Data investigation — audio-event tools (street_sounds, baby_audio)", "",
                     "_Generated by `training/src/investigate.py`. Counts are exact; per-file inventories are in "
                     "`data/cache/inventory/` (not committed)._", ""]
    feature_rows = []

    # ---------------- UrbanSound8K
    us = load_us8k(raw)
    md += ["## UrbanSound8K (Street Sound Detection, main dataset)", ""]
    if us is None:
        md += ["_Not downloaded yet._", ""]
    else:
        inv = probe_many(us["path"].tolist(), args.jobs, sig)
        inv.to_csv(inv_dir / "urbansound8k.csv", index=False)
        full = us.merge(inv, on="path", how="left")
        per_class = full.groupby("label").agg(
            clips=("path", "size"),
            foreground=("salience", lambda s: int((s == 1).sum())),
            background=("salience", lambda s: int((s == 2).sum())),
            source_recordings=("fsID", "nunique"),
            mean_duration_s=("duration", "mean"),
            shorter_than_4s=("duration", lambda d: int((d < 3.99).sum())),
        ).reset_index().rename(columns={"label": "class"}).sort_values("clips", ascending=False)
        per_class.insert(2, "share %", 100 * per_class["clips"] / per_class["clips"].sum())
        imbalance = per_class["clips"].max() / per_class["clips"].min()
        md += [f"- **{len(us):,} clips** (rows) · **{us['label'].nunique()} classes** · **{us['fold'].nunique()} predefined folds** · "
               f"**{us['fsID'].nunique():,} source recordings** (fsID) · imbalance max/min = **{imbalance:.2f}**",
               *audio_format_section(inv), duplicate_detail(inv, us, ["fold", "label"]), "",
               "### Clips per class", "", md_table(per_class), "",
               "### Clips per fold × class (official folds — never reshuffle)", ""]
        fold_tab = pd.crosstab(us["label"], us["fold"]).reset_index().rename(columns={"label": "class"})
        fold_tab.columns = [str(c) if c == "class" else f"fold {c}" for c in fold_tab.columns]
        md += [md_table(fold_tab), ""]
        # source recordings should not cross folds (that is what makes the folds leakage-safe)
        crossing = us.groupby("fsID")["fold"].nunique()
        cross_ids = crossing[crossing > 1].index
        cross_desc = "; ".join(
            f"fsID {fs}: {' / '.join(sorted(set(us.loc[us['fsID'] == fs, 'label'])))} in folds "
            f"{' & '.join(map(str, sorted(set(us.loc[us['fsID'] == fs, 'fold']))))} ({int((us['fsID'] == fs).sum())} clips)"
            for fs in cross_ids)
        md += [f"- Source recordings appearing in more than one fold: **{len(cross_ids)}**"
               + (f" — {cross_desc}. Each was cut into two different classes, so one acoustic scene sits on both sides of "
                  "those folds. We keep the official folds (comparable with published results) and treat this as a known "
                  "quirk; expect drilling ↔ jackhammer confusions." if len(cross_ids) else ""), ""]
        quiet = full[full["rms_dbfs"] < -60]
        if len(quiet):
            loudest_peak = 20 * np.log10(quiet["peak"].max() + 1e-12)
            md += [f"- Near-silent clips (RMS below −60 dBFS, loudest peak {loudest_peak:.0f} dBFS): **{len(quiet)}** — "
                   + ", ".join(f"{k} × {v}" for k, v in quiet["label"].value_counts().items())
                   + f" ({int((quiet['salience'] == 2).sum())} of them labelled background). Kept for comparability; "
                   "random-gain augmentation teaches the model that loudness is not the class.", ""]
        short = {t: int((full["duration"] < t).sum()) for t in (0.25, 0.5, 1.0)}
        short_classes = full[full["duration"] < 1.0]["label"].value_counts().head(3)
        md += [f"- Very short clips: **{short[0.25]}** under 0.25 s, **{short[0.5]}** under 0.5 s, **{short[1.0]}** under 1 s "
               f"(mostly {', '.join(f'{k} {v}' for k, v in short_classes.items())}). Padding them to 4 s with digital "
               "silence would let a model learn \"mostly silence ⇒ gun shot / car horn\", which live microphone audio never "
               "shows, so padding uses low-level noise and training mixes in background noise.", ""]
        minority = per_class.nsmallest(2, "clips")["class"].tolist()
        hbar_counts(us["label"].value_counts(), "UrbanSound8K: clips per class",
                    f"8,732 clips; {minority[0].replace('_', ' ')} and {minority[1].replace('_', ' ')} have under half the typical count",
                    fig_dir / "us8k_clips_per_class.png", label_keys=minority + [per_class.iloc[0]["class"]])
        # last bin starts at 3.99 s so the tallest bar = full-length clips = total minus the "shorter" count below
        histogram(full["duration"].dropna().values, np.r_[np.arange(0, 4.0, 0.25), 3.99, 4.25], "UrbanSound8K: clip duration",
                  f"{int((full['duration'] < 3.99).sum()):,} of {len(full):,} clips are shorter than 4 s and will be padded",
                  "duration (s)", fig_dir / "us8k_duration.png", ylabel="clips", logy=True, label_tallest=True)
        feature_rows.append(("Street (UrbanSound8K)", f"{len(us):,}", "10", "4 s @ 16 kHz"))

    # ---------------- ESC-50
    esc = load_esc50(raw)
    md += ["## ESC-50 (street extra check on its 5 folds, baby demo sample clips, crying_baby cross-source test)", ""]
    if esc is None:
        md += ["_Not downloaded yet._", ""]
    else:
        inv = probe_many(esc["path"].tolist(), args.jobs, sig)
        inv.to_csv(inv_dir / "esc50.csv", index=False)
        full = esc.merge(inv, on="path", how="left")
        md += [f"- **{len(esc):,} clips** · **{esc['label'].nunique()} classes** × {int(esc['label'].value_counts().iloc[0])} clips "
               f"(balanced) · **{esc['fold'].nunique()} folds** × {int(esc['fold'].value_counts().iloc[0])} · "
               f"**{esc['src_file'].nunique():,} source recordings** (src_file)",
               *audio_format_section(inv), duplicate_detail(inv, esc, ["fold", "label"]), ""]
        crossing = esc.groupby("src_file")["fold"].nunique()
        crossing_ids = crossing[crossing > 1].index
        pairs = sorted({" / ".join(sorted(set(esc.loc[esc["src_file"] == s, "label"]))) for s in crossing_ids})
        md += [f"- Source recordings appearing in more than one fold: **{len(crossing_ids)}**"
               + (f" — each was cut into two different classes ({'; '.join(pairs)}); negligible, and our own "
                  "splits group by src_file anyway" if len(crossing_ids) else ""), ""]
        cb = full[full["label"] == "crying_baby"]
        md += [f"- `crying_baby`: **{len(cb)} clips** from **{cb['src_file'].nunique()} source recordings**, "
               f"median silent share {100 * cb['silent_frac'].median():.0f}% — held out as the cross-source test for the cry detector",
               "- Hard negatives available for the cry detector: " +
               ", ".join(f"`{c}` ({int((esc['label'] == c).sum())})" for c in ESC50_HARD_NEGATIVES if (esc['label'] == c).any()), ""]
        silent = full.groupby("label")["silent_frac"].median().sort_values(ascending=False).head(8)
        md += ["### Classes with the most digital silence (median share of 50 ms frames below −60 dBFS)", "",
               "ESC-50 clips are padded with silence to 5 s, so window crops must be energy-aware.", "",
               md_table(pd.DataFrame({"class": silent.index, "median silent %": 100 * silent.values})), ""]
        feature_rows.append(("Street extra check (ESC-50)", f"{len(esc):,}", str(esc["label"].nunique()), "4 s @ 16 kHz"))

    # ---------------- Donate-a-Cry
    dac = load_donateacry(raw)
    md += ["## Donate-a-Cry corpus, cleaned set (baby demo sample cries; reasons only in the supplementary experiment)", ""]
    if dac is None:
        md += ["_Not downloaded yet._", ""]
    else:
        inv = probe_many(dac["path"].tolist(), args.jobs, sig)
        inv.to_csv(inv_dir / "donateacry.csv", index=False)
        full = dac.merge(inv, on="path", how="left")
        mism = full[full["parsed"] & (full["folder_label"] != full["filename_label"])]
        per_reason = full.groupby("label").agg(clips=("path", "size"), app_ids=("app_id", "nunique"),
                                               mean_duration_s=("duration", "mean")).reset_index()
        per_reason = per_reason.rename(columns={"label": "reason"}).sort_values("clips", ascending=False)
        per_reason.insert(2, "share %", 100 * per_reason["clips"] / per_reason["clips"].sum())
        clips_per_id = full.groupby("app_id").size()
        reasons_per_id = full.groupby("app_id")["label"].nunique()
        maj = per_reason.iloc[0]
        maj_f1 = 2 * (maj["clips"] / len(full)) / (1 + maj["clips"] / len(full))
        mism_kinds = ", ".join(f"{a} → {b} × {n}" for (a, b), n in
                               Counter(zip(mism["filename_label"], mism["folder_label"])).items())
        md += [f"- **{len(full):,} clips** · **{full['label'].nunique()} reasons** · **{full['app_id'].nunique()} app-instance IDs** "
               f"(our grouping key; one ID = one app installation, the closest proxy for one family) · "
               f"filenames that do not parse: **{int((~full['parsed']).sum())}**",
               f"- Folder label ≠ filename tag: **{len(mism)}** ({mism_kinds or 'none'}). The cleaned set's README says "
               "cold/hot was merged into discomfort on purpose, so the **folder is the label we use**; lonely, scared and "
               "don't-know clips were removed, and non-cry audio was removed by listening.",
               *audio_format_section(inv), duplicate_detail(inv, dac, ["label", "app_id"]), "",
               "### Clips per reason", "", md_table(per_reason), "",
               f"- Always predicting **{maj['reason']}** gives accuracy {100 * maj['clips'] / len(full):.1f}% but macro-F1 only "
               f"**{maj_f1 / full['label'].nunique():.2f}** — accuracy alone would be misleading here.",
               f"- Clips per app ID: median {clips_per_id.median():.0f}, max {clips_per_id.max()} · "
               f"IDs with clips in more than one reason: **{int((reasons_per_id > 1).sum())}**", "",
               "### Who is in the data (self-reported tags)", "",
               md_table(counts_table(full["gender"].map({"m": "male", "f": "female"}), "gender")), "",
               md_table(counts_table(full["age"], "age")), ""]
        hbar_counts(full["label"].value_counts(), "Donate-a-Cry: clips per cry reason",
                    f"{len(full)} clips; '{maj['reason']}' is {100 * maj['clips'] / len(full):.0f}% of the data",
                    fig_dir / "donateacry_clips_per_reason.png",
                    label_keys=[per_reason.iloc[0]["reason"], per_reason.iloc[-1]["reason"]])
        n_single = int((clips_per_id == 1).sum())
        histogram(clips_per_id.values, np.arange(0.5, clips_per_id.max() + 1.5, 1), "Donate-a-Cry: clips per app-instance ID",
                  f"{full['app_id'].nunique()} IDs: {n_single} give a single clip, one gives {clips_per_id.max()}; "
                  "splits keep each ID on one side",
                  "clips from the same app ID", fig_dir / "donateacry_clips_per_id.png", ylabel="app IDs")
        feature_rows.append(("Baby cry demo, labelled sample (no training)", "50", "2 (cry / not cry)", "4 s @ 16 kHz, hop 1 s"))
        feature_rows.append(("Baby cry reason, supplementary (Donate-a-Cry)", f"{len(full):,}", str(full['label'].nunique()),
                             "4 s @ 8 kHz"))

    # ---------------- LibriSpeech
    ls = load_librispeech(raw)
    md += ["## LibriSpeech dev-clean (adult-speech sample clips for the baby demo)", ""]
    if ls is None:
        md += ["_Not downloaded yet._", ""]
    else:
        inv = probe_many(ls["path"].tolist(), args.jobs, sig)
        inv.to_csv(inv_dir / "librispeech_dev_clean.csv", index=False)
        sex = ls.drop_duplicates("speaker")["sex"].value_counts().to_dict() if "sex" in ls else {}
        md += [f"- **{len(ls):,} utterances** · **{ls['speaker'].nunique()} speakers** "
               f"({', '.join(f'{k}: {v}' for k, v in sex.items())}) · grouping key = speaker",
               *audio_format_section(inv), ""]

    # ---------------- features ("columns")
    md += ["## Features per clip / window (the \"columns\")", "",
           md_table(pd.DataFrame([
               ("1 · Classical", "40 MFCC + Δ + ΔΔ → mean & std", "240 numbers"),
               ("2 · Small CNN", "64-band log-Mel spectrogram, 10 ms hop", "64 × 401 per 4 s window"),
               ("3 · PANNs CNN14", "clip embedding (penultimate layer)", "2,048 numbers"),
               ("0 · AudioSet zero-shot (and the baby demo)", "AudioSet class probabilities", "527 numbers"),
           ], columns=["level", "feature", "size"])), ""]
    if feature_rows:
        md += ["### Model inputs", "", md_table(pd.DataFrame(feature_rows, columns=["task", "clips", "classes", "window"])), ""]

    md = [line for line in md if line is not None]
    (args.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {args.out / 'summary.md'}")
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()

"""
Evaluation script for the SIXENSE music_transcription demo.
Owner: Michael Osta

Computes note-onset F1 (the project target is >= 0.70) on a small set of MAESTRO
clips, for both the Basic Pitch predictor and the old librosa baseline.

Folder layout expected in --data-dir (audio + MIDI with the SAME file name stem):

    eval_data/
        piece01.wav   piece01.midi
        piece02.wav   piece02.midi
        ...

Audio can be .wav/.flac/.mp3; MIDI can be .mid/.midi. Sub-folders are searched too.

Usage (from backend/tools/music_transcription, venv active):

    python evaluate.py --data-dir eval_data
    python evaluate.py --data-dir eval_data --clip-start 30 --clip-seconds 30
    python evaluate.py --data-dir eval_data --methods main        # Basic Pitch only

Files it expects in this folder:
    predictor.py            -> the new Basic Pitch predictor      (method "main")
    baseline_librosa.py     -> copy of the OLD librosa predictor  (method "baseline")

Outputs: evaluation_results.json and evaluation_results.csv next to this script.
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import pretty_midi

HERE = Path(__file__).resolve().parent
BACKEND_DIR = HERE.parents[1]          # backend/tools/music_transcription -> backend
sys.path.insert(0, str(BACKEND_DIR))   # so "from core.interface import ..." works

TARGET_F1 = 0.70
SAMPLE_RATE = 16000                    # same as the backend's shared preprocessing
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}
MIDI_EXTS = {".mid", ".midi"}
MIN_NOTE_LEN = 0.01                    # mir_eval needs end > start

METHODS = {
    "main": ("Basic Pitch (predictor.py)", HERE / "predictor.py"),
    "baseline": ("librosa baseline", HERE / "baseline_librosa.py"),
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_tool(path: Path):
    """Import a predictor file by path and return an initialised tool instance."""
    spec = importlib.util.spec_from_file_location(f"_eval_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tool = module.MusicTranscriptionTool()
    tool.load_model()
    return tool


def find_pairs(data_dir: Path):
    """Match audio files with MIDI files that share the same stem."""
    audio = {p.stem: p for p in data_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS}
    midi = {p.stem: p for p in data_dir.rglob("*") if p.suffix.lower() in MIDI_EXTS}
    stems = sorted(set(audio) & set(midi))
    missing = sorted((set(audio) | set(midi)) - set(stems))
    for m in missing:
        print(f"[warn] '{m}' has no matching audio/MIDI pair, skipped.")
    return [(s, audio[s], midi[s]) for s in stems]


def load_reference(midi_path: Path, start: float, duration: float):
    """Reference notes whose onset falls in [start, start + duration), times shifted to 0."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    intervals, pitches = [], []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if start <= n.start < start + duration:
                on = n.start - start
                off = min(max(n.end - start, on + MIN_NOTE_LEN), duration)
                if off > on:
                    intervals.append([on, off])
                    pitches.append(librosa.midi_to_hz(n.pitch))
    return np.array(intervals).reshape(-1, 2), np.array(pitches)


def notes_to_arrays(notes):
    """Convert the PredictionResult notes list to mir_eval arrays."""
    intervals, pitches = [], []
    for n in notes:
        on = float(n["start_sec"])
        off = max(float(n["end_sec"]), on + MIN_NOTE_LEN)
        intervals.append([on, off])
        pitches.append(librosa.midi_to_hz(int(n["midi"])))
    return np.array(intervals).reshape(-1, 2), np.array(pitches)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def score(ref_int, ref_pitch, est_int, est_pitch, tol: float):
    """Return onset+pitch F1 (primary), onset-only F1, and onset+pitch+offset F1."""
    if len(ref_int) == 0:
        return None  # nothing to evaluate against (e.g. silent window)
    if len(est_int) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "onset_only_f1": 0.0, "with_offset_f1": 0.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_int, ref_pitch, est_int, est_pitch,
            onset_tolerance=tol, pitch_tolerance=50.0, offset_ratio=None,
        )
        _, _, f_off, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_int, ref_pitch, est_int, est_pitch,
            onset_tolerance=tol, pitch_tolerance=50.0, offset_ratio=0.2,
        )
        f_onset = mir_eval.transcription.onset_precision_recall_f1(
            ref_int, est_int, onset_tolerance=tol,
        )[2]
    return {
        "precision": float(p), "recall": float(r), "f1": float(f),
        "onset_only_f1": float(f_onset), "with_offset_f1": float(f_off),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Onset-F1 evaluation of the music transcription tool.")
    ap.add_argument("--data-dir", type=Path, default=HERE / "eval_data")
    ap.add_argument("--clip-start", type=float, default=30.0, help="start of the evaluated window (s)")
    ap.add_argument("--clip-seconds", type=float, default=30.0, help="length of the evaluated window (s)")
    ap.add_argument("--tolerance", type=float, default=0.05, help="onset tolerance in seconds (standard: 0.05)")
    ap.add_argument("--methods", default="main,baseline", help="comma list from: main, baseline")
    ap.add_argument("--max-clips", type=int, default=10)
    args = ap.parse_args()

    if not args.data_dir.exists():
        sys.exit(f"Data folder not found: {args.data_dir}")
    pairs = find_pairs(args.data_dir)[: args.max_clips]
    if not pairs:
        sys.exit(f"No audio+MIDI pairs found in {args.data_dir}")
    print(f"Found {len(pairs)} clip(s). Window: {args.clip_start}s + {args.clip_seconds}s, "
          f"onset tolerance {args.tolerance * 1000:.0f} ms\n")

    tools = {}
    for key in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if key not in METHODS:
            sys.exit(f"Unknown method '{key}'. Choose from {list(METHODS)}")
        label, path = METHODS[key]
        if not path.exists():
            print(f"[warn] {path.name} not found, skipping method '{key}'.")
            continue
        print(f"Loading {label} ...")
        tools[key] = (label, load_tool(path))
    if not tools:
        sys.exit("No predictors could be loaded.")

    rows = []
    for stem, audio_path, midi_path in pairs:
        print(f"\n== {stem}")
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True,
                             offset=args.clip_start, duration=args.clip_seconds)
        if y.size == 0:
            print("  [skip] audio window is empty (clip shorter than --clip-start?)")
            continue
        window = len(y) / sr
        ref_int, ref_pitch = load_reference(midi_path, args.clip_start, window)
        print(f"  window={window:.1f}s  reference notes={len(ref_int)}")

        for key, (label, tool) in tools.items():
            t0 = time.time()
            try:
                result = tool.predict(y, sr)
            except Exception as exc:  # keep going if one clip fails
                print(f"  [{key}] FAILED: {exc}")
                continue
            elapsed = time.time() - t0
            est_int, est_pitch = notes_to_arrays(result.details["notes"])
            s = score(ref_int, ref_pitch, est_int, est_pitch, args.tolerance)
            if s is None:
                print(f"  [{key}] skipped (no reference notes in window)")
                continue
            row = {"clip": stem, "method": key, "ref_notes": len(ref_int),
                   "est_notes": len(est_int), "seconds": round(elapsed, 2), **s}
            rows.append(row)
            print(f"  [{key}] est={len(est_int):4d}  P={s['precision']:.3f}  R={s['recall']:.3f}  "
                  f"onset F1={s['f1']:.3f}  (onset-only {s['onset_only_f1']:.3f}, "
                  f"+offset {s['with_offset_f1']:.3f})  {elapsed:.1f}s")

    if not rows:
        sys.exit("\nNo results were produced.")

    # ---- summary ------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"SUMMARY (mean over clips, onset tolerance {args.tolerance * 1000:.0f} ms)")
    print("=" * 70)
    summary = {}
    for key, (label, _) in tools.items():
        mine = [r for r in rows if r["method"] == key]
        if not mine:
            continue
        f1s = np.array([r["f1"] for r in mine])
        summary[key] = {
            "label": label, "clips": len(mine),
            "mean_f1": float(f1s.mean()), "std_f1": float(f1s.std()),
            "mean_precision": float(np.mean([r["precision"] for r in mine])),
            "mean_recall": float(np.mean([r["recall"] for r in mine])),
            "mean_onset_only_f1": float(np.mean([r["onset_only_f1"] for r in mine])),
            "mean_with_offset_f1": float(np.mean([r["with_offset_f1"] for r in mine])),
        }
        verdict = "TARGET MET" if f1s.mean() >= TARGET_F1 else "below target"
        print(f"{label:28s} onset F1 = {f1s.mean():.3f} ± {f1s.std():.3f}  "
              f"(P={summary[key]['mean_precision']:.3f}, R={summary[key]['mean_recall']:.3f})  "
              f"[{verdict}, target {TARGET_F1}]")

    out_json = HERE / "evaluation_results.json"
    out_csv = HERE / "evaluation_results.csv"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"settings": {k: str(v) for k, v in vars(args).items()},
                   "target_f1": TARGET_F1, "summary": summary, "per_clip": rows}, f, indent=2)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out_json.name} and {out_csv.name}")


if __name__ == "__main__":
    main()
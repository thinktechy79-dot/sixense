"""
Threshold tuning for the Basic Pitch music transcription demo.
Owner: Michael Osta

IMPORTANT: run this on VALIDATION clips (a different set from your test clips),
then report the final score with evaluate.py on the TEST clips. Tuning and
reporting on the same clips gives an inflated, dishonest number.

    python fetch_maestro.py --split validation --n 5 --out tune_data --seed 1
    python tune.py --data-dir tune_data            # full grid (72 settings)
    python tune.py --data-dir tune_data --quick    # 6 settings, fast check

The neural network runs ONCE per clip; every setting only redoes the cheap
note-extraction step, so the whole grid takes minutes, not hours.

Run from backend/tools/music_transcription with the venv active.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from evaluate import (BACKEND_DIR, SAMPLE_RATE, find_pairs, load_reference,
                      notes_to_arrays, score)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

BP_SR = 22050
DEFAULTS = dict(onset=0.5, frame=0.3, min_len=127.7, min_vel=0)

FULL_GRID = dict(onset=[0.4, 0.5, 0.6, 0.7], frame=[0.2, 0.3, 0.4],
                 min_len=[58.0, 127.7], min_vel=[0, 40, 50])
QUICK_GRID = dict(onset=[0.4, 0.5, 0.6], frame=[0.3], min_len=[127.7], min_vel=[0, 45])


def derive_notes(output, onset, frame, min_len_ms, min_vel):
    """Turn cached model output into notes for one setting (fast, no neural net)."""
    from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
    from basic_pitch.note_creation import model_output_to_notes

    min_note_len = int(np.round(min_len_ms / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP)))
    _, events = model_output_to_notes(
        output, onset_thresh=onset, frame_thresh=frame,
        min_note_len=min_note_len, include_pitch_bends=False,
    )
    notes = []
    for start, end, midi, amp, *_ in events:
        if int(round(min(1.0, float(amp)) * 127)) >= min_vel:
            notes.append({"midi": int(midi), "start_sec": float(start), "end_sec": float(end)})
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir", type=Path, action="append", dest="data_dirs",
        help="validation folder; repeat to combine domains (default: tune_data)",
    )
    ap.add_argument("--clip-start", type=float, default=30.0)
    ap.add_argument("--clip-seconds", type=float, default=30.0)
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--max-clips", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results-prefix", default="tune_results")
    args = ap.parse_args()

    data_dirs = args.data_dirs or [HERE / "tune_data"]
    pairs = []
    seen_stems = set()
    for data_dir in data_dirs:
        for pair in find_pairs(data_dir):
            if pair[0] not in seen_stems:
                pairs.append(pair)
                seen_stems.add(pair[0])
    pairs = pairs[: args.max_clips]
    if not pairs:
        sys.exit(f"No audio+MIDI pairs found in: {', '.join(map(str, data_dirs))}")

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, run_inference
    model = Model(ICASSP_2022_MODEL_PATH)

    # ---- run the neural network once per clip ---------------------------------
    clips = []
    for stem, audio_path, midi_path in pairs:
        y, sr = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True,
                             offset=args.clip_start, duration=args.clip_seconds)
        if y.size == 0:
            print(f"[skip] {stem}: window is empty")
            continue
        ref_int, ref_pitch = load_reference(midi_path, args.clip_start, len(y) / sr)
        if len(ref_int) == 0:
            print(f"[skip] {stem}: no reference notes in window")
            continue
        y22 = librosa.resample(y, orig_sr=sr, target_sr=BP_SR)  # same path as predictor.py
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            sf.write(tmp, y22, BP_SR)
            t0 = time.time()
            output = run_inference(tmp, model)
        finally:
            os.remove(tmp)
        print(f"Model run on {stem}: {time.time() - t0:.1f}s, {len(ref_int)} reference notes")
        clips.append((stem, output, ref_int, ref_pitch))
    if not clips:
        sys.exit("No usable clips.")

    # ---- sweep the grid ----------------------------------------------------------
    grid = QUICK_GRID if args.quick else FULL_GRID
    combos = list(itertools.product(grid["onset"], grid["frame"], grid["min_len"], grid["min_vel"]))
    if tuple(DEFAULTS.values()) not in combos:
        combos.insert(0, tuple(DEFAULTS.values()))  # always include the library default
    print(f"\nTrying {len(combos)} settings on {len(clips)} clip(s)...\n")

    rows = []
    for i, (onset, frame, min_len, min_vel) in enumerate(combos, 1):
        f1s, ps, rs = [], [], []
        for stem, output, ref_int, ref_pitch in clips:
            notes = derive_notes(output, onset, frame, min_len, min_vel)
            est_int, est_pitch = notes_to_arrays(notes)
            s = score(ref_int, ref_pitch, est_int, est_pitch, args.tolerance)
            f1s.append(s["f1"]); ps.append(s["precision"]); rs.append(s["recall"])
        rows.append({"onset_threshold": onset, "frame_threshold": frame,
                     "min_note_length_ms": min_len, "min_velocity": min_vel,
                     "mean_f1": float(np.mean(f1s)), "mean_precision": float(np.mean(ps)),
                     "mean_recall": float(np.mean(rs))})
        print(f"[{i:3d}/{len(combos)}] onset={onset} frame={frame} len={min_len} vel>={min_vel}"
              f"  ->  F1={rows[-1]['mean_f1']:.3f}")

    rows.sort(key=lambda r: r["mean_f1"], reverse=True)
    default_row = next(r for r in rows
                       if (r["onset_threshold"], r["frame_threshold"],
                           r["min_note_length_ms"], r["min_velocity"]) == tuple(DEFAULTS.values()))

    print("\n" + "=" * 78 + "\nTOP 10 (mean onset F1 over validation clips)\n" + "=" * 78)
    for r in rows[:10]:
        print(f"F1={r['mean_f1']:.3f}  P={r['mean_precision']:.3f}  R={r['mean_recall']:.3f}  |  "
              f"onset={r['onset_threshold']} frame={r['frame_threshold']} "
              f"len={r['min_note_length_ms']}ms vel>={r['min_velocity']}")
    best = rows[0]
    print(f"\nLibrary default : F1={default_row['mean_f1']:.3f}")
    print(f"Best setting    : F1={best['mean_f1']:.3f}  (gain {best['mean_f1'] - default_row['mean_f1']:+.3f})")
    print("\nPaste into predictor.py:\n"
          f"ONSET_THRESHOLD = {best['onset_threshold']}\n"
          f"FRAME_THRESHOLD = {best['frame_threshold']}\n"
          f"MIN_NOTE_LENGTH_MS = {best['min_note_length_ms']}\n"
          f"MIN_VELOCITY = {best['min_velocity']}")
    print("\nNow run evaluate.py on your separate TEST clips to get the number you report.")

    with open(HERE / f"{args.results_prefix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(HERE / f"{args.results_prefix}.json", "w", encoding="utf-8") as f:
        json.dump({"clips": [c[0] for c in clips], "default": default_row, "best": best, "all": rows}, f, indent=2)
    print(f"Saved {args.results_prefix}.csv and {args.results_prefix}.json")


if __name__ == "__main__":
    main()

"""
Download a small, reproducible set of MAESTRO v3 clips for SIXENSE evaluation.
Owner: Michael Osta

Downloads ONLY the pieces you ask for (not the ~100 GB archive) by reading
individual files out of the remote zip with HTTP range requests.

    pip install remotezip
    python fetch_maestro.py --split test --n 10 --out eval_data                 # for evaluate.py
    python fetch_maestro.py --split validation --n 5 --out tune_data --seed 1   # for tune.py
    python fetch_maestro.py --split test --n 10 --dry-run                       # just list the picks

Each piece is saved as <stem>.wav (resampled to 16 kHz mono, so ~6x smaller)
plus <stem>.midi, and a manifest.csv (composer, title, split, year, duration)
is written for your report. Re-running skips pieces that already exist.

MAESTRO's train/validation/test splits do not overlap, so tuning on validation
and reporting on test is a clean protocol.
"""
import argparse
import csv
import random
import re
import shutil
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
CSV_URL = BASE + "maestro-v3.0.0.csv"
ZIP_URL = BASE + "maestro-v3.0.0.zip"
SAMPLE_RATE = 16000


def slug(text: str, limit: int = 28) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:limit]


def load_rows(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(rows, split, n, min_s, max_s, seed):
    """Deterministic pick, spread across composers as much as possible."""
    pool = [r for r in rows if r["split"] == split and min_s <= float(r["duration"]) <= max_s]
    random.Random(seed).shuffle(pool)
    for cap in range(1, n + 1):  # allow at most `cap` pieces per composer
        picked, counts = [], {}
        for r in pool:
            c = r["canonical_composer"]
            if counts.get(c, 0) < cap:
                picked.append(r)
                counts[c] = counts.get(c, 0) + 1
            if len(picked) == n:
                return picked
    return pool[:n]


def find_member(names, filename):
    candidate = "maestro-v3.0.0/" + filename
    if candidate in set(names):
        return candidate
    for n in names:
        if n.endswith(filename):
            return n
    raise FileNotFoundError(f"{filename} not found inside the zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("eval_data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-seconds", type=float, default=120, help="skip pieces shorter than this")
    ap.add_argument("--max-seconds", type=float, default=420, help="skip pieces longer (keeps downloads small)")
    ap.add_argument("--csv", type=Path, default=None, help="use a local maestro-v3.0.0.csv instead of downloading it")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or (args.out / "maestro-v3.0.0.csv")
    if not csv_path.exists():
        print("Downloading metadata CSV ...")
        urllib.request.urlretrieve(CSV_URL, csv_path)

    picks = select(load_rows(csv_path), args.split, args.n, args.min_seconds, args.max_seconds, args.seed)
    if len(picks) < args.n:
        print(f"[warn] only {len(picks)} pieces match the filters")
    print(f"\nSelected {len(picks)} '{args.split}' pieces:")
    for i, r in enumerate(picks, 1):
        print(f"  {i:02d}. {r['canonical_composer']} - {r['canonical_title'][:55]}  ({float(r['duration']):.0f}s)")
    if args.dry_run:
        return

    import librosa
    import soundfile as sf
    from remotezip import RemoteZip

    manifest = []
    print("\nOpening remote archive (reads only its directory first) ...")
    with RemoteZip(ZIP_URL) as z:
        names = z.namelist()
        for i, r in enumerate(picks, 1):
            stem = f"{i:02d}_{slug(r['canonical_composer'].split()[-1], 14)}_{slug(r['canonical_title'])}"
            wav_out, mid_out = args.out / f"{stem}.wav", args.out / f"{stem}.midi"
            manifest.append({"stem": stem, "composer": r["canonical_composer"], "title": r["canonical_title"],
                             "split": r["split"], "year": r["year"], "duration_sec": r["duration"],
                             "audio_filename": r["audio_filename"]})
            if wav_out.exists() and mid_out.exists():
                print(f"[{i}/{len(picks)}] {stem}: already downloaded")
                continue
            print(f"[{i}/{len(picks)}] {stem}: downloading ...")
            tmp = Path(tempfile.mkdtemp())
            try:
                mid_src = z.extract(find_member(names, r["midi_filename"]), path=tmp)
                aud_src = z.extract(find_member(names, r["audio_filename"]), path=tmp)
                shutil.copy(mid_src, mid_out)
                y, _ = librosa.load(aud_src, sr=SAMPLE_RATE, mono=True)
                sf.write(wav_out, y, SAMPLE_RATE)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    print(f"\nDone. {len(manifest)} pieces in {args.out}/ (manifest.csv lists composer/title for your report).")


if __name__ == "__main__":
    main()

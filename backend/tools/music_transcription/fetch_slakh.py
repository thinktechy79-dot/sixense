"""Fetch a small Slakh sample for threshold tuning.

BabySlakh is the official 20-track, 16 kHz subset. Its archive is downloaded
once per run, but only the selected tracks are written to the output folder.
The archive is removed after extraction.

Usage (from backend/tools/music_transcription):

    python fetch_slakh.py --n 5 --out slakh_tune --seed 0
    python tune.py --data-dir slakh_tune --max-clips 5

The output contains matching <track>.wav and <track>.mid files for tune.py.
BabySlakh does not define official train/validation/test splits; use it for
development and keep a separate set of tracks for final evaluation.
"""

import argparse
import hashlib
import io
import os
import random
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

import pretty_midi

ARCHIVE_URL = "https://zenodo.org/records/4603870/files/babyslakh_16k.tar.gz?download=1"
ARCHIVE_MD5 = "311096dc2bde7d61c97e930edbfc7f78"
TRACK_IDS = [f"Track{i:05d}" for i in range(1, 21)]
AUDIO_NAMES = {"mix.wav", "mix_16k.wav", "mix.flac"}


def download_archive(destination: Path) -> None:
    request = urllib.request.Request(
        ARCHIVE_URL,
        headers={"User-Agent": "SIXENSE music transcription dataset fetcher"},
    )
    digest = hashlib.md5()
    started = time.monotonic()
    downloaded = 0

    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0"))
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded / total
                print(f"\rDownloading BabySlakh: {pct:5.1f}% ({downloaded / 1e9:.2f}/{total / 1e9:.2f} GB)", end="")
            else:
                print(f"\rDownloading BabySlakh: {downloaded / 1e9:.2f} GB", end="")

    print(f"\nDownloaded {downloaded / 1e9:.2f} GB in {time.monotonic() - started:.0f}s")
    if digest.hexdigest() != ARCHIVE_MD5:
        destination.unlink(missing_ok=True)
        raise ValueError("BabySlakh archive checksum mismatch; the partial download was removed.")


def archive_cache_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    cache_root = (
        Path(local_app_data) if local_app_data
        else Path.home() / ".cache"
    )
    return cache_root / "SIXENSE" / "music_transcription" / "slakh" / "babyslakh_16k.tar.gz"


def ensure_cached_archive() -> Path:
    archive_path = archive_cache_path()
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if archive_path.exists():
        digest = hashlib.md5()
        with archive_path.open("rb") as cached:
            while chunk := cached.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() == ARCHIVE_MD5:
            print(f"Reusing cached BabySlakh archive: {archive_path}")
            return archive_path
        print("Cached archive failed its checksum; downloading a clean copy.")
        archive_path.unlink()

    download_archive(archive_path)
    print(f"Cached BabySlakh archive at: {archive_path}")
    return archive_path


def track_id_for(member_name: str):
    for part in PurePosixPath(member_name).parts:
        if re.fullmatch(r"Track\d{5}", part):
            return part
    return None


def read_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    stream = tar.extractfile(member)
    if stream is None:
        raise ValueError(f"Could not read archive member: {member.name}")
    with stream:
        return stream.read()


def save_track(tar: tarfile.TarFile, members, track_id: str, output_dir: Path) -> None:
    audio_member = None
    midi_members = []
    full_midi_member = None

    for member in members:
        if not member.isfile() or track_id_for(member.name) != track_id:
            continue
        parts = [p.lower() for p in PurePosixPath(member.name).parts]
        filename = parts[-1]
        if filename in AUDIO_NAMES:
            audio_member = member
        elif filename == "all_src.mid":
            full_midi_member = member
        elif "midi" in parts[:-1] and filename.endswith((".mid", ".midi")):
            midi_members.append(member)

    if audio_member is None:
        raise ValueError(f"No mixed audio file found for {track_id} in BabySlakh.")
    audio_suffix = PurePosixPath(audio_member.name).suffix.lower()
    audio_path = output_dir / f"{track_id}{audio_suffix}"
    audio_path.write_bytes(read_member(tar, audio_member))

    midi_path = output_dir / f"{track_id}.mid"
    if midi_members:
        merged = pretty_midi.PrettyMIDI()
        for member in sorted(midi_members, key=lambda item: item.name):
            source = pretty_midi.PrettyMIDI(io.BytesIO(read_member(tar, member)))
            merged.instruments.extend(source.instruments)
        merged.write(str(midi_path))
    elif full_midi_member is not None:
        print(f"[warn] {track_id}: per-instrument MIDI files missing; using all_src.mid")
        midi_path.write_bytes(read_member(tar, full_midi_member))
    else:
        audio_path.unlink(missing_ok=True)
        raise ValueError(f"No reference MIDI found for {track_id} in BabySlakh.")

    print(f"Saved {track_id}: {audio_path.name} + {midi_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Fetch a small BabySlakh audio/MIDI sample.")
    parser.add_argument("--n", type=int, default=5, help="number of tracks to save (1-20)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "slakh_tune")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not 1 <= args.n <= len(TRACK_IDS):
        sys.exit("--n must be between 1 and 20")

    selected = sorted(random.Random(args.seed).sample(TRACK_IDS, args.n))
    print(f"Selected {len(selected)} BabySlakh tracks with seed {args.seed}:")
    print("  " + ", ".join(selected))
    print("BabySlakh is a 20-track sample without official split labels.")
    print("The archive must be downloaded in full; only selected tracks are kept.")

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        archive_path = ensure_cached_archive()
        with tarfile.open(archive_path, mode="r:gz") as tar:
            members = tar.getmembers()
            available = {track_id_for(member.name) for member in members}
            missing = [track_id for track_id in selected if track_id not in available]
            if missing:
                raise ValueError(f"Selected tracks are missing from the archive: {missing}")
            for track_id in selected:
                save_track(tar, members, track_id, args.out)
    except Exception as exc:
        sys.exit(f"Slakh fetch failed: {exc}")

    print(f"\nDone. {len(selected)} pairs saved to {args.out}.")
    print(f"Tune with: python tune.py --data-dir \"{args.out}\" --max-clips {len(selected)}")


if __name__ == "__main__":
    main()

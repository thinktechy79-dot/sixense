"""Fetch the pretrained PANNs checkpoint used by street_sounds and baby_audio, and verify its MD5.

    cd backend
    python -m tools.audio_events.download_weights                    # Cnn14_16k from Zenodo (~340 MB)
    python -m tools.audio_events.download_weights --from-dir <folder>  # copy files you already have
    python -m tools.audio_events.download_weights --only Cnn14_8k    # also needed to re-run the baby training experiment

Files land in tools/audio_events/weights/ (git-ignored). Both tools serve Cnn14_16k. The street tool's trained
heads are small .npz files in tools/street_sounds/weights/ and are committed with the code.
Weights: Kong et al., PANNs (Zenodo 3987831), CC BY 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from .panns import CHECKPOINT_FILES, CHECKPOINT_MD5, CHECKPOINT_URLS
from .pipeline import WEIGHTS_DIR


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, from_dir: Path | None) -> None:
    dest = WEIGHTS_DIR / CHECKPOINT_FILES[name]
    want = CHECKPOINT_MD5[name]
    if dest.is_file() and md5_of(dest) == want:
        print(f"{name}: already present and verified ({dest})")
        return
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if from_dir is not None:
        shutil.copyfile(from_dir / CHECKPOINT_FILES[name], tmp)
    else:
        print(f"{name}: downloading {CHECKPOINT_URLS[name]}")
        req = urllib.request.Request(CHECKPOINT_URLS[name], headers={"User-Agent": "sixense-download-weights"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
    got = md5_of(tmp)
    if got != want:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: MD5 mismatch (expected {want}, got {got})")
    tmp.replace(dest)
    print(f"{name}: verified -> {dest}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-dir", type=Path, help="copy the .pth files from this folder instead of downloading")
    ap.add_argument("--only", nargs="*", choices=list(CHECKPOINT_FILES), default=["Cnn14_16k"])  # the served network
    args = ap.parse_args()
    for name in args.only:
        fetch(name, args.from_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

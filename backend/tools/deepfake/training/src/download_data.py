"""Step 1 - download the datasets and check that the files are intact.

    python download_data.py                        # everything
    python download_data.py --only asvspoof2019_la # one dataset

Files go to <project>/data/ (outside the repo, never committed); set SIXENSE_DATA to use another folder.
An interrupted download continues where it stopped.

Datasets and licences
    asvspoof2019_la  ASVspoof 2019 Logical Access, 7.1 GB, ODC-BY 1.0      (University of Edinburgh, doi.org/10.7488/ds/2555)
    in_the_wild      In-the-Wild, 7.6 GB, CC BY-SA 4.0                     (huggingface.co/datasets/mueller91/In-The-Wild)
    fake_or_real     Fake-or-Real, "for-norm" version (balanced)           (bil.eecs.yorku.ca/datasets)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[6]
CHUNK = 1 << 20

SOURCES = {
    "asvspoof2019_la": {
        "url": "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content",
        "file": "LA.zip",
        "md5": "30c98f11d8b2bc21f2c257bfd78bb5c5",  # published by the University of Edinburgh and Zenodo
    },
    "in_the_wild": {
        "url": "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip",
        "file": "release_in_the_wild.zip",
        "md5": None,  # none published; the zip's own CRC checks catch a damaged file during extraction
    },
    "fake_or_real": {
        "url": "https://bil.eecs.yorku.ca/share/for-norm.tar.gz",
        "file": "for-norm.tar.gz",
        "md5": None,
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url: str, out: Path, tries: int = 10) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "dataset-downloader"} | ({"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if have and r.status != 206:  # the server ignored our "continue from here": start again
                    have = 0
                total = have + int(r.headers["Content-Length"])
                done, last = have, time.time()
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 60:
                            log(f"{out.name}: {100 * done / total:.0f}% of {total / 1e9:.1f} GB")
                            last = time.time()
            if part.stat().st_size == total:
                part.replace(out)
                return
            log(f"{out.name}: connection closed early, continuing")
        except Exception as exc:
            log(f"{out.name}: attempt {attempt}/{tries} failed ({exc})")
        time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {url}")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(8 * CHUNK):
            h.update(block)
    return h.hexdigest()


def extract(archive: Path, dest: Path) -> None:
    """Unpack, refusing any archive entry that would land outside `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        root = dest.resolve()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not (dest / info.filename).resolve().is_relative_to(root):
                    raise RuntimeError(f"unsafe path in archive: {info.filename}")
            z.extractall(dest)
    else:
        with tarfile.open(archive, "r:gz") as t:
            t.extractall(dest, filter="data")


def fetch(name: str, root: Path, keep: bool) -> None:
    src, dest = SOURCES[name], root / "raw" / name
    marker = dest / ".complete"
    if marker.exists():
        return log(f"{name}: already there")
    archive = root / "downloads" / src["file"]
    if not archive.exists():
        log(f"{name}: downloading")
        download(src["url"], archive)
    if src["md5"] and md5_of(archive) != src["md5"]:
        archive.unlink()
        raise RuntimeError(f"{name}: checksum does not match; the file was deleted, run the script again")
    log(f"{name}: {'checksum OK, ' if src['md5'] else ''}extracting")
    extract(archive, dest)
    marker.write_text(src["url"], encoding="utf-8")
    if not keep:
        archive.unlink()
    log(f"{name}: done")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()
    root = Path(os.environ.get("SIXENSE_DATA") or PROJECT / "data")
    log(f"data folder: {root}, {shutil.disk_usage(root).free / 1e9:.0f} GB free")
    failed = []
    for name in args.only:
        try:
            fetch(name, root, args.keep_archives)
        except Exception as exc:
            log(f"{name}: FAILED ({exc})")
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

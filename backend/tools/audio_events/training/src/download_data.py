"""Download and extract the public datasets and pretrained checkpoints used by the
SIXENSE audio-event tools (street_sounds, baby_audio).

Standard library only, so it can run before the virtual environment exists:

    py -3.12 download_data.py --data-root "<project>/data"
    py -3.12 download_data.py --data-root "<project>/data" --only esc50 donateacry

Layout written below --data-root:
    downloads/<archive>          raw downloads (resumable, kept so re-runs are cheap)
    raw/<dataset>/...            extracted data (a .complete marker is written when done)
    raw/panns/<checkpoint>.pth   PANNs checkpoints + AudioSet label list

Licenses (check before redistributing anything):
    UrbanSound8K   CC BY-NC 4.0          (Zenodo 1203745)
    ESC-50         CC BY-NC              (github.com/karolpiczak/ESC-50)
    Donate-a-Cry   ODbL 1.0 / DbCL 1.0   (github.com/gveres/donateacry-corpus)
    LibriSpeech    CC BY 4.0             (openslr.org/12)
    PANNs weights  CC BY 4.0             (Zenodo 3987831), code MIT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

USER_AGENT = "sixense-audio-events-downloader/1.0"
CHUNK = 1 << 20  # 1 MiB

SOURCES: dict[str, dict] = {
    "urbansound8k": {
        "url": "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1",
        "file": "UrbanSound8K.tar.gz",
        "zenodo": ("1203745", "UrbanSound8K.tar.gz"),
        "kind": "tar",
        "dest": "raw/urbansound8k",
    },
    "esc50": {
        "url": "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
        "file": "ESC-50-master.zip",
        "kind": "zip",
        "dest": "raw/esc50",
    },
    "donateacry": {
        "url": "https://github.com/gveres/donateacry-corpus/archive/refs/heads/master.zip",
        "file": "donateacry-corpus-master.zip",
        "kind": "zip",
        "dest": "raw/donateacry",
        # Only the cleaned 457-clip WAV set is needed (raw uploads are .3gp/.caf).
        "members_prefix": "donateacry-corpus-master/donateacry_corpus_cleaned_and_updated_data/",
    },
    "librispeech_dev_clean": {
        "url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "file": "dev-clean.tar.gz",
        "md5_list": "https://www.openslr.org/resources/12/md5sum.txt",
        "kind": "tar",
        "dest": "raw/librispeech",
    },
    "panns_cnn14_16k": {
        "url": "https://zenodo.org/records/3987831/files/Cnn14_16k_mAP%3D0.438.pth?download=1",
        "file": "Cnn14_16k_mAP=0.438.pth",
        "zenodo": ("3987831", "Cnn14_16k_mAP=0.438.pth"),
        "kind": "file",
        "dest": "raw/panns",
    },
    "panns_cnn14_8k": {
        "url": "https://zenodo.org/records/3987831/files/Cnn14_8k_mAP%3D0.416.pth?download=1",
        "file": "Cnn14_8k_mAP=0.416.pth",
        "zenodo": ("3987831", "Cnn14_8k_mAP=0.416.pth"),
        "kind": "file",
        "dest": "raw/panns",
    },
    "audioset_labels": {
        "url": "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv",
        "file": "class_labels_indices.csv",
        "kind": "file",
        "dest": "raw/panns",
    },
}

# Largest first so the long download starts immediately.
DEFAULT_ORDER = [
    "urbansound8k",
    "esc50",
    "donateacry",
    "audioset_labels",
    "panns_cnn14_16k",
    "panns_cnn14_8k",
    "librispeech_dev_clean",
]

_print_lock = threading.Lock()


def log(name: str, msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {name:<22} {msg}", flush=True)


def _request(url: str, headers: dict | None = None) -> urllib.request.Request:
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, headers=h)


def expected_md5(name: str, spec: dict) -> str | None:
    """Look up the published MD5 (Zenodo API or openslr md5sum.txt); None if unavailable."""
    try:
        if "zenodo" in spec:
            record, key = spec["zenodo"]
            with urllib.request.urlopen(_request(f"https://zenodo.org/api/records/{record}"), timeout=60) as r:
                meta = json.load(r)
            for f in meta.get("files", []):
                if f.get("key") == key and str(f.get("checksum", "")).startswith("md5:"):
                    return f["checksum"].split(":", 1)[1]
        if "md5_list" in spec:
            with urllib.request.urlopen(_request(spec["md5_list"]), timeout=60) as r:
                for line in r.read().decode("utf-8", "replace").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == spec["file"]:
                        return parts[0]
    except Exception as exc:  # checksum is a bonus, never a blocker
        log(name, f"could not fetch checksum ({exc}); continuing without it")
    return None


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, url: str, out: Path, retries: int = 8) -> None:
    """Resumable download with retries (HTTP Range)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(_request(url, headers), timeout=120) as r:
                status = getattr(r, "status", 200)
                if have and status != 206:  # server ignored Range -> restart
                    have = 0
                total = r.headers.get("Content-Length")
                total = (int(total) + have) if total else None
                mode = "ab" if have and status == 206 else "wb"
                done, last_report, t0 = have, time.time(), time.time()
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last_report > 30:
                            rate = (done - have) / max(1e-6, time.time() - t0) / 1e6
                            pct = f"{100 * done / total:5.1f}%" if total else "   ?  "
                            log(name, f"{pct} {done / 1e6:8.1f} MB  ({rate:5.1f} MB/s)")
                            last_report = time.time()
            if total is not None and part.stat().st_size < total:
                raise IOError(f"incomplete: {part.stat().st_size} of {total} bytes")
            part.replace(out)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # range not satisfiable -> already complete
                part.replace(out)
                return
            log(name, f"attempt {attempt}/{retries} failed: HTTP {exc.code}")
        except Exception as exc:
            log(name, f"attempt {attempt}/{retries} failed: {exc}")
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"{name}: download failed after {retries} attempts")


def _safe_target(base: Path, member: str) -> Path:
    target = (base / member).resolve()
    if not str(target).startswith(str(base.resolve())):
        raise RuntimeError(f"blocked path traversal in archive member: {member}")
    return target


def extract(name: str, spec: dict, archive: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    if spec["kind"] == "tar":
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() or m.isdir()]
            for m in members:
                _safe_target(dest, m.name)
            tf.extractall(dest, members=members, filter="data")
            n = sum(1 for m in members if m.isfile())
    elif spec["kind"] == "zip":
        prefix = spec.get("members_prefix")
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if prefix and not info.filename.startswith(prefix):
                    continue
                target = _safe_target(dest, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
                n += 1
    return n


def fetch(name: str, data_root: Path, keep_archives: bool) -> str:
    spec = SOURCES[name]
    dest = data_root / spec["dest"]
    marker = dest / f".complete_{name}"
    if marker.exists():
        log(name, "already done, skipping")
        return f"{name}: already present"

    archive = data_root / "downloads" / spec["file"]
    if not archive.exists():
        log(name, f"downloading {spec['url']}")
        download(name, spec["url"], archive)
    size_mb = archive.stat().st_size / 1e6
    log(name, f"downloaded {size_mb:.1f} MB")

    want = expected_md5(name, spec)
    if want:
        got = md5_of(archive)
        if got != want:
            archive.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: MD5 mismatch (expected {want}, got {got}); deleted, re-run to retry")
        log(name, "MD5 verified")

    if spec["kind"] == "file":
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, dest / spec["file"])
        n = 1
    else:
        log(name, f"extracting to {dest}")
        n = extract(name, spec, archive, dest)
        if not keep_archives:
            archive.unlink(missing_ok=True)
    marker.write_text(json.dumps({"source": spec["url"], "files": n, "md5": want, "time": time.ctime()}, indent=2))
    log(name, f"done ({n} files)")
    return f"{name}: {n} files"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--only", nargs="*", choices=list(SOURCES), help="subset of sources (default: all)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-archives", action="store_true", help="keep .tar.gz/.zip after extraction")
    args = ap.parse_args()

    names = [n for n in DEFAULT_ORDER if not args.only or n in args.only]
    data_root = args.data_root.resolve()
    log("main", f"data root: {data_root}; sources: {', '.join(names)}")
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, n, data_root, args.keep_archives): n for n in names}
        for fut in as_completed(futures):
            try:
                log("main", f"OK  {fut.result()}")
            except Exception as exc:
                failures.append(futures[fut])
                log("main", f"FAILED {futures[fut]}: {exc}")
    log("main", "all done" if not failures else f"finished with failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

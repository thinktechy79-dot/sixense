"""Fetch pinned, verifiable files. Nothing is downloaded by the API."""

import argparse
import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from .ser.transfer import CONFIG_SHA, SHA

DATA = {
    "ravdess": (
        "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1",
        "5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657",
    ),
    "cremad": (
        "https://www.kaggle.com/api/v1/datasets/download/ejlok1/cremad",
        "86091616af4b388b306b0c68c38c95023e9064aa4a704768663f368e7b87ca87",
    ),
    "tess": (
        "https://www.kaggle.com/api/v1/datasets/download/ejlok1/toronto-emotional-speech-set-tess",
        "0ee5f2dfd8de7f3ce6d79a30d3ff17cd3b1f4ba77e9af270e76feaa1eb00bd0b",
    ),
}


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(path, url, sha):
    if path.is_file():
        if digest(path) != sha:
            raise ValueError(
                f"Checksum mismatch for {path}. Move this file aside and retry."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "file"
        with urlopen(url, timeout=180) as r, part.open("wb") as dst:
            shutil.copyfileobj(r, dst)
        if digest(part) != sha:
            raise ValueError(
                f"Unexpected download for {path}. Check source version or consent requirements."
            )
        part.replace(path)


def assemble_checkpoint(root):
    """Restore and verify the trained checkpoint from the three repository files."""
    target = root / "wav2vec2" / "tail.safetensors"
    expected = "3cf528510f83a5f033bf3bb750022d73cc8307b42a57596f64b83c4918910d6e"
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Checksum mismatch for {target}. Move it aside and retry.")
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        joined = Path(tmp) / target.name
        with joined.open("wb") as dst:
            for i in range(1, 4):
                with target.with_name(f"{target.name}.part{i}").open("rb") as src:
                    shutil.copyfileobj(src, dst)
        if digest(joined) != expected:
            raise ValueError("Incorrect trained checkpoint. Check all three parts.")
        joined.replace(target)


def setup(base, workspace=None):
    for name, sha in [("config.json", CONFIG_SHA), ("pytorch_model.bin", SHA)]:
        download(
            base / name,
            "https://huggingface.co/facebook/wav2vec2-base/resolve/main/" + name,
            sha,
        )
    if workspace is not None:
        for name, (url, sha) in DATA.items():
            file = workspace / (name + ".zip")
            download(file, url, sha)
            folder = workspace / "data" / name
            if (
                folder.is_dir()
                and (folder / ".source").is_file()
                and (folder / ".source").read_text() == sha
            ):
                continue
            if folder.exists():
                raise FileExistsError(
                    f"Use an empty workspace to avoid overwriting {folder}"
                )
            folder.parent.mkdir(parents=True, exist_ok=True)
            with (
                zipfile.ZipFile(file) as z,
                tempfile.TemporaryDirectory(dir=folder.parent) as tmp,
            ):
                tmp = Path(tmp)
                if any(
                    not (tmp / n).resolve().is_relative_to(tmp.resolve())
                    for n in z.namelist()
                ):
                    raise ValueError("Invalid archive entry")
                dest = tmp / name
                z.extractall(dest)
                (dest / ".source").write_text(sha)
                dest.rename(folder)
    print("Verified Wav2Vec 2.0 base", base)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--training",
        type=Path,
        help="New training workspace. Includes the three datasets.",
    )
    p.add_argument("--base", type=Path, help="Optional custom base location")
    a = p.parse_args()
    base = a.base or (
        a.training / "pretrained"
        if a.training
        else Path(
            os.getenv("SIXENSE_SER_BASE")
            or Path(__file__).parent / "artifacts/wav2vec2/base"
        )
    )
    if not a.training:
        assemble_checkpoint(Path(__file__).parent / "artifacts")
    setup(base, a.training)

"""Download the two pretrained networks the deepfake tool needs (once per computer).

    cd backend
    python -m tools.deepfake.download_weights

1. XLS-R 300M (1.3 GB) judges the voice. It is stored in the normal Hugging Face folder of your user account.
   Licence: Apache-2.0 (facebook/wav2vec2-xls-r-300m).
2. PANNs Cnn14_16k (340 MB) checks that someone is speaking. street_sounds and baby_audio use the same file, so it is
   skipped when you already have it. Licence: CC BY 4.0.

The part we trained (tools/deepfake/weights/*.npz, a few MB) is already in the repository.
"""
from __future__ import annotations

import os

from tools.audio_events.download_weights import fetch

from .model import BACKBONE, BACKBONE_REVISION


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    folder = snapshot_download(BACKBONE, revision=BACKBONE_REVISION,
                               allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"])
    print(f"{BACKBONE}: ready ({folder})")
    fetch("Cnn14_16k", None)


if __name__ == "__main__":
    main()

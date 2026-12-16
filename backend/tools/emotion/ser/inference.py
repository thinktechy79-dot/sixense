"""Independent inference adapter. No repository-specific imports required."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import LABELS, MAX_SECONDS, SR
from .audio import mel, mfcc, prepare, wav_normalize


class SERPredictor:
    def __init__(self, artifacts="artifacts", model=None):
        self.root = Path(artifacts)
        selection = json.loads((self.root / "selection.json").read_text())
        self.kind = model or selection["selected_model"]
        if tuple(selection["labels"]) != LABELS:
            raise ValueError("Artifact label mismatch")
        import hashlib
        import os

        files = {
            "svm": "model.joblib",
            "cnn": "weights.pt",
            "wav2vec2": "tail.safetensors",
        }
        if self.kind not in files:
            raise ValueError("Unknown model")
        folder = self.root / self.kind
        weights = folder / files[self.kind]
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != selection.get(
                "sha256", {}
            ).get(f"{self.kind}/{weights.name}"):
                raise ValueError("Model checksum mismatch")
        if self.kind == "svm":
            import joblib

            self.model = joblib.load(weights)  # Only load trusted local artifacts.
            if not np.array_equal(self.model.classes_, np.arange(len(LABELS))):
                raise ValueError("SVM class order does not match the artifact labels")
        elif self.kind == "cnn":
            import torch

            from .models import MelCNN

            self.model = MelCNN()
            self.model.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
            self.model.eval()
        else:
            from safetensors.torch import load_file

            from .transfer import Prefix, Tail, base_model

            base = base_model(os.environ.get("SIXENSE_SER_BASE") or folder / "base")
            self.model = Tail(base)
            self.model.load_state_dict(load_file(str(weights)))
            self.model.eval()
            self.prefix = Prefix(base).eval()

    def predict(self, audio, sample_rate=SR):
        t = time.perf_counter()
        y, n = prepare(audio, sample_rate)
        if self.kind == "svm":
            p = self.model.predict_proba(mfcc(y, n)[None, :])[0]
        else:
            import torch

            with torch.inference_mode():
                if self.kind == "cnn":
                    x = torch.from_numpy(mel(y))[None, :]
                else:
                    from .transfer import bucket

                    wave = torch.from_numpy(wav_normalize(y, n)[: bucket(n)])[None, :]
                    x = self.prefix(wave, torch.tensor([n]))
                p = self.model(x).softmax(1)[0].numpy()
        p = np.asarray(p, dtype=np.float64)
        if (
            p.shape != (len(LABELS),)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.isclose(p.sum(), 1.0, atol=1e-5)
        ):
            raise ValueError("Invalid model score distribution")
        p = p / p.sum()
        top = int(np.argmax(p))
        conf = float(p[top])
        warnings = [
            "Estimate of vocal emotional expression, not a psychological assessment. Scores are not externally calibrated."
        ]
        if conf < 0.50:
            warnings.append("Low model score (heuristic threshold, not calibrated).")
        if n < SR:
            warnings.append(
                "Less than one second of audio analyzed; estimate may be unreliable."
            )
        if len(audio) > MAX_SECONDS * sample_rate:
            warnings.append("Only the central four seconds were analyzed.")
        return {
            "label": LABELS[top],
            "confidence": conf,
            "scores": {k: float(v) for k, v in zip(LABELS, p)},
            "details": {
                "model": self.kind,
                "model_version": "ser-v1",
                "sample_rate": SR,
                "analyzed_seconds": n / SR,
                "latency_ms": round((time.perf_counter() - t) * 1000, 2),
            },
            "warnings": warnings,
        }

    def predict_file(self, path):
        import soundfile as sf

        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        return self.predict(audio, sr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--model", choices=["svm", "cnn", "wav2vec2"])
    a = p.parse_args()
    print(
        json.dumps(SERPredictor(a.artifacts, a.model).predict_file(a.audio), indent=2)
    )

"""Run from backend: python -m tools.emotion.test_integration.
Synthetic fixture only; no scientific metrics or weights retained.
"""

import io
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from main import TOOL_REGISTRY, app
from sklearn.svm import SVC

from .ser import LABELS
from .ser.audio import mfcc, prepare


def main():
    tool = TOOL_REGISTRY["emotion"]
    previous = tool.model_path
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "svm").mkdir()
        t = np.arange(8000, dtype=np.float32) / 16000
        waves = [
            (0.1 * np.sin(2 * np.pi * (200 + 100 * k + j * 5) * t)).astype(np.float32)
            for k in range(6)
            for j in range(6)
        ]
        x = np.stack([mfcc(*prepare(w, 16000)) for w in waves])
        y = np.repeat(np.arange(6), 6)
        joblib.dump(
            SVC(probability=True, random_state=42).fit(x, y), root / "svm/model.joblib"
        )
        import hashlib

        sha = hashlib.sha256((root / "svm/model.joblib").read_bytes()).hexdigest()
        (root / "selection.json").write_text(
            json.dumps(
                {
                    "selected_model": "svm",
                    "labels": list(LABELS),
                    "sha256": {"svm/model.joblib": sha},
                }
            )
        )
        tool.model_path = str(root)
        try:
            with TestClient(app) as client:

                def request(w):
                    buf = io.BytesIO()
                    sf.write(buf, w, 16000, format="WAV")
                    return client.post(
                        "/api/predict/emotion",
                        files={"file": ("sample.wav", buf.getvalue(), "audio/wav")},
                    )

                r = request(waves[0])
                assert r.status_code == 200, r.text
                p = r.json()
                assert p["status"] == "success" and p["tool"] == "emotion"
                assert p["primary_label"] in [x.capitalize() for x in LABELS]
                assert (
                    len(p["scores"]) == 6 and abs(sum(p["scores"].values()) - 1) < 1e-5
                )
                s = request(np.zeros(8000, dtype=np.float32)).json()
                assert s["status"] == "prototype" and not s["scores"]
                tool.model_path = str(root / "missing")
                tool.load_model()
                u = request(waves[0]).json()
                assert u["primary_label"] == "Model unavailable" and not u["scores"]
                assert client.get("/api/health").status_code == 200
        finally:
            tool.model_path = previous
            tool.model = None
    print(
        "PASS: actual FastAPI route, PredictionResult, six normalized scores, silent audio rejection, missing artifacts and health endpoint. Synthetic software fixture only."
    )


if __name__ == "__main__":
    main()

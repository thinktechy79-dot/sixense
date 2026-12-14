"""Verify the actual SIXENSE route with trained weights and held-out recordings.
Run from the current repository's backend directory. Only emotion startup is enabled
for this targeted integration check; this is not a full-dashboard regression test.
"""

import argparse
import io
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from fastapi.testclient import TestClient
from main import TOOL_REGISTRY, app

from .ser import LABELS


def main(args):
    artifacts = Path(args.artifacts).resolve()
    root = Path(args.data).resolve()
    import os

    if (
        "SIXENSE_SER_BASE" not in os.environ
        and not (artifacts / "wav2vec2/base").is_dir()
        and (artifacts.parent / "pretrained").is_dir()
    ):
        os.environ["SIXENSE_SER_BASE"] = str(artifacts.parent / "pretrained")
    status = json.loads((artifacts / "run_status.json").read_text())
    assert status["complete"], "Real training required."
    df = pd.read_csv(artifacts / "manifest.csv")
    held = df[df.split == "test"]
    assert set(held.label) == set(LABELS) and set(held.corpus) == {"ravdess", "cremad"}
    tool = TOOL_REGISTRY["emotion"]
    old = dict(TOOL_REGISTRY)
    old_path = tool.model_path
    tool.model_path = str(artifacts)
    TOOL_REGISTRY.clear()
    TOOL_REGISTRY["emotion"] = tool
    records = []
    try:
        with TestClient(app) as client:
            assert tool.model is not None, "Trained model did not load."
            assert client.get("/api/health").status_code == 200

            def request(name, data):
                return client.post(
                    "/api/predict/emotion", files={"file": (name, data, "audio/wav")}
                )

            reference = pd.read_csv(
                artifacts / status["selected_model"] / "test_predictions.csv"
            ).set_index("path")
            for (corpus, label), g in held.groupby(["corpus", "label"], sort=True):
                clip = root / g.iloc[0].path
                response = request(clip.name, clip.read_bytes())
                assert response.status_code == 200, response.text
                p = response.json()
                assert p["status"] == "success" and p["tool"] == "emotion"
                assert set(p["scores"]) == {x.capitalize() for x in LABELS}
                scores = np.array(list(p["scores"].values()))
                assert (
                    np.isfinite(scores).all()
                    and (scores >= 0).all()
                    and abs(scores.sum() - 1) < 1e-5
                )
                assert (
                    p["primary_label"] in p["scores"]
                    and abs(p["confidence"] - max(scores)) < 1e-6
                )
                assert p["details"]["model"] == status["selected_model"]
                saved = reference.loc[g.iloc[0].path]
                delta = max(
                    abs(p["scores"][k.capitalize()] - saved["p_" + k]) for k in LABELS
                )
                assert (
                    delta < 1e-4 and saved.prediction == p["primary_label"].lower()
                ), (delta, p)
                records.append(
                    {
                        "max_score_delta": float(delta),
                        "corpus": corpus,
                        "path": str(g.iloc[0].path),
                        "ground_truth": label,
                        "prediction": p["primary_label"],
                        "confidence": p["confidence"],
                        "latency_ms": p["details"]["latency_ms"],
                        "response": p,
                    }
                )
            silent = io.BytesIO()
            sf.write(silent, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
            s = request("silence.wav", silent.getvalue())
            assert (
                s.status_code == 200
                and s.json()["status"] != "success"
                and not s.json()["scores"]
            )
            assert request("empty.wav", b"").status_code == 400
            assert request("corrupt.wav", b"not an audio file").status_code == 400
    finally:
        TOOL_REGISTRY.clear()
        TOOL_REGISTRY.update(old)
        tool.model_path = old_path
        tool.model = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    report = {
        "passed": True,
        "scope": "Actual FastAPI emotion endpoint with other tool startup isolated; not whole-app/browser testing. Twelve clips are functional checks, not an accuracy estimate.",
        "checkout_head_at_test": commit,
        "platform": platform.platform(),
        "real_clips": records,
        "checks": [
            "health",
            "twelve real held-out clips",
            "six normalized scores",
            "model identity",
            "silence rejection",
            "empty rejection",
            "corrupt file rejection",
        ],
    }
    (artifacts / "api_validation.json").write_text(json.dumps(report, indent=2))
    print(
        "PASS: actual emotion route with twelve held-out real audio files; invalid-audio checks."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--artifacts", required=True)
    main(p.parse_args())

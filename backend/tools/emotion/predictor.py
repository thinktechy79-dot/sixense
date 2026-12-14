"""SIXENSE speech emotion tool — Christy Khalifé."""

import logging
import os
from pathlib import Path

import numpy as np
from core.interface import BaseAudioTool, PredictionResult

LOGGER = logging.getLogger(__name__)


class SpeechEmotionTool(BaseAudioTool):
    tool_name = "emotion"
    requires_multichannel = False

    def load_model(self) -> None:
        self.model = None
        self._load_error = None
        root = Path(
            self.model_path
            or os.environ.get("SIXENSE_SER_ARTIFACTS")
            or Path(__file__).parent / "artifacts"
        ).resolve()
        try:
            from .ser.inference import SERPredictor

            self.model = SERPredictor(root)
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("SER unavailable: %s", self._load_error)

    def _unavailable(self, label, warning):
        return PredictionResult(
            tool=self.tool_name,
            status="prototype",
            primary_label=label,
            confidence=0.0,
            scores={},
            details={
                "owner": "Christy Khalifé",
                "primary_metric": "UAR",
                "target": ">= 60% on held-out speakers",
            },
            warnings=[warning],
        )

    def predict(
        self, audio: np.ndarray, sample_rate: int, **kwargs
    ) -> PredictionResult:
        if self.model is None:
            return self._unavailable(
                "Model unavailable",
                "Trained SER artifacts are not loaded. No emotion prediction has been made.",
            )
        try:
            mono = np.asarray(audio, dtype=np.float32)
            if mono.ndim != 1:
                raise ValueError("Expected one-dimensional mono audio.")
            result = self.model.predict(mono, sample_rate)
        except ValueError as exc:
            return self._unavailable("Audio not suitable", str(exc))
        details = dict(
            result["details"],
            duration_sec=round(len(mono) / sample_rate, 3),
            owner="Christy Khalifé",
            primary_metric="UAR",
            target=">= 60% on held-out speakers",
            datasets=["RAVDESS", "CREMA-D", "TESS (training only)"],
        )
        return PredictionResult(
            tool=self.tool_name,
            status="success",
            primary_label=result["label"].capitalize(),
            confidence=result["confidence"],
            scores={k.capitalize(): v for k, v in result["scores"].items()},
            details=details,
            warnings=result["warnings"],
        )

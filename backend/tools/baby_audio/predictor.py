"""
Tool: baby_audio
Owner: Anthony Tabet
Datasets: Donate-a-Cry (cries + parent-reported reasons), LibriSpeech dev-clean (adult speech), ESC-50 and
          UrbanSound8K (other sounds); ESC-50 crying_baby is held out as a cross-source test
Model: everything runs at 8 kHz (Donate-a-Cry is 8 kHz phone audio) with PANNs CNN14_8k embeddings per 4-s window
       -> stage A: cry / adult speech / other sound (+ a loudness rule for "quiet")
       -> stage B (only on cry windows): possible reason, experimental
       Training, evaluation and the model comparison: tools/audio_events/training/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from core.interface import BaseAudioTool, PredictionResult

TOOL_DIR = Path(__file__).resolve().parent


class BabyAudioTool(BaseAudioTool):
    tool_name = "baby_audio"
    requires_multichannel = False

    def __init__(self, model_path: str | None = None):
        super().__init__(model_path)
        self.cfg = json.loads((TOOL_DIR / "config.json").read_text(encoding="utf-8"))
        self.backbone = self.detector = self.reason = None
        self.load_error: str | None = None

    def load_model(self) -> None:
        try:
            from tools.audio_events.heads import EmbeddingHead
            from tools.audio_events.pipeline import Backbone

            self.detector = EmbeddingHead(TOOL_DIR / self.cfg["detector_head"])
            self.reason = EmbeddingHead(TOOL_DIR / self.cfg["reason_head"])
            self.backbone = Backbone(self.cfg["backbone"])
            self.load_error = None
            # One full run at startup, so the first real request does not pay one-off costs
            # (lazy imports, resampler and GPU kernel set-up: about 0.9 s otherwise).
            self.predict(np.random.default_rng(0).normal(0, 0.03, 10 * 16000).astype(np.float32), 16000)
        except Exception as exc:  # keep the API running; predict() explains what is missing
            self.backbone = self.detector = self.reason = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _result(self, label: str, confidence: float, **kw) -> PredictionResult:
        return PredictionResult(tool=self.tool_name, primary_label=label, confidence=float(np.clip(confidence, 0, 1)), **kw)

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        t0 = time.perf_counter()
        if self.backbone is None and self.load_error is None:
            self.load_model()
        if self.backbone is None:
            return self._result("Model not loaded", 0.0, status="error", warnings=[
                f"The baby audio model could not be loaded ({self.load_error}).",
                "From backend/, run: python -m tools.audio_events.download_weights"])

        from tools.audio_events.audio import make_windows, rms_dbfs
        from tools.audio_events.pipeline import prepare_audio
        from tools.audio_events.postprocess import label_events, median_smooth

        cfg, sr = self.cfg, self.backbone.sample_rate
        x, warnings, info = prepare_audio(audio, sample_rate, sr, cfg["max_duration_s"])
        if len(x) == 0:
            return self._result("No audio", 0.0, status="error", warnings=["The recording is empty."])
        duration = len(x) / sr
        windows, starts = make_windows(x, sr, cfg["window_s"], cfg["hop_s"])
        quiet = np.array([rms_dbfs(w) for w in windows]) < cfg["quiet_dbfs"]
        base = {"duration_sec": info["duration_sec"], "sample_rate": sr, "level_dbfs": info["level_dbfs"],
                "windows": int(len(windows))}
        if quiet.all():
            return self._result("Quiet room", 1.0, scores={"Quiet": 1.0},
                                details={**base, "parent_alert": False, "cry_segments": [], "cry_ratio": 0.0,
                                         "decision": f"loudness rule: every window below {cfg['quiet_dbfs']:.0f} dBFS",
                                         "inference_ms": round((time.perf_counter() - t0) * 1000)},
                                warnings=warnings)

        emb, audioset = self.backbone(windows)
        p = self.detector.predict_proba(emb)
        cls = self.detector.classes
        ci, si, oi = cls.index("baby_cry"), cls.index("adult_speech"), cls.index("other_sound")
        p_cry = median_smooth(np.where(quiet, 0.0, p[:, ci]), cfg["smooth_windows"])
        thr = float(self.detector.meta["cry_threshold"])
        cry = p_cry >= thr
        segments = label_events(np.where(cry, 0, -1), p_cry, starts, cfg["window_s"], duration, ["Baby crying"])
        cry_seconds = sum(s["end_s"] - s["start_s"] for s in segments)
        loud = ~quiet
        scores = {"Baby crying": round(float(p_cry.max()), 4),
                  "Adult speech": round(float(p[loud, si].max()), 4),
                  "Other sounds": round(float(p[loud, oi].max()), 4),
                  "Quiet": round(float(quiet.mean()), 4)}

        cry_reason = None
        if cry.any():
            label, confidence = "Baby crying", float(p_cry[cry].max())
            pr = self.reason.predict_proba(emb[cry]).mean(axis=0)
            names = [cfg["reason_names"].get(c, c) for c in self.reason.classes]
            top = int(pr.argmax())
            cry_reason = {"label": names[top], "confidence": round(float(pr[top]), 3),
                          "scores": {names[i]: round(float(pr[i]), 3) for i in np.argsort(pr)[::-1]},
                          "note": cfg["reason_note"]}
            warnings.append(cfg["reason_warning"].format(label=names[top]))
        else:
            speech, other = float(p[loud, si].mean()), float(p[loud, oi].mean())
            label = "No crying - adult speech" if speech >= other else "No crying - other sounds"
            confidence = 1.0 - float(p_cry.max())

        aclip = audioset[loud].max(axis=0)
        baby_tags = [{"tag": t, "score": round(float(aclip[i]), 3)} for t, i in cfg["baby_audioset_tags"].items()
                     if aclip[i] >= cfg["baby_tag_threshold"]]
        return self._result(label, confidence, scores=scores, warnings=warnings, details={
            **base, "parent_alert": bool(cry.any()), "cry_segments": segments,
            "cry_ratio": round(min(1.0, cry_seconds / duration), 3) if duration else 0.0,
            "cry_reason": cry_reason, "other_baby_sounds": baby_tags,
            "model": "PANNs CNN14 8 kHz (AudioSet) + cry detector and cry-reason heads",
            "inference_ms": round((time.perf_counter() - t0) * 1000)})

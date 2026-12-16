"""
Tool: baby_audio (Baby Cry Detection, pretrained demo)
Owner: Anthony Tabet
Model: PANNs CNN14 (16 kHz, AudioSet-pretrained) used as is, with no training. Its "Baby cry, infant cry" output
       is read on 4-s windows every 1 s, median-smoothed over 3 windows, and compared with one threshold.
       It detects crying only; it does not say why a baby cries (the team plan limits this tool to cry detection).
Spot-check: training/src/baby_demo_spotcheck.py (cry vs. not-cry F1 on ~50 labelled sample clips, target >= 0.80).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from core.interface import BaseAudioTool, PredictionResult
from tools.audio_events.audio import input_error

TOOL_DIR = Path(__file__).resolve().parent


def cry_score(p: float, threshold: float) -> float:
    """Shows the tagger's tiny raw probabilities on a readable scale: the decision threshold maps to 0.5.

    sigmoid(logit(p) - logit(threshold)) shifts the tagger's own log-odds by a constant, so it keeps the
    ranking and the decision; it is a display score, not a calibrated probability.
    """
    p, t = np.clip([p, threshold], 1e-7, 1 - 1e-7)
    return float(1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - np.log(t / (1 - t))))))


class BabyAudioTool(BaseAudioTool):
    tool_name = "baby_audio"
    requires_multichannel = False

    def __init__(self, model_path: str | None = None):
        super().__init__(model_path)
        self.cfg = json.loads((TOOL_DIR / "config.json").read_text(encoding="utf-8"))
        self.backbone = None
        self.load_error: str | None = None

    def load_model(self) -> None:
        try:
            from tools.audio_events.pipeline import shared_backbone

            self.backbone = shared_backbone(self.cfg["backbone"])
            self.load_error = None
            # One full run at startup, so the first real request does not pay one-off costs
            # (lazy imports, resampler and GPU kernel set-up: about 0.9 s otherwise).
            self.predict(np.random.default_rng(0).normal(0, 0.03, 10 * 16000).astype(np.float32), 16000)
        except Exception as exc:  # keep the API running; predict() explains what is missing
            self.backbone = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _result(self, label: str, confidence: float, status: str = "demo", **kw) -> PredictionResult:
        return PredictionResult(tool=self.tool_name, status=status, primary_label=label,
                                confidence=float(np.clip(confidence, 0, 1)), **kw)

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        t0 = time.perf_counter()
        problem = input_error(audio, sample_rate)
        if problem:
            return self._result("Detection unavailable", 0.0, status="error", warnings=[problem])
        if self.backbone is None and self.load_error is None:
            self.load_model()
        if self.backbone is None:
            return self._result("Model not loaded", 0.0, status="error", warnings=[
                f"The baby cry model could not be loaded ({self.load_error}).",
                "From backend/, run: python -m tools.audio_events.download_weights"])

        from tools.audio_events.audio import make_windows, rms_dbfs
        from tools.audio_events.pipeline import prepare_audio, top_tags
        from tools.audio_events.postprocess import label_events, median_smooth

        cfg, sr = self.cfg, self.backbone.sample_rate
        x, warnings, info = prepare_audio(audio, sample_rate, sr, cfg["max_duration_s"])
        warnings.append(cfg["demo_warning"])
        duration = len(x) / sr
        windows, starts = make_windows(x, sr, cfg["window_s"], cfg["hop_s"])
        quiet = np.array([rms_dbfs(w) for w in windows]) < cfg["quiet_dbfs"]
        thr = float(cfg["cry_threshold"])
        base = {"duration_sec": info["duration_sec"], "sample_rate": sr, "level_dbfs": info["level_dbfs"],
                "windows": int(len(windows)), **cfg["evaluation"]}
        if quiet.all():
            return self._result("Quiet room", 1.0, scores={"Baby crying": 0.0, "No baby crying": 1.0},
                                details={**base, "parent_alert": False, "cry_segments": [], "cry_ratio": 0.0,
                                         "cry_score": 0.0, "audioset_cry_probability": 0.0, "cry_threshold": thr,
                                         "decision": f"loudness rule: every window below {cfg['quiet_dbfs']:.0f} dBFS",
                                         "inference_ms": round((time.perf_counter() - t0) * 1000)},
                                warnings=warnings)

        _, audioset = self.backbone(windows)
        p_cry = median_smooth(np.where(quiet, 0.0, audioset[:, cfg["cry_audioset_index"]]), cfg["smooth_windows"])
        cry = p_cry >= thr
        raw = float(p_cry.max())
        score = cry_score(raw, thr)  # 0.5 = the decision threshold
        segments = label_events(np.where(cry, 0, -1), np.array([cry_score(v, thr) for v in p_cry]), starts,
                                cfg["window_s"], duration, ["Baby crying"])
        cry_seconds = sum(s["end_s"] - s["start_s"] for s in segments)
        label = "Baby crying" if cry.any() else "No baby crying"
        confidence = score if cry.any() else 1.0 - score

        aclip = audioset[~quiet].max(axis=0)
        baby_tags = [{"tag": t, "score": round(float(aclip[i]), 3)} for t, i in cfg["baby_audioset_tags"].items()
                     if aclip[i] >= cfg["baby_tag_threshold"]]
        return self._result(label, confidence,
                            scores={"Baby crying": round(score, 4), "No baby crying": round(1.0 - score, 4)},
                            warnings=warnings, details={
                                **base, "parent_alert": bool(cry.any()), "cry_segments": segments,
                                "cry_ratio": round(min(1.0, cry_seconds / duration), 3) if duration else 0.0,
                                "cry_score": round(score, 4), "audioset_cry_probability": round(raw, 6),
                                "cry_threshold": thr,
                                "score_note": "cry_score is the tagger's probability rescaled so that the threshold is 0.5",
                                "other_baby_sounds": baby_tags,
                                "also_heard": top_tags(aclip, k=3, min_score=cfg["also_heard_threshold"]),
                                "model": "PANNs CNN14 16 kHz AudioSet tagger, 'Baby cry, infant cry' output (pretrained, no training)",
                                "inference_ms": round((time.perf_counter() - t0) * 1000)})

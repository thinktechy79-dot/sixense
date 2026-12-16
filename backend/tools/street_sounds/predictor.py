"""
Tool: street_sounds
Owner: Anthony Tabet
Dataset: UrbanSound8K (10 classes, official 10-fold CV); ESC-50, LibriSpeech, Donate-a-Cry and synthetic
         noise train the "is this a street sound at all?" gate
Model: PANNs CNN14 (16 kHz, AudioSet-pretrained) -> 2048-d embedding per 4-s window
       -> street gate (binary) and 10-class head, both trained on the frozen embedding
       Training, evaluation and the model comparison: tools/audio_events/training/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from core.interface import BaseAudioTool, PredictionResult
from tools.audio_events.audio import input_error

TOOL_DIR = Path(__file__).resolve().parent


class StreetSoundsTool(BaseAudioTool):
    tool_name = "street_sounds"
    requires_multichannel = False

    def __init__(self, model_path: str | None = None):
        super().__init__(model_path)
        self.cfg = json.loads((TOOL_DIR / "config.json").read_text(encoding="utf-8"))
        self.backbone = self.head = self.gate = None
        self.load_error: str | None = None

    def load_model(self) -> None:
        try:
            from tools.audio_events.heads import EmbeddingHead
            from tools.audio_events.pipeline import shared_backbone

            self.head = EmbeddingHead(TOOL_DIR / self.cfg["head"])
            self.gate = EmbeddingHead(TOOL_DIR / self.cfg["gate"])
            self.backbone = shared_backbone(self.cfg["backbone"])  # the same network as baby_audio, loaded once
            self.load_error = None
            # One full run at startup, so the first real request does not pay one-off costs
            # (lazy imports, resampler and GPU kernel set-up: about 0.9 s otherwise).
            self.predict(np.random.default_rng(0).normal(0, 0.03, 10 * 16000).astype(np.float32), 16000)
        except Exception as exc:  # keep the API running; predict() explains what is missing
            self.backbone = self.head = self.gate = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _result(self, label: str, confidence: float, **kw) -> PredictionResult:
        return PredictionResult(tool=self.tool_name, primary_label=label, confidence=float(np.clip(confidence, 0, 1)), **kw)

    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        t0 = time.perf_counter()
        problem = input_error(audio, sample_rate)
        if problem:
            return self._result("Detection unavailable", 0.0, status="error", warnings=[problem])
        if self.backbone is None and self.load_error is None:
            self.load_model()
        if self.backbone is None:
            return self._result("Model not loaded", 0.0, status="error", warnings=[
                f"The street sound model could not be loaded ({self.load_error}).",
                "From backend/, run: python -m tools.audio_events.download_weights"])

        from tools.audio_events.audio import make_windows
        from tools.audio_events.pipeline import audioset_labels, prepare_audio, top_tags
        from tools.audio_events.postprocess import label_events

        cfg, sr = self.cfg, self.backbone.sample_rate
        x, warnings, info = prepare_audio(audio, sample_rate, sr, cfg["max_duration_s"])
        duration = len(x) / sr
        base = {"duration_sec": info["duration_sec"], "sample_rate": sr, "level_dbfs": info["level_dbfs"],
                **cfg["evaluation"]}
        if info["level_dbfs"] < cfg["silence_dbfs"]:
            return self._result("Silence (no sound detected)", 1.0, details={
                **base, "safety_level": "info", "safety_alert": False, "events": [],
                "decision": f"loudness rule: average level below {cfg['silence_dbfs']:.0f} dBFS"},
                warnings=warnings + ["The recording is silent (is the microphone muted?)."])
        if info["level_dbfs"] < cfg["quiet_warning_dbfs"]:
            warnings.append(f"The recording is very quiet ({info['level_dbfs']:.0f} dBFS); distant sounds are harder to recognise.")

        windows, starts = make_windows(x, sr, cfg["window_s"], cfg["hop_s"])
        emb, audioset = self.backbone(windows)
        p = self.head.predict_proba(emb)                                   # P(class | street sound), per window
        g = self.gate.predict_proba(emb)[:, self.gate.classes.index("street")]  # P(street sound), per window
        is_street = g >= float(self.gate.meta["threshold"])
        q = g[:, None] * p                                                 # P(street sound and class)
        classes = self.head.classes
        names = [cfg["display_names"][c] for c in classes]
        level_of = {names[i]: cfg["safety_levels"][c] for i, c in enumerate(classes)}

        events = label_events(np.where(is_street, p.argmax(1), -1), q.max(1), starts, cfg["window_s"], duration, names)
        for e in events:
            e["safety_level"] = level_of[e["label"]]
        clip = q.max(axis=0)                                               # peak over windows
        if is_street.any():
            best = int(np.argmax(np.where(is_street[:, None], q, -1).max(axis=0)))
            label, confidence, safety = names[best], float(clip[best]), level_of[names[best]]
        else:
            closest = names[int(p.max(axis=0).argmax())]
            label, confidence, safety = "No known street sound", float(1 - g.max()), "info"
            warnings.append(f"This does not sound like any of the 10 street sounds the model knows (closest: {closest}).")

        aclip = audioset.max(axis=0)
        # The AudioSet alarm tags cover what UrbanSound8K lacks (it has no alarm class). Windows the trained model
        # already calls a siren, car horn or gun shot are skipped: the tagger often calls a siren "Car alarm".
        idx = cfg["alarm_audioset_indices"]
        alert_classes = [i for i, c in enumerate(classes) if cfg["safety_levels"][c] == "alert"]
        explained = is_street & np.isin(p.argmax(1), alert_classes)
        alarm_scores = np.where(explained[:, None], 0.0, audioset[:, idx]).max(axis=0)
        k = int(np.argmax(alarm_scores))
        alarm = None
        if alarm_scores[k] >= cfg["alarm_threshold"]:
            alarm = {"tag": audioset_labels()[idx[k]], "score": round(float(alarm_scores[k]), 3)}
            warnings.append(f"Possible alarm: the pretrained AudioSet tagger hears '{alarm['tag']}' ({alarm_scores[k]:.0%}). "
                            "UrbanSound8K has no alarm class, so this is not from the trained model.")
        safety_alert = safety == "alert" or any(e["safety_level"] == "alert" for e in events) or alarm is not None

        order = np.argsort(clip)[::-1]
        return self._result(label, confidence,
                            scores={names[i]: round(float(clip[i]), 4) for i in order},
                            details={**base, "analysed_sec": round(duration, 2), "windows": int(len(windows)),
                                     "street_sound_probability": round(float(g.max()), 3),
                                     "safety_level": safety, "safety_alert": bool(safety_alert), "events": events,
                                     "alarm": alarm, "also_heard": top_tags(aclip, k=3, min_score=cfg["also_heard_threshold"]),
                                     "model": "PANNs CNN14 (AudioSet) + street gate and 10-class head trained on UrbanSound8K",
                                     "inference_ms": round((time.perf_counter() - t0) * 1000)},
                            warnings=warnings)

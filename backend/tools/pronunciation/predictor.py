import os
import re
from typing import Optional
import librosa
import nltk
import numpy as np
import requests
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from g2p_en import G2p

from core.interface import BaseAudioTool, PredictionResult

ARPA_TO_IPA_CANDIDATES = {
    "AA": ["\u0251", "\u0251\u02d0", "\u0254", "\u0252", "a", "a\u02d0"],
    "AE": ["\u00e6", "\u00e6\u02d0"],
    "AH": ["\u028c", "\u0259", "\u0250"],
    "AO": ["\u0254\u02d0", "o\u02d0", "\u0254", "\u0251\u02d0", "\u0252"],
    "AW": ["a\u028a", "au", "\u0250\u0303\u028a\u0303"],
    "AY": ["a\u026a", "ai", "a\u026a\u0259", "a\u026a\u025a"],
    "B": ["b", "b\u02b0", "b\u02b2", "b\u02d0"],
    "CH": ["t\u0283", "tS", "t\u0255", "t\u0283\u02b0"],
    "D": ["d", "d\u02b0", "d\u02b2", "d\u02d0", "\u0256"],
    "DH": ["\u00f0", "d\u032a"],
    "EH": ["\u025b", "\u025b\u02d0", "e"],
    "ER": ["\u025a", "\u025d", "\u025c", "\u025c\u02d0", "r\u0329"],
    "EY": ["e\u026a", "ei", "\u025b\u026a", "e", "e\u02d0"],
    "F": ["f", "f\u02b2", "\u0278"],
    "G": ["\u0261", "g", "\u0261\u02b0", "\u0261\u02b2", "\u0261\u02d0", "\u025f"],
    "HH": ["h", "\u0127", "\u00e7"],
    "IH": ["\u026a", "\u1d7b", "\u0268", "\u026a\u02d0"],
    "IY": ["i\u02d0", "i", "y"],
    "JH": ["d\u0292", "dZ", "d\u0291"],
    "K": ["k", "kh", "k\u02b0", "k\u02b2", "k\u02d0", "c", "q"],
    "L": ["l", "\u026b", "\u026d", "l\u02d0", "l\u0329", "\u0259l"],
    "M": ["m", "m\u02b2"],
    "N": ["n", "n\u02b2", "\u0272", "\u0273", "n\u0329"],
    "NG": ["\u014b", "N", "\u0274"],
    "OW": ["o\u028a", "\u0259\u028a", "ou", "o", "o\u02d0", "\u0275"],
    "OY": ["\u0254\u026a", "o\u026a", "\u0254\u0268"],
    "P": ["p", "ph", "p\u02b0", "p\u02b2", "p\u02d0"],
    "R": ["\u0279", "r", "\u027b", "\u027d", "\u0281"],
    "S": ["s", "s\u032a", "s\u02b2", "s.", "\u0282"],
    "SH": ["\u0283", "S", "\u0255", "\u0282"],
    "T": ["t", "th", "t\u02b0", "t\u02b2", "t\u02d0", "t\u032a", "\u027e", "\u0288"],
    "TH": ["\u03b8", "t\u032a"],
    "UH": ["\u028a", "\u028a\u02d0"],
    "UW": ["u\u02d0", "u", "\u0289", "\u026f"],
    "V": ["v", "v\u02b2", "\u028b", "\u03b2"],
    "W": ["w"],
    "Y": ["j"],
    "Z": ["z", "z\u02b2"],
    "ZH": ["\u0292", "\u0291", "\u0290"],
}

IPA_TO_ARPA_PRIMARY = {}
for _arpa, _ipa_list in ARPA_TO_IPA_CANDIDATES.items():
    for _idx, _ipa in enumerate(_ipa_list):
        if _idx == 0 or _ipa not in IPA_TO_ARPA_PRIMARY:
            IPA_TO_ARPA_PRIMARY[_ipa] = _arpa

ARTICULATORY_FALLBACK = {
    "TH": "Place the tip of your tongue lightly between your upper and lower teeth and blow air gently without using your voice.",
    "DH": "Place the tip of your tongue lightly between your teeth and vibrate your vocal cords (like in 'this').",
    "R": "Curl the tip of your tongue slightly back without touching the roof of your mouth and round your lips slightly.",
    "L": "Press the tip of your tongue firmly against the ridge right behind your upper front teeth.",
    "V": "Rest your top front teeth gently on your lower lip and vibrate your vocal cords.",
    "W": "Round both lips tightly into a small circle without letting your teeth touch your lip.",
    "SH": "Pull your tongue slightly back toward the palate, round your lips, and push air steadily.",
    "CH": "Start with your tongue pressed behind your upper teeth like 'T', then release into a 'SH' sound.",
    "JH": "Start with your tongue pressed behind your upper teeth like 'D', then release into a voiced 'ZH' sound.",
    "NG": "Raise the back of your tongue to touch the soft palate at the back of your mouth.",
    "AE": "Open your mouth wide and spread your lips slightly, keeping your tongue low and forward.",
    "IH": "Relax your tongue and lips for a short, quick vowel—don't stretch it into a long 'ee'.",
    "IY": "Spread your lips slightly as if smiling and raise your tongue high toward the front of your mouth.",
}


def _normalize_arpabet(phonemes: list[str]) -> list[str]:
    out = []
    for p in phonemes:
        base = re.sub(r"[0-9*]", "", p.strip().upper())
        if base and base.isalpha():
            if base == "AX":
                base = "AH"
            out.append(base)
    return out


def _phoneme_gop_score(
    log_probs: np.ndarray, start: int, end: int, valid_ids: np.ndarray
) -> float:
    aligned = log_probs[start : end + 1, valid_ids]
    if aligned.size == 0:
        return 0.0
    frame_probabilities = np.exp(aligned).sum(axis=1)
    return float(np.clip(frame_probabilities.mean(), 0.0, 1.0))


class PronunciationCoachTool(BaseAudioTool):
    """SIXENSE Tool 7: Pretrained Wav2Vec2 Phoneme Detector + Constrained LLM Coaching Tips."""

    tool_name: str = "pronunciation"
    requires_multichannel: bool = False

    def __init__(self, model_path: Optional[str] = None):
        super().__init__(model_path)
        self.model_id = model_path or "facebook/wav2vec2-lv-60-espeak-cv-ft"
        self.error_threshold = 0.45
        self.g2p = None
        self.processor = None
        self.model = None
        self.vocab = {}
        self.id_to_token = {}
        self.blank_id = 0
        self.non_blank_ids = np.array([], dtype=np.int64)
        self.arpa_to_ids = {}

    def load_model(self) -> None:
        """Load pretrained Wav2Vec2 phoneme model and G2P converter once at startup."""
        if self.model is not None:
            return

        packages = (
            "averaged_perceptron_tagger_eng",
            "averaged_perceptron_tagger",
            "cmudict",
        )
        for package in packages:
            try:
                nltk.data.find(
                    f"taggers/{package}" if "tagger" in package else f"corpora/{package}"
                )
            except LookupError:
                nltk.download(package, quiet=True)

        self.g2p = G2p()
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id)
        self.model.eval()

        self.vocab = self.processor.tokenizer.get_vocab()
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.blank_id = self.processor.tokenizer.pad_token_id or 0
        self.non_blank_ids = np.array(
            [idx for tok, idx in self.vocab.items() if idx != self.blank_id and not tok.startswith("<") and tok != "|"],
            dtype=np.int64,
        )

        self.arpa_to_ids = {}
        for arpa, ipa_list in ARPA_TO_IPA_CANDIDATES.items():
            ids = [self.vocab[ipa] for ipa in ipa_list if ipa in self.vocab]
            self.arpa_to_ids[arpa] = np.array(ids if ids else self.non_blank_ids, dtype=np.int64)

    def _ctc_viterbi_align(self, log_probs: np.ndarray, expected: list[str]) -> list[tuple[int, int]]:
        T = log_probs.shape[0]
        N = len(expected)
        S = 2 * N + 1

        emit = np.full((T, S), -1e9, dtype=np.float32)
        emit[:, 0::2] = log_probs[:, self.blank_id : self.blank_id + 1]
        for i, ph in enumerate(expected):
            valid_ids = self.arpa_to_ids.get(ph, self.non_blank_ids)
            emit[:, 2 * i + 1] = log_probs[:, valid_ids].max(axis=1)

        dp = np.full((T, S), -1e9, dtype=np.float32)
        back = np.zeros((T, S), dtype=np.int32)
        dp[0, 0] = emit[0, 0]
        if S > 1:
            dp[0, 1] = emit[0, 1]

        for t in range(1, T):
            for s in range(S):
                best_prev = s
                best_val = dp[t - 1, s]
                if s > 0 and dp[t - 1, s - 1] > best_val:
                    best_val = dp[t - 1, s - 1]
                    best_prev = s - 1
                if s >= 3 and (s % 2 == 1) and expected[(s - 1) // 2] != expected[(s - 3) // 2]:
                    if dp[t - 1, s - 2] > best_val:
                        best_val = dp[t - 1, s - 2]
                        best_prev = s - 2
                dp[t, s] = best_val + emit[t, s]
                back[t, s] = best_prev

        end_state = S - 1 if (S < 2 or dp[T - 1, S - 1] >= dp[T - 1, S - 2]) else S - 2
        path = np.zeros(T, dtype=np.int32)
        path[T - 1] = end_state
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]

        spans = []
        for i in range(N):
            frames = np.where(path == 2 * i + 1)[0]
            if len(frames) > 0:
                spans.append((int(frames[0]), int(frames[-1])))
            else:
                center = min(T - 1, int((i + 0.5) * T / max(N, 1)))
                spans.append((center, center))
        return spans

    def _generate_tips(self, target_text: str, errors: list[dict]) -> list[str]:
        if not errors:
            return ["Clear pronunciation! No phoneme errors detected."]

        error_lines = []
        for err in errors[:5]:
            if err["type"] == "substitution":
                error_lines.append(f"- Replaced expected /{err['expected']}/ with /{err['predicted']}/")
            else:
                error_lines.append(f"- Weak or omitted expected sound /{err['expected']}/")

        api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = (
            "https://api.groq.com/openai/v1/chat/completions"
            if os.getenv("GROQ_API_KEY")
            else "https://api.openai.com/v1/chat/completions"
        )
        model_name = "llama-3.1-8b-instant" if os.getenv("GROQ_API_KEY") else "gpt-4o-mini"

        if api_key:
            prompt = (
                f'Target phrase: "{target_text}"\n'
                f"Detected phoneme errors (ARPAbet):\n" + "\n".join(error_lines) + "\n\n"
                "Write one short, practical articulatory tip per listed error explaining which sound "
                "was mispronounced and how to position the tongue or lips. "
                "Do NOT invent or mention any errors outside the list above."
            )
            try:
                resp = requests.post(
                    base_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": "You are a concise English pronunciation coach."},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.3,
                        "max_tokens": 220,
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return [line.lstrip("-• ").strip() for line in text.splitlines() if line.strip()]
            except Exception:
                pass

        tips = []
        for err in errors[:5]:
            target_ph = err["expected"]
            how_to = ARTICULATORY_FALLBACK.get(
                target_ph,
                f"Focus on articulating the /{target_ph}/ sound clearly and check tongue/lip placement.",
            )
            if err["type"] == "substitution":
                tips.append(f"/{err['expected']}/ -> /{err['predicted']}/: {how_to}")
            else:
                tips.append(f"Missed /{err['expected']}/: {how_to}")
        return tips

    def predict(self, audio: np.ndarray, sample_rate: int = 16000, **kwargs) -> PredictionResult:
        """Run pronunciation assessment on 16 kHz mono audio against reference_text."""
        if self.model is None:
            self.load_model()

        target_text = ""
        for key in ("reference_text", "target_text", "text", "phrase", "prompt"):
            val = kwargs.get(key)
            if isinstance(val, str) and val.strip():
                target_text = val.strip()
                break

        warnings = ["Pretrained demo (zero-shot Wav2Vec2 phoneme model; not fine-tuned on accented speech)."]

        if not target_text:
            warnings.insert(0, "Reference text is missing. Please enter the English phrase you read.")
            return PredictionResult(
                tool=self.tool_name,
                status="warning",
                primary_label="Target Text Required",
                confidence=0.0,
                scores={},
                details={
                    "mode": "pretrained_demo",
                    "model": self.model_id,
                    "tips": ["Enter the phrase you are practicing in the reference text box and submit again."],
                },
                warnings=warnings,
            )

        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=0 if wav.shape[0] < wav.shape[-1] else -1)
        if sample_rate != 16000 and len(wav) > 0:
            wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=16000)

        expected = _normalize_arpabet(self.g2p(target_text))
        if not expected or len(wav) == 0:
            warnings.insert(0, "Could not extract valid phonemes or audio samples.")
            return PredictionResult(
                tool=self.tool_name,
                status="warning",
                primary_label="Invalid Input",
                confidence=0.0,
                scores={},
                details={"mode": "pretrained_demo", "model": self.model_id, "target_text": target_text},
                warnings=warnings,
            )

        inputs = self.processor(wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(inputs.input_values).logits[0]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        pred_ids = np.argmax(log_probs, axis=-1)
        raw_ipa = self.processor.batch_decode(pred_ids[None, :])[0]

        spans = self._ctc_viterbi_align(log_probs, expected)

        alignment = []
        phoneme_scores = {}
        for idx, (ph, (t0, t1)) in enumerate(zip(expected, spans)):
            valid_ids = self.arpa_to_ids.get(ph, self.non_blank_ids)

            gop_score = round(_phoneme_gop_score(log_probs, t0, t1, valid_ids), 3)
            phoneme_scores[f"{idx + 1}. {ph}"] = gop_score

            if gop_score >= self.error_threshold:
                alignment.append({"type": "correct", "expected": ph, "predicted": ph, "score": gop_score})
            else:
                aligned = log_probs[t0 : t1 + 1, self.non_blank_ids]
                non_blank_probabilities = np.exp(aligned)
                mean_non_blank_probabilities = non_blank_probabilities.mean(axis=0)
                max_nb_prob = float(mean_non_blank_probabilities.max(initial=0.0))
                if max_nb_prob < 0.15:
                    alignment.append({"type": "deletion", "expected": ph, "predicted": None, "score": gop_score})
                else:
                    col_idx = int(np.argmax(mean_non_blank_probabilities))
                    best_tok = self.id_to_token.get(int(self.non_blank_ids[col_idx]), "")
                    heard_arpa = IPA_TO_ARPA_PRIMARY.get(best_tok, ph)
                    op_type = "substitution" if heard_arpa != ph else "deletion"
                    alignment.append({
                        "type": op_type,
                        "expected": ph,
                        "predicted": heard_arpa if op_type == "substitution" else None,
                        "score": gop_score,
                    })

        errors = [item for item in alignment if item["type"] != "correct"]
        tips = self._generate_tips(target_text, errors)
        clear_ratio = round(float(np.clip((len(expected) - len(errors)) / len(expected), 0.0, 1.0)), 3)

        if len(errors) == 0:
            label = "Clear Pronunciation (0 Errors)"
        elif len(errors) == 1:
            label = "1 Pronunciation Error Detected"
        else:
            label = f"{len(errors)} Pronunciation Errors Detected"

        return PredictionResult(
            tool=self.tool_name,
            status="success",
            primary_label=label,
            confidence=clear_ratio,
            scores=phoneme_scores,
            details={
                "mode": "pretrained_demo",
                "model": self.model_id,
                "target_text": target_text,
                "expected_phonemes": expected,
                "predicted_ipa": raw_ipa,
                "error_count": len(errors),
                "phoneme_breakdown": alignment,
                "errors": errors,
                "tips": tips,
            },
            warnings=warnings,
        )
"""
ser_agent.py

Speech Emotion Recognition -- kept as its OWN standalone module, not
merged into acoustic_agent.py. This is the "sudden speech-behaviour
change" signal flagged as experimental back when this was first
scoped: acoustic_agent.py's analyze_speech_change() already measures
energy-level jumps honestly ("pitch and speaking-rate change are not
analysed"); this module adds the pitch/prosody-aware piece that was
missing, via a pretrained wav2vec2 SER classifier.

HONEST LIMITATION, stated once here rather than buried: every publicly
available SER checkpoint is trained on ACTED emotion datasets in
ENGLISH (RAVDESS / IEMOCAP / CREMA-D / TESS), not real distress calls,
and not Hindi/Hinglish. Paralinguistic features (pitch, energy, tempo)
transfer somewhat cross-lingually since the model isn't reading words --
but this has NOT been validated against this project's actual call
audio. Treat every score from this module as "Model Evidence", not a
validated distress signal, until checked against real recordings.

Usage (standalone, matches acoustic_agent.py's own __main__ convention):
    pip install transformers torch librosa
    python ser_agent.py path/to/recording.wav
"""

import os
import time
import warnings

import numpy as np

from aeci_status import ok, error, unavailable, not_applicable

DEFAULT_MODEL = "superb/wav2vec2-base-superb-er"
# Labels this specific checkpoint's classifier head was trained on --
# never invent labels beyond what the model actually outputs.
TARGET_SR = 16000


class SERAgent:
    def __init__(self, model_name=DEFAULT_MODEL, device="cpu"):
        self.model_name = model_name
        self.device = device
        self._pipe = None
        self._load_error = None

    def _load(self):
        if self._pipe is not None or self._load_error is not None:
            return
        try:
            from transformers import pipeline
            self._pipe = pipeline(
                "audio-classification", model=self.model_name,
                device=-1 if self.device == "cpu" else 0,
            )
        except Exception as e:  # noqa: BLE001
            self._load_error = str(e)

    def availability(self):
        self._load()
        if self._load_error:
            return unavailable(f"SER model failed to load: {self._load_error}")
        return ok({"model": self.model_name})

    def _classify(self, wav_segment, sr):
        """Returns a {label: score} dict from the pipeline's raw output --
        real softmax scores from the model, every label name exactly as
        the checkpoint's own classifier head reports it."""
        import soundfile as sf
        import tempfile
        # transformers' audio-classification pipeline wants a file path
        # or array+sampling_rate dict depending on version; file path is
        # the most version-stable route.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            sf.write(tmp_path, wav_segment, sr)
            raw = self._pipe(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return {r["label"]: round(float(r["score"]), 4) for r in raw}

    def analyze(self, wav16: np.ndarray, sr: int = TARGET_SR, speech_spans=None) -> dict:
        """wav16: mono float32 array at `sr`. speech_spans (optional):
        VAD segments from acoustic_agent's analyze_silence, used only to
        restrict analysis to actual speech if provided -- SER on silence
        is meaningless."""
        t0 = time.time()
        self._load()
        if self._load_error:
            return unavailable(f"SER model failed to load: {self._load_error}")

        if speech_spans:
            mask = np.zeros(len(wav16), bool)
            for s, e in speech_spans:
                mask[int(s * sr):int(e * sr)] = True
            speech = wav16[mask]
        else:
            speech = wav16

        if len(speech) < sr * 0.5:
            return not_applicable("Too little speech (<0.5s) for SER.")

        try:
            whole_scores = self._classify(speech, sr)
        except Exception as e:  # noqa: BLE001
            return error(e)

        top_label = max(whole_scores, key=whole_scores.get)

        # First-half vs second-half comparison -- the actual "sudden
        # change" signal. A genuine behaviour shift mid-call (calm ->
        # distressed) should show up as a different top emotion between
        # the two halves; this is NOT claiming to detect stress, only
        # reporting whether the model's own top label differs.
        change = None
        if len(speech) >= sr * 2.0:
            mid = len(speech) // 2
            try:
                first_scores = self._classify(speech[:mid], sr)
                second_scores = self._classify(speech[mid:], sr)
                first_top = max(first_scores, key=first_scores.get)
                second_top = max(second_scores, key=second_scores.get)
                change = {
                    "first_half_top": first_top,
                    "second_half_top": second_top,
                    "changed": first_top != second_top,
                    "first_half_scores": first_scores,
                    "second_half_scores": second_scores,
                }
            except Exception as e:  # noqa: BLE001
                change = {"error": str(e)}

        return ok({
            "model": self.model_name,
            "whole_clip_scores": whole_scores,
            "top_label": top_label,
            "top_score": whole_scores[top_label],
            "behaviour_change": change,
            "elapsed_s": round(time.time() - t0, 2),
            "note": ("EXPERIMENTAL -- trained on acted English emotion datasets, "
                     "NOT validated on Hindi/Hinglish or real distress calls. "
                     "Treat as Model Evidence, not a distress verdict."),
        })


if __name__ == "__main__":
    import argparse
    import json
    import soundfile as sf

    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser(description="Standalone SER test")
    p.add_argument("wav_path")
    p.add_argument("--model", default=DEFAULT_MODEL)
    a = p.parse_args()

    agent = SERAgent(model_name=a.model)
    print(json.dumps(agent.availability(), indent=2, default=str))

    data, sr = sf.read(a.wav_path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        from scipy.signal import resample_poly
        from fractions import Fraction
        frac = Fraction(TARGET_SR, sr).limit_denominator(1000)
        data = resample_poly(data, frac.numerator, frac.denominator).astype(np.float32)
        sr = TARGET_SR

    print(json.dumps(agent.analyze(data, sr=sr), indent=2, ensure_ascii=False, default=str))

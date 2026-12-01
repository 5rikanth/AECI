"""
ser_agent.py

Speech Emotion Recognition (SER) for AECI -- a SEPARATE, OPTIONAL evidence
source. It is deliberately not merged into acoustic_agent.py and it is NOT
wired into the Composite Risk Confidence Score (CRCS) or into fusion.

    caller audio (16 kHz mono)
        |
    speech-only audio  (VAD spans from acoustic_agent when available)
        |
    split at the midpoint of the SPEECH (first half / second half)
        |
    pretrained speech-emotion classifier, CPU, ~4 s chunks
        |
    emotion distribution (softmax, length-weighted mean over chunks)
        |
    top emotion  +  first-half vs second-half  +  "did the top label change?"

WHAT THIS IS NOT
----------------
Public SER checkpoints are trained on ACTED emotion corpora, mostly English
(IEMOCAP / RAVDESS / CREMA-D ...). The default checkpoint below has FOUR
classes (neutral, happy, angry, sad) and CANNOT output "fear" or "panic" at
all. Nothing here has been validated on Hindi/Hinglish emergency calls.
The output is experimental model evidence -- it is not a validated distress,
psychological, medical or emergency-severity detector, and the pipeline does
not treat it as one.

Scores are the classifier's own softmax shares. They are NOT calibrated
probabilities, so this module reports them as "model scores" and sets
`confidence` to None on purpose rather than inventing one.

Design rules (from the AECI requirements)
-----------------------------------------
* CPU by default (the 6 GB GPU is already used by Qwen2.5 + LoRA).
* Lazy: nothing is imported or loaded until analyze()/availability() runs.
* Never fatal: every failure comes back as a status dict (aeci_status.py);
  the caller (aeci_pipeline) keeps going.
* Little / no speech -> status "not_applicable", never a made-up emotion.
* Deterministic: eval mode, no sampling, fixed chunking -> repeatable.

Configuration (environment variables, all optional)
---------------------------------------------------
  AECI_SER_MODEL    Hugging Face model id OR a local folder holding a
                    wav2vec2-style audio-classification checkpoint
                    (default: superb/wav2vec2-base-superb-er)
  AECI_SER_DEVICE   "cpu" (default) or "cuda" / "cuda:0"
  AECI_SER_OFFLINE  "1" = never touch the network (model must be cached
                    or a local folder)

Standalone use:
    python ser_agent.py path/to/recording.wav
(test_ser.py is the fuller test / report tool.)
"""

import gc
import math
import os
import threading
import time
import warnings

import numpy as np

from aeci_status import ok, error, unavailable, not_applicable

# ---------------------------------------------------------------------------
# Settings (engineering starting points -- none of these are learned values)
# ---------------------------------------------------------------------------
DEFAULT_MODEL = os.environ.get("AECI_SER_MODEL", "superb/wav2vec2-base-superb-er")
DEFAULT_DEVICE = os.environ.get("AECI_SER_DEVICE", "cpu")
OFFLINE = os.environ.get("AECI_SER_OFFLINE", "0") == "1"

TARGET_SR = 16000
WINDOW_S = 4.0                 # longest chunk fed to the model in one pass
SPAN_PAD_S = 0.15              # padding added around each VAD speech span
MIN_SPEECH_S = 0.5             # below this: not_applicable
MIN_SPEECH_FOR_HALVES_S = 3.0  # below this: overall emotion only, no half comparison
MAX_ANALYSED_SPEECH_S = 180.0  # safety cap on CPU time for very long calls
SILENT_SPEECH_DBFS = -60.0     # "speech" quieter than this is treated as no signal
RELIABLE_MARGIN = 0.15         # top-1 minus top-2 score needed to call a half "clear"

WARNING_TEXT = ("Experimental SER; not clinically validated. Trained on acted, mostly English emotion data and "
                "not validated on Hindi/Hinglish or real emergency calls. Not a distress, medical, psychological "
                "or severity detector.")

# Only these exact abbreviations are expanded (the IEMOCAP-style heads). Any
# other label is passed through exactly as the checkpoint reports it.
_ABBREV = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad", "fea": "fear", "dis": "disgust",
           "sur": "surprise", "cal": "calm"}


def _display_label(raw):
    s = str(raw).strip()
    return _ABBREV.get(s.lower(), s.lower())


def _rms_dbfs(x):
    if x is None or len(x) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return 20.0 * math.log10(rms) if rms > 1e-9 else -120.0


def _resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    from fractions import Fraction
    from scipy.signal import resample_poly
    frac = Fraction(sr_out, sr_in).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)


def speech_only(wav, sr, spans, pad_s=SPAN_PAD_S):
    """Concatenate the speech regions (VAD spans padded by pad_s, overlaps merged)."""
    n = len(wav)
    padded = sorted((max(0.0, s - pad_s), min(n / sr, e + pad_s)) for s, e in spans)
    merged = []
    for s, e in padded:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    parts = [wav[int(s * sr):int(e * sr)] for s, e in merged if e > s]
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def split_chunks(x, sr, window_s=WINDOW_S):
    """Equal-length chunks, none longer than window_s and none tiny."""
    n_chunks = max(1, math.ceil(len(x) / (window_s * sr)))
    size = len(x) / n_chunks
    return [x[int(round(i * size)):int(round((i + 1) * size))] for i in range(n_chunks)]


def _top(scores):
    return max(scores, key=scores.get)


def _margin(scores):
    v = sorted(scores.values(), reverse=True)
    return round(v[0] - v[1], 4) if len(v) > 1 else round(v[0], 4)


class SERAgent:
    def __init__(self, model_name=None, device=None, window_s=WINDOW_S, offline=None):
        self.model_name = model_name or DEFAULT_MODEL
        self.device = device or DEFAULT_DEVICE
        self.window_s = window_s
        self.offline = OFFLINE if offline is None else offline
        self._model = None
        self._extractor = None
        self._labels = None            # {index: display label}
        self._raw_labels = None        # {display label: raw checkpoint label}
        self._load_error = None
        self._lock = threading.Lock()  # pipeline may call from a worker thread
        self.load_seconds = None

    # ------------------------------------------------------------ loading
    def _load(self):
        """Lazy, once. A failed load is remembered (and reported) -- it is
        not retried on every call, and it never raises."""
        with self._lock:
            if self._model is not None or self._load_error is not None:
                return
            t0 = time.time()
            try:
                import torch
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
                kw = {"local_files_only": True} if self.offline else {}
                self._extractor = AutoFeatureExtractor.from_pretrained(self.model_name, **kw)
                model = AutoModelForAudioClassification.from_pretrained(self.model_name, **kw)
                id2label = dict(getattr(model.config, "id2label", {}) or {})
                if len(id2label) < 2:
                    raise RuntimeError("checkpoint has no usable emotion label head (id2label has "
                                       f"{len(id2label)} entries)")
                model.to(self.device)
                model.eval()
                self._model = model
                self._labels = {int(i): _display_label(l) for i, l in id2label.items()}
                self._raw_labels = {_display_label(l): str(l) for l in id2label.values()}
                self._torch = torch
                self.load_seconds = round(time.time() - t0, 2)
            except Exception as e:  # noqa: BLE001 -- reported, never raised
                self._model = None
                self._load_error = f"{type(e).__name__}: {e}"

    def reset(self):
        """Forget a remembered load failure (e.g. after fixing the network / path)."""
        with self._lock:
            if self._model is None:
                self._load_error = None

    def unload(self):
        with self._lock:
            self._model = None
            self._extractor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def availability(self):
        self._load()
        if self._load_error:
            return unavailable(f"SER model failed to load ({self.model_name}): {self._load_error}")
        return ok({"model": self.model_name, "device": self.device, "labels": sorted(set(self._labels.values())),
                   "load_s": self.load_seconds})

    # ---------------------------------------------------------- inference
    def _probs(self, chunk):
        """One forward pass on one chunk -> {label: softmax share}."""
        torch = self._torch
        sr_needed = int(getattr(self._extractor, "sampling_rate", TARGET_SR) or TARGET_SR)
        if sr_needed != TARGET_SR:
            chunk = _resample(chunk, TARGET_SR, sr_needed)
        inputs = self._extractor(chunk, sampling_rate=sr_needed, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return {self._labels[i]: float(p[i]) for i in range(len(p)) if i in self._labels}

    def _score(self, x, sr):
        """Length-weighted mean of chunk probabilities for a stretch of speech.
        Returns (scores, chunk_records)."""
        chunks = split_chunks(x, sr, self.window_s)
        total = float(sum(len(c) for c in chunks))
        acc, recs, pos = {}, [], 0.0
        for c in chunks:
            pr = self._probs(c)
            w = len(c) / total
            for k, v in pr.items():
                acc[k] = acc.get(k, 0.0) + w * v
            dur = len(c) / sr
            recs.append({"start_s": round(pos, 2), "end_s": round(pos + dur, 2), "top": _top(pr),
                         "scores": {k: round(v, 4) for k, v in pr.items()}})
            pos += dur
        return {k: round(v, 4) for k, v in acc.items()}, recs

    # -------------------------------------------------------------- main
    def analyze(self, wav16, sr=TARGET_SR, speech_spans=None):
        """wav16: mono float array at `sr`.
        speech_spans: VAD spans [(start_s, end_s), ...] from acoustic_agent.
          None  -> VAD result unknown: the whole clip is used, with a warning.
          []    -> VAD ran and found NO speech: not_applicable (SER on noise is meaningless).
        """
        t0 = time.time()
        warnings_out = []
        try:
            wav = np.asarray(wav16, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1 if wav.shape[0] > wav.shape[1] else 0)
            if sr != TARGET_SR:
                wav = _resample(wav, sr, TARGET_SR)
                sr = TARGET_SR
            input_s = len(wav) / sr
        except Exception as e:  # noqa: BLE001
            return error(e)

        if speech_spans is not None and len(speech_spans) == 0:
            return not_applicable("No speech detected by VAD; speech-emotion analysis skipped.",
                                  input_duration_s=round(input_s, 2), speech_available=False)

        if speech_spans is None:
            speech = wav
            vad_used = False
            warnings_out.append("No VAD speech spans supplied: the whole clip was analysed, including any "
                                "non-speech sound.")
        else:
            speech = speech_only(wav, sr, speech_spans)
            vad_used = True

        speech_s = len(speech) / sr
        if speech_s < MIN_SPEECH_S:
            return not_applicable(f"Too little speech ({speech_s:.2f}s < {MIN_SPEECH_S}s) for SER.",
                                  input_duration_s=round(input_s, 2), speech_available=False,
                                  speech_s=round(speech_s, 2))
        if _rms_dbfs(speech) < SILENT_SPEECH_DBFS:
            return not_applicable("Speech regions are effectively silent (below -60 dBFS); SER skipped.",
                                  input_duration_s=round(input_s, 2), speech_available=False)
        if speech_s > MAX_ANALYSED_SPEECH_S:
            speech = speech[:int(MAX_ANALYSED_SPEECH_S * sr)]
            warnings_out.append(f"Speech longer than {MAX_ANALYSED_SPEECH_S:.0f}s; only the first "
                                f"{MAX_ANALYSED_SPEECH_S:.0f}s of speech was analysed.")
            speech_s = len(speech) / sr

        self._load()
        if self._load_error:
            return unavailable(f"SER model failed to load ({self.model_name}): {self._load_error}")

        try:
            do_halves = speech_s >= MIN_SPEECH_FOR_HALVES_S
            if do_halves:
                mid = len(speech) // 2
                first_scores, first_recs = self._score(speech[:mid], sr)
                second_scores, second_recs = self._score(speech[mid:], sr)
                # whole-clip distribution = length-weighted mean of the two halves
                # (no second model pass; identical to averaging every chunk)
                w1 = mid / len(speech)
                whole = {k: round(w1 * first_scores.get(k, 0.0) + (1 - w1) * second_scores.get(k, 0.0), 4)
                         for k in set(first_scores) | set(second_scores)}
                # chunk times were measured per half; shift the second half onto the speech timeline
                for r in second_recs:
                    r["start_s"] = round(r["start_s"] + mid / sr, 2)
                    r["end_s"] = round(r["end_s"] + mid / sr, 2)
                chunks = first_recs + second_recs
            else:
                whole, chunks = self._score(speech, sr)
                first_scores = second_scores = None
                warnings_out.append(f"Under {MIN_SPEECH_FOR_HALVES_S:.0f}s of speech: first-half vs second-half "
                                    "comparison not attempted.")
        except Exception as e:  # noqa: BLE001
            return error(e)

        top = _top(whole)
        data = {
            "available": True,
            "model": self.model_name,
            "device": self.device,
            "model_labels": sorted(set(self._labels.values())),
            "top_emotion": top,
            "top_score": whole[top],
            "top_margin": _margin(whole),
            "emotion_scores": dict(sorted(whole.items(), key=lambda kv: -kv[1])),
            # Softmax shares are not calibrated probabilities -> no confidence is invented.
            "confidence": None,
            "confidence_note": "The classifier's softmax shares are uncalibrated model scores; no calibrated "
                               "confidence is available, so none is reported.",
            "first_half_top_emotion": None,
            "second_half_top_emotion": None,
            "first_half_scores": None,
            "second_half_scores": None,
            "emotion_changed": None,
            "change_reliable": None,
            "change_note": None,
            "input_duration_s": round(input_s, 2),
            "speech_s_analysed": round(speech_s, 2),
            "speech_available": True,
            "vad_used": vad_used,
            "n_chunks": len(chunks),
            "chunks": chunks,
            "elapsed_s": None,
            "warnings": warnings_out,
            "warning": WARNING_TEXT,
        }
        if not any("fear" in l or "panic" in l or "scared" in l for l in data["model_labels"]):
            data["label_limitation"] = ("This checkpoint has no fear/panic/distress class "
                                        f"(labels: {', '.join(data['model_labels'])}); it cannot report them.")
        if do_halves:
            ft, st = _top(first_scores), _top(second_scores)
            reliable = _margin(first_scores) >= RELIABLE_MARGIN and _margin(second_scores) >= RELIABLE_MARGIN
            data.update({
                "first_half_top_emotion": ft,
                "second_half_top_emotion": st,
                "first_half_scores": dict(sorted(first_scores.items(), key=lambda kv: -kv[1])),
                "second_half_scores": dict(sorted(second_scores.items(), key=lambda kv: -kv[1])),
                "emotion_changed": ft != st,
                "change_reliable": reliable,
                "change_note": (None if reliable else
                                f"At least one half has a top-1/top-2 gap below {RELIABLE_MARGIN}; a changed or "
                                "unchanged label may just reflect a near tie."),
            })
        data["elapsed_s"] = round(time.time() - t0, 2)
        return ok(data)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    import soundfile as sf

    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description="Standalone SER check (see test_ser.py for the full report tool)")
    p.add_argument("wav_path")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=DEFAULT_DEVICE)
    a = p.parse_args()
    d, rate = sf.read(a.wav_path, dtype="float32", always_2d=False)
    agent = SERAgent(model_name=a.model, device=a.device)
    print(json.dumps(agent.availability(), indent=2, default=str))
    print(json.dumps(agent.analyze(d, sr=rate), indent=2, ensure_ascii=False, default=str))
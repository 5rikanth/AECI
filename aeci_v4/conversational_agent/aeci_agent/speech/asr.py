"""Speech recognition (optional). Acoustic monitoring never depends on it.

FasterWhisperASR: faster-whisper (CTranslate2) on CPU with int8 weights - no GPU memory used.
Confidence = exp(mean token log-probability) over segments, a rough indicator only; segments the model marks as
probable non-speech are dropped. NullASR is used when ASR is disabled or fails to load.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ASRResult:
    text: str
    confidence: float | None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    duration_s: float = 0.0
    latency_s: float = 0.0
    segments: list[dict] = field(default_factory=list)
    error: str | None = None


class NullASR:
    name = "none"
    available = False
    load_error: str | None = "speech recognition disabled"

    def transcribe(self, wav16: np.ndarray) -> ASRResult:
        return ASRResult("", None, error=self.load_error, duration_s=len(wav16) / 16000)


class FasterWhisperASR:
    name = "faster-whisper"

    def __init__(self, model: str = "small.en", device: str = "cpu", compute_type: str = "int8",
                 language: str = "en", min_avg_logprob: float = -1.0, max_no_speech_prob: float = 0.6,
                 initial_prompt: str | None = None, beam_size: int = 5, fallback_model: str | None = None,
                 download_root: str | None = None):
        self.model_name, self.device, self.compute_type, self.language = model, device, compute_type, language
        self.min_avg_logprob, self.max_no_speech_prob = min_avg_logprob, max_no_speech_prob
        self.initial_prompt = initial_prompt or None   # vocabulary hint (e.g. "break-in, robber, gun, ambulance")
        # 12 Nov 2026: beam search (was greedy beam_size=1) and a fallback model if the configured one cannot load
        self.beam_size = max(1, int(beam_size or 1))
        self.fallback_model = fallback_model or None
        self.download_root = download_root or None
        self._model = None
        self.load_error: str | None = None

    @property
    def available(self) -> bool:
        return self._model is not None

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            t = time.time()
            try:
                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type,
                                           download_root=self.download_root)
            except Exception as e:
                first = f"{type(e).__name__}: {e}"
                if not self.fallback_model or self.fallback_model == self.model_name:
                    self.load_error = first
                    raise
                # e.g. no internet for the first download, or not enough disk: keep speech recognition working
                log.warning("faster-whisper %s could not load (%s); using %s", self.model_name, first,
                            self.fallback_model)
                try:
                    self._model = WhisperModel(self.fallback_model, device=self.device, compute_type=self.compute_type)
                except Exception as e2:
                    self.load_error = f"{first}; fallback {self.fallback_model}: {type(e2).__name__}: {e2}"
                    raise
                self.load_error = f"{self.model_name} unavailable ({first}); using {self.fallback_model}"
                self.model_name = self.fallback_model
            log.info("faster-whisper %s loaded in %.1fs (beam %d)", self.model_name, time.time() - t, self.beam_size)
        return self._model

    def transcribe(self, wav16: np.ndarray) -> ASRResult:
        dur = len(wav16) / 16000
        try:
            m = self.load()
        except Exception as e:
            return ASRResult("", None, error=f"ASR unavailable: {e}", duration_s=dur)
        t = time.time()
        segs, _info = m.transcribe(np.asarray(wav16, dtype=np.float32), language=self.language, beam_size=self.beam_size,
                                   vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
                                   initial_prompt=self.initial_prompt)
        kept, lps, nsp = [], [], []
        for s in segs:
            if s.no_speech_prob > self.max_no_speech_prob and s.avg_logprob < -0.5:
                continue
            kept.append({"text": s.text.strip(), "avg_logprob": round(s.avg_logprob, 3),
                         "no_speech_prob": round(s.no_speech_prob, 3)})
            lps.append(s.avg_logprob)
            nsp.append(s.no_speech_prob)
        text = " ".join(k["text"] for k in kept).strip()
        avg = float(np.mean(lps)) if lps else None
        conf = math.exp(avg) if avg is not None else None
        if avg is not None and avg < self.min_avg_logprob:
            conf = min(conf, 0.3)        # forces the dialogue manager to ask the caller to repeat
        return ASRResult(text, conf, avg, float(np.max(nsp)) if nsp else None, dur, time.time() - t, kept)


def build_asr(cfg: dict):
    if not cfg.get("enabled", True) or cfg.get("engine") in (None, "none"):
        return NullASR()
    return FasterWhisperASR(cfg.get("model", "small.en"), cfg.get("device", "cpu"), cfg.get("compute_type", "int8"),
                            cfg.get("language", "en"), cfg.get("min_avg_logprob", -1.0),
                            cfg.get("max_no_speech_prob", 0.6), cfg.get("initial_prompt"),
                            cfg.get("beam_size", 5), cfg.get("fallback_model"), cfg.get("download_root"))

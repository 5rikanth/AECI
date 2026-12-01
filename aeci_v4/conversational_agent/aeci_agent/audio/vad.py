"""Voice activity detection and utterance end-pointing (Silero VAD, ONNX, CPU, 16 kHz, 32 ms frames).

`UtteranceSegmenter.push(frame16)` returns events: ("start", t) when speech begins, ("end", t, audio16) when the
caller has been silent for `end_silence_s` (end of turn), ("cut", t, audio16) when an utterance exceeds the maximum
length. A fallback energy VAD is used if Silero cannot load.
"""
from __future__ import annotations

import logging
from collections import deque

import numpy as np

log = logging.getLogger(__name__)
FRAME = 512          # samples at 16 kHz = 32 ms (Silero's required chunk)
SR = 16000


class SileroVAD:
    def __init__(self):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad(onnx=True)
        self.kind = "silero"

    def prob(self, frame16: np.ndarray) -> float:
        import torch
        return float(self.model(torch.from_numpy(np.ascontiguousarray(frame16, dtype=np.float32)), SR).item())

    def reset(self):
        self.model.reset_states()


class EnergyVAD:
    """Fallback: speech if frame energy is 12 dB above the running noise floor."""
    kind = "energy"

    def __init__(self):
        self.floor = -60.0

    def prob(self, frame16):
        db = 10 * np.log10(np.mean(frame16 ** 2) + 1e-12)
        self.floor = min(db, 0.995 * self.floor + 0.005 * db) if db > self.floor else 0.9 * self.floor + 0.1 * db
        return float(np.clip((db - self.floor - 6) / 12, 0, 1))

    def reset(self):
        pass


def make_vad():
    try:
        return SileroVAD()
    except Exception as e:  # pragma: no cover
        log.warning("Silero VAD unavailable (%s); using energy VAD", e)
        return EnergyVAD()


class UtteranceSegmenter:
    def __init__(self, vad=None, threshold=0.5, min_speech_s=0.3, end_silence_s=0.9, max_utterance_s=15.0,
                 pre_roll_s=0.3):
        self.vad = vad or make_vad()
        self.th, self.min_speech = threshold, min_speech_s
        self.end_silence, self.max_utt = end_silence_s, max_utterance_s
        self.pre = deque(maxlen=int(pre_roll_s * SR / FRAME) + 1)
        self.buf: list[np.ndarray] = []
        self.in_speech = False
        self.speech_run = 0.0
        self.silence_run = 0.0
        self.t = 0.0
        self.t_start = 0.0
        self._rem = np.zeros(0, np.float32)
        self.last_prob = 0.0

    def reset(self):
        self.buf, self.in_speech, self.speech_run, self.silence_run = [], False, 0.0, 0.0
        self.vad.reset()

    def push(self, audio16: np.ndarray) -> list[tuple]:
        out = []
        x = np.concatenate([self._rem, audio16.astype(np.float32)])
        n = len(x) // FRAME
        self._rem = x[n * FRAME:]
        for i in range(n):
            f = x[i * FRAME:(i + 1) * FRAME]
            p = self.vad.prob(f)
            self.last_prob = p
            self.t += FRAME / SR
            dt = FRAME / SR
            if not self.in_speech:
                self.pre.append(f)
                self.speech_run = self.speech_run + dt if p >= self.th else 0.0
                if self.speech_run >= self.min_speech:
                    self.in_speech = True
                    self.t_start = self.t - self.speech_run - (len(self.pre) - 1) * dt
                    self.buf = list(self.pre)
                    self.silence_run = 0.0
                    out.append(("start", self.t_start))
            else:
                self.buf.append(f)
                self.silence_run = self.silence_run + dt if p < self.th * 0.7 else 0.0
                dur = len(self.buf) * dt
                if self.silence_run >= self.end_silence or dur >= self.max_utt:
                    audio = np.concatenate(self.buf)
                    out.append(("end" if dur < self.max_utt else "cut", self.t, audio))
                    self.in_speech, self.buf, self.speech_run = False, [], 0.0
                    self.pre.clear()
        return out

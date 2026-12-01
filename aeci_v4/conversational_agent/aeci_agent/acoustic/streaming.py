"""Live acoustic monitoring on a continuous 32 kHz stream. Runs whether or not anyone is speaking.

Every `hop_s` the newest `window_s` of audio is tagged by PANNs (one window per hop, ~70 ms on CPU). Every second the
DSP cues run on the last few seconds, and events are rebuilt from the recent window-score history with the same
`events_from_probs` + `fuse` rules as file analysis. Events are kept in a persistent list (merged by cue group and
time overlap), so the dashboard and the dialogue see stable events with first-seen timestamps.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from . import dsp_cues
from .aggregator import AcousticAnalyzer, fuse, merge_events
from .events import AcousticEvent
from .panns_detector import SR, events_from_probs
from .vocal_effort import EffortBaseline


class StreamingAcousticDetector:
    def __init__(self, analyzer: AcousticAnalyzer, history_s: float = 30.0, dsp_span_s: float = 5.0):
        self.an = analyzer
        self.win = int(analyzer.window_s * SR)
        self.hop = int(analyzer.hop_s * SR)
        self.buf = np.zeros(0, np.float32)
        self.buf_t0 = 0.0                       # stream time of buf[0]
        self.keep = int(max(history_s, dsp_span_s + analyzer.window_s) * SR)
        self.dsp_span = dsp_span_s
        self.probs: deque = deque(maxlen=int(history_s / analyzer.hop_s))
        self.starts: deque = deque(maxlen=int(history_s / analyzer.hop_s))
        self.next_win_end = self.win
        self.t_total = 0.0
        self.last_rebuild = 0.0
        self.events: list[AcousticEvent] = []
        self.rejected: list[dict] = []
        self.baseline = EffortBaseline()
        self.effort_cache: dict = {}
        self.speech_score = 0.0
        self.top_labels: list[tuple[str, float]] = []
        self.level_db = -120.0
        self.lock = threading.Lock()
        self.wall_t0 = time.time()
        self.mute_spans: list[tuple[float, float]] = []    # stream-time spans of our own TTS playback
        self.model_error: str | None = None

    def mark_playback(self, t0: float, t1: float):
        self.mute_spans.append((t0, t1))
        self.mute_spans = self.mute_spans[-50:]

    def push(self, chunk32: np.ndarray) -> list[AcousticEvent]:
        """Feed audio; returns events that are NEW or changed since the previous call."""
        chunk32 = np.asarray(chunk32, dtype=np.float32)
        self.buf = np.concatenate([self.buf, chunk32])
        self.t_total += len(chunk32) / SR
        self.level_db = float(20 * np.log10(np.sqrt(np.mean(chunk32 ** 2)) + 1e-9)) if len(chunk32) else -120.0
        # PANNs windows
        abs_end = int(round(self.t_total * SR))
        while abs_end >= self.next_win_end:
            a = self.next_win_end - self.win - int(round(self.buf_t0 * SR))
            if a < 0:
                self.next_win_end += self.hop
                continue
            w = self.buf[a:a + self.win]
            try:
                p = self.an.tagger.predict(w[None, :])[0]
                self.probs.append(p)
                self.starts.append((self.next_win_end - self.win) / SR)
                idx = self.an.tagger.index
                self.speech_score = float(p[idx["Speech"]])
                self.top_labels = [(self.an.tagger.labels[i], float(p[i])) for i in np.argsort(-p)[:5]]
            except Exception as e:
                self.model_error = str(e)
            self.next_win_end += self.hop
        # trim buffer
        if len(self.buf) > self.keep:
            cut = len(self.buf) - self.keep
            self.buf = self.buf[cut:]
            self.buf_t0 += cut / SR
        if self.t_total - self.last_rebuild >= 1.0:
            self.last_rebuild = self.t_total
            return self._rebuild()
        return []

    def _rebuild(self) -> list[AcousticEvent]:
        panns_ev = []
        if self.probs:
            P = np.stack(self.probs)
            S = np.array(self.starts)
            panns_ev = events_from_probs(P, S, self.an.window_s, self.an.tagger.labels, self.an.tagger.index)
        span = int(self.dsp_span * SR)
        seg = self.buf[-span:]
        seg_t0 = self.t_total - len(seg) / SR
        dsp_ev, imps = self.an.dsp_events(seg, seg_t0)
        idx = self.an.tagger.index

        def speech_at(t0, t1):
            vals = [float(p[idx["Speech"]]) for p, s in zip(self.probs, self.starts)
                    if t0 - self.an.window_s <= s <= t1]
            return max(vals) if vals else 0.0

        fused, rejected = fuse(panns_ev, dsp_ev, imps, self.buf, self.buf_t0, self.baseline,
                               self.an.use_effort, speech_at, self.effort_cache,
                               model_available=self.model_error is None and bool(self.probs))
        fused = [e for e in fused if not self._during_playback(e)]
        with self.lock:
            before = {(e.group, round(e.t_start, 1), round(e.confidence, 2)) for e in self.events}
            for e in fused:
                e.wall_time = e.wall_time or (self.wall_t0 + e.t_start)
            self.events = merge_events(self.events + fused, gap=1.0)
            self.rejected = (self.rejected + rejected)[-50:]
            return [e for e in self.events
                    if (e.group, round(e.t_start, 1), round(e.confidence, 2)) not in before]

    def _during_playback(self, e: AcousticEvent) -> bool:
        """Drop events that lie entirely inside our own TTS playback (speaker -> mic leakage)."""
        if not self.an.cfg.get("suppress_while_speaking", True):
            return False
        return any(a - 0.2 <= e.t_start and e.t_end <= b + 1.0 for a, b in self.mute_spans)

    def snapshot(self) -> list[AcousticEvent]:
        with self.lock:
            return list(self.events)

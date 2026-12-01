"""Windowed AudioSet tagging with PANNs Cnn14 and conversion of window scores into timed cue events.

* Input must be 32 kHz mono float32 (the model's native rate).
* Each window (default 2 s, hop 0.5 s) yields 527 label probabilities; a cue group's score per window is the max over
  its labels. Events are runs of windows above the group's onset threshold, extended while above the offset
  threshold (hysteresis). Event boundaries are window-resolution estimates, not exact onsets.
"""
from __future__ import annotations

import csv
import logging
import os
import threading
import time

import numpy as np

from .events import CUE_SPECS, AcousticEvent

log = logging.getLogger(__name__)
SR = 32000


def read_labels(path: str) -> list[str]:
    with open(os.path.expanduser(path), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return [r[2] for r in rows[1:]]


class PannsTagger:
    """Lazy-loading Cnn14 wrapper. Thread-safe inference."""

    def __init__(self, checkpoint: str, labels_csv: str, device: str = "cpu", num_threads: int = 4):
        self.checkpoint = os.path.expanduser(checkpoint)
        self.labels = read_labels(labels_csv)
        self.index = {l: i for i, l in enumerate(self.labels)}
        self.device = device
        self.num_threads = num_threads
        self._model = None
        self._lock = threading.Lock()
        self.load_error: str | None = None
        missing = sorted({l for s in CUE_SPECS.values() for l in s.labels + s.confusers} - set(self.index))
        if missing:
            log.warning("labels not in AudioSet ontology (ignored): %s", missing)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        if self._model is not None:
            return self._model
        import torch
        from .cnn14 import Cnn14
        if not os.path.exists(self.checkpoint):
            self.load_error = f"PANNs checkpoint not found: {self.checkpoint}"
            raise FileNotFoundError(self.load_error)
        dev = self.device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA requested but not available; using CPU")
            dev = "cpu"
        torch.set_num_threads(self.num_threads)
        t = time.time()
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        m = Cnn14(classes_num=len(self.labels))
        res = m.load_state_dict(ck["model"], strict=False)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"Cnn14 checkpoint mismatch: {res}")
        m.eval().to(dev)
        self.device = dev
        self._model = m
        log.info("PANNs Cnn14 loaded on %s in %.1fs", dev, time.time() - t)
        return m

    def predict(self, windows: np.ndarray, batch: int = 8) -> np.ndarray:
        """windows: (n, samples) float32 at 32 kHz -> (n, 527) probabilities."""
        import torch
        m = self.load()
        out = []
        with self._lock, torch.no_grad():
            for i in range(0, len(windows), batch):
                x = torch.from_numpy(np.ascontiguousarray(windows[i:i + batch], dtype=np.float32)).to(self.device)
                out.append(m(x)[0].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)), np.float32)


def make_windows(wav: np.ndarray, sr: int, window_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Split audio into overlapping windows; short audio is zero-padded to one window. Returns (windows, start_times)."""
    win, hop = int(window_s * sr), int(hop_s * sr)
    if len(wav) <= win:
        # Short clip: Cnn14 scores of a short transient depend strongly on where it sits in the zero-padded window
        # (measured 0.08-0.32 for one gunshot). Score it at start, centre and end; the caller takes the max.
        free = win - len(wav)
        offs = sorted({0, free // 2, free})
        return np.stack([np.pad(wav, (o, free - o)) for o in offs]), np.zeros(len(offs))
    starts = list(range(0, len(wav) - win + 1, hop))
    if starts[-1] + win < len(wav):          # cover the tail
        starts.append(len(wav) - win)
    return np.stack([wav[s:s + win] for s in starts]), np.array(starts, dtype=float) / sr


def group_scores(probs: np.ndarray, index: dict[str, int]) -> dict[str, np.ndarray]:
    """Per-window score of every cue group = max over its labels. Also returns per-label columns used for evidence."""
    out = {}
    for g, spec in CUE_SPECS.items():
        cols = [index[l] for l in spec.labels if l in index]
        out[g] = probs[:, cols].max(axis=1) if cols else np.zeros(len(probs))
    return out


def _runs(scores: np.ndarray, onset: float, offset: float) -> list[tuple[int, int]]:
    """Hysteresis: a run starts where score >= onset and extends both ways while score >= offset."""
    runs, i, n = [], 0, len(scores)
    while i < n:
        if scores[i] >= onset:
            a = i
            while a > 0 and scores[a - 1] >= offset:
                a -= 1
            b = i
            while b + 1 < n and scores[b + 1] >= offset:
                b += 1
            if runs and a <= runs[-1][1]:
                runs[-1] = (runs[-1][0], b)
            else:
                runs.append((a, b))
            i = b + 1
        else:
            i += 1
    return runs


def events_from_probs(probs: np.ndarray, starts: np.ndarray, window_s: float, labels: list[str],
                      index: dict[str, int], t_offset: float = 0.0, duration_s: float | None = None
                      ) -> list[AcousticEvent]:
    gs = group_scores(probs, index)
    events = []
    for g, spec in CUE_SPECS.items():
        sc = gs[g]
        for a, b in _runs(sc, spec.onset, spec.offset):
            if b - a + 1 < spec.min_windows and len(sc) >= spec.min_windows:
                continue
            seg = probs[a:b + 1]
            peak_i = a + int(np.argmax(sc[a:b + 1]))
            lab = sorted(((l, float(seg[:, index[l]].max())) for l in spec.labels if l in index),
                         key=lambda x: -x[1])
            lab = [x for x in lab if x[1] >= spec.offset * 0.5][:4]
            conf = float(sc[a:b + 1].max())
            t0 = float(starts[a]) + t_offset
            t1 = float(starts[b] + window_s) + t_offset
            if duration_s is not None:
                t1 = min(t1, duration_s + t_offset)
            unc = []
            strongest_confuser = 0.0
            for c in spec.confusers:
                if c in index:
                    cs = float(seg[:, index[c]].max())
                    if cs >= max(0.15, 0.5 * conf):
                        unc.append(f"could also be '{c}' (score {cs:.2f})")
                    strongest_confuser = max(strongest_confuser, cs)
            if strongest_confuser > conf:
                # the model finds a known look-alike MORE likely than the cue itself -> keep, but weaker
                conf *= 0.7
                unc.insert(0, "a similar-sounding everyday sound scored higher than this cue")
            evidence = [f"PANNs {l} {s:.2f}" for l, s in lab]
            evidence.append(f"peak in window {starts[peak_i] + t_offset:.1f}-{starts[peak_i] + window_s + t_offset:.1f}s"
                            f", {b - a + 1} window(s) above threshold")
            events.append(AcousticEvent(group=g, t_start=t0, t_end=t1, confidence=conf, detector="panns",
                                        labels=lab, evidence=evidence, uncertainty=unc))
    return events

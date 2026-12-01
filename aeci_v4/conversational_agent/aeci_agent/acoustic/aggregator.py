"""Acoustic analysis: PANNs + DSP cues + vocal effort -> fused, de-duplicated AcousticEvents.

`AcousticAnalyzer.analyze(wav32)` is the offline/file path. `StreamingAcousticDetector` (streaming.py) reuses the same
fusion so live and file results are produced by identical rules.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from . import dsp_cues
from .events import COMPOSITE_CUES, AcousticEvent
from .panns_detector import SR, PannsTagger, events_from_probs, make_windows
from .vocal_effort import EffortBaseline, effort_features, effort_score

log = logging.getLogger(__name__)
# DSP-only detections that need a model event of a related group overlapping in time to count.
# siren sweep: also fires on bells/birds/cats; impulse trains: also fire on typing, footsteps, mouse clicks (ESC-50).
# tonal beeps: standalone 101 false "alarm" vs 2 true on ESC-50 (birds, frogs, crickets, water drops), 0 false when
# the model agreed. Used standalone only when the model is unavailable (degraded mode).
CORROBORATE_ONLY = {"siren": {"siren"},
                    "repeated_impacts": {"impact", "slap_hit", "gunshot", "glass_breaking", "explosion"},
                    "alarm": {"alarm", "smoke_fire_alarm"},
                    "smoke_fire_alarm": {"alarm", "smoke_fire_alarm"}}


@dataclass
class AcousticReport:
    duration_s: float
    events: list[AcousticEvent]
    rejected: list[dict] = field(default_factory=list)      # candidates rejected and why (e.g. loud speech)
    speech_windows: list[tuple[float, float]] = field(default_factory=list)   # (t, PANNs Speech score)
    top_labels: list[tuple[str, float]] = field(default_factory=list)          # strongest labels over the clip
    impulses: list[dict] = field(default_factory=list)
    model_available: bool = True
    notes: list[str] = field(default_factory=list)

    def groups(self, min_conf: float = 0.0) -> set[str]:
        return {e.group for e in self.events if e.confidence >= min_conf}

    def to_dict(self) -> dict:
        return {"duration_s": round(self.duration_s, 2), "events": [e.to_dict() for e in self.events],
                "rejected": self.rejected, "top_labels": [[l, round(s, 3)] for l, s in self.top_labels],
                "impulses": self.impulses, "model_available": self.model_available, "notes": self.notes}


def merge_events(events: list[AcousticEvent], gap: float = 0.5) -> list[AcousticEvent]:
    """Merge same-group events that overlap in time. Agreement between different detectors raises confidence."""
    out: list[AcousticEvent] = []
    for e in sorted(events, key=lambda e: (e.group, e.t_start)):
        prev = out[-1] if out and out[-1].group == e.group else None
        if prev is not None and prev.overlaps(e, gap):
            dets = set(prev.detector.split("+"))
            new = set(e.detector.split("+")) - dets
            if new:
                prev.confidence = min(0.95, 1 - (1 - prev.confidence) * (1 - e.confidence))
                prev.evidence.append(f"corroborated by {'+'.join(sorted(new))} detector")
                dets |= new
                prev.detector = "+".join(sorted(dets))
            else:
                prev.confidence = max(prev.confidence, e.confidence)
            prev.t_start, prev.t_end = min(prev.t_start, e.t_start), max(prev.t_end, e.t_end)
            have = {l for l, _ in prev.labels}
            prev.labels += [x for x in e.labels if x[0] not in have]
            prev.evidence += [x for x in e.evidence if x not in prev.evidence]
            prev.uncertainty += [x for x in e.uncertainty if x not in prev.uncertainty]
            if e.wall_time and not prev.wall_time:
                prev.wall_time = e.wall_time
        else:
            out.append(e)
    return sorted(out, key=lambda e: e.t_start)


def _slice(wav: np.ndarray, t0: float, t1: float, t_offset: float) -> np.ndarray:
    a = max(0, int((t0 - t_offset) * SR))
    b = min(len(wav), int((t1 - t_offset) * SR))
    return wav[a:b]


def fuse(panns_events: list[AcousticEvent], dsp_events: list[AcousticEvent], impulses: list[dsp_cues.Impulse],
         wav: np.ndarray, t_offset: float, baseline: EffortBaseline | None, use_effort: bool = True,
         speech_score_at=None, effort_cache: dict | None = None, model_available: bool = True
         ) -> tuple[list[AcousticEvent], list[dict]]:
    """Apply evidence rules and build composite cues. Returns (events, rejected)."""
    rejected: list[dict] = []
    kept: list[AcousticEvent] = []
    imp_t = [(p.t + t_offset, p) for p in impulses]

    for e in panns_events:
        if e.group in ("shout", "scream") and use_effort:
            key = (e.group, round(e.t_start, 1))
            if effort_cache is not None and key in effort_cache:
                feat = effort_cache[key]
            else:
                feat = effort_features(_slice(wav, e.t_start, e.t_end, t_offset))
                if effort_cache is not None:
                    effort_cache[key] = feat
            score, verdict, ev = effort_score(feat, baseline)
            e.evidence += [f"vocal effort: {verdict} ({score:.2f})"] + ev
            if e.group == "shout":
                if verdict in ("normal",) and e.confidence < 0.6:
                    rejected.append({"group": "shout", "t_start": round(e.t_start, 2), "t_end": round(e.t_end, 2),
                                     "score": round(e.confidence, 3),
                                     "reason": "voice pitch and spectral balance look like ordinary (loud) speech"})
                    if baseline is not None and feat is not None:
                        baseline.update(feat)
                    continue
                if verdict in ("raised", "scream_like"):
                    e.confidence = min(0.95, 0.6 * e.confidence + 0.4 * score + 0.1)
                elif verdict in ("unvoiced", "none"):
                    e.uncertainty.append("voice features could not be measured")
            else:  # scream
                if verdict == "scream_like":
                    e.confidence = min(0.95, 0.6 * e.confidence + 0.4 * score + 0.1)
                elif verdict == "normal" and e.confidence < 0.4:
                    e.confidence *= 0.7
                    e.uncertainty.append("voice pitch is not in the usual screaming range")
        if e.group in ("gunshot", "explosion", "impact", "glass_breaking"):
            near = [p for t, p in imp_t if e.t_start - 0.2 <= t <= e.t_end + 0.2]
            if near:
                p = max(near, key=lambda p: p.contrast_db)
                e.evidence.append(f"signal analysis: sharp onset (+{p.rise_db:.0f} dB in 10 ms, "
                                  f"{p.contrast_db:.0f} dB over background, decay {p.decay_s * 1000:.0f} ms)")
            elif e.group == "gunshot":
                e.confidence *= 0.85
                e.uncertainty.append("signal analysis found no sharp impulsive onset")
        kept.append(e)

    # DSP siren sweeps only corroborate a model siren (they also fire on bells/birds/cats - see dsp_cues).
    confirmed_dsp = []
    for d in dsp_events:
        if not model_available:
            d.uncertainty.append("sound-event model unavailable: signal analysis only")
            confirmed_dsp.append(d)
            continue
        if d.group in CORROBORATE_ONLY and not any(k.group in CORROBORATE_ONLY[d.group] and k.overlaps(d, 0.5)
                                                   for k in kept):
            rejected.append({"group": d.group, "t_start": round(d.t_start, 2), "t_end": round(d.t_end, 2),
                             "score": round(d.confidence, 3), "reason": "signal-analysis cue not confirmed by the "
                             "sound-event model"})
            continue
        confirmed_dsp.append(d)
    events = merge_events(kept + confirmed_dsp)

    # a weaker alarm label overlapping a stronger siren is usually the siren itself (PANNs co-labels sirens)
    sirens = [e for e in events if e.group == "siren"]
    for e in events:
        if e.group in ("alarm", "smoke_fire_alarm") and "dsp" not in e.detector:
            if any(sv.overlaps(e) and sv.confidence > e.confidence for sv in sirens):
                e.confidence *= 0.5
                e.uncertainty.insert(0, "overlaps a stronger siren - may be the siren itself")

    # --- composite cues (no AudioSet class exists for these) ---
    voice = [e for e in events if e.group in ("shout", "scream")]
    hits = [e for e in events if e.group in ("impact", "slap_hit", "glass_breaking", "repeated_impacts", "gunshot")]
    comps: list[AcousticEvent] = []
    for v in voice:
        for h in hits:
            if v.overlaps(h, gap=3.0):
                comps.append(AcousticEvent(
                    group="aggression", t_start=min(v.t_start, h.t_start), t_end=max(v.t_end, h.t_end),
                    confidence=min(0.9, 0.5 * (v.confidence + h.confidence) + 0.1), detector="composite",
                    evidence=[f"{v.wording} ({v.confidence:.2f}) within 3 s of {h.wording} ({h.confidence:.2f})"],
                    uncertainty=["inferred from co-occurring sounds; no model detects aggression directly"]))
    for c in [e for e in events if e.group == "crying"] + [e for e in voice if e.group == "scream"]:
        sp = speech_score_at(c.t_start, c.t_end) if speech_score_at else 0.0
        if sp >= 0.3:
            comps.append(AcousticEvent(
                group="distressed_voice", t_start=c.t_start, t_end=c.t_end,
                confidence=min(0.6, 0.5 * c.confidence + 0.2), detector="composite",
                evidence=[f"{c.wording} together with speech (speech score {sp:.2f})"],
                uncertainty=[COMPOSITE_CUES["distressed_voice"]["wording"] + " - weak cue, not validated"]))
    return merge_events(events + comps), rejected


class AcousticAnalyzer:
    def __init__(self, cfg: dict, tagger: PannsTagger | None = None):
        self.cfg = cfg
        self.window_s = float(cfg.get("window_s", 2.0))
        self.hop_s = float(cfg.get("hop_s", 0.5))
        self.use_dsp = bool(cfg.get("dsp_cues", True))
        self.use_effort = bool(cfg.get("vocal_effort", True))
        self.tagger = tagger or PannsTagger(cfg["panns_checkpoint"], cfg["labels_csv"], cfg.get("device", "cpu"))

    def dsp_events(self, wav: np.ndarray, t_offset: float = 0.0):
        if not self.use_dsp:
            return [], []
        imps = dsp_cues.detect_impulses(wav, SR)
        ev = dsp_cues.repeated_impacts(imps, t_offset=t_offset)
        ev += dsp_cues.detect_tonal_alarm(wav, SR, t_offset=t_offset)
        ev += dsp_cues.detect_siren_sweep(wav, SR, t_offset=t_offset)
        return ev, imps

    def analyze(self, wav: np.ndarray, t_offset: float = 0.0, baseline: EffortBaseline | None = None
                ) -> AcousticReport:
        wav = np.asarray(wav, dtype=np.float32)
        dur = len(wav) / SR
        notes = []
        panns_events, speech, top = [], [], []
        model_ok = True
        try:
            windows, starts = make_windows(wav, SR, self.window_s, self.hop_s)
            probs = self.tagger.predict(windows)
            idx = self.tagger.index
            panns_events = events_from_probs(probs, starts, self.window_s, self.tagger.labels, idx, t_offset, dur)
            sp_col = probs[:, idx["Speech"]]
            speech = [(float(s + t_offset), float(v)) for s, v in zip(starts, sp_col)]
            peak = probs.max(axis=0)
            top = [(self.tagger.labels[i], float(peak[i])) for i in np.argsort(-peak)[:8]]
        except Exception as e:  # model failure must not stop DSP monitoring
            model_ok = False
            notes.append(f"PANNs unavailable: {e}")
            log.exception("PANNs failed")

        def speech_at(t0, t1):
            vals = [v for t, v in speech if t0 - self.window_s <= t <= t1]
            return max(vals) if vals else 0.0

        dsp_ev, imps = self.dsp_events(wav, t_offset)
        events, rejected = fuse(panns_events, dsp_ev, imps, wav, t_offset, baseline, self.use_effort, speech_at,
                                model_available=model_ok)
        return AcousticReport(duration_s=dur, events=events, rejected=rejected, speech_windows=speech, top_labels=top,
                              impulses=[{"t": round(p.t + t_offset, 2), "contrast_db": round(p.contrast_db, 1),
                                         "decay_ms": round(p.decay_s * 1000)} for p in imps],
                              model_available=model_ok, notes=notes)

    def analyze_file(self, path: str) -> AcousticReport:
        from ..audio.io import load_audio
        return self.analyze(load_audio(path, SR))

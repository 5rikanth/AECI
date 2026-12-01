"""Vocal-effort features: separate screaming/shouting from ordinary loud speech WITHOUT using loudness.

Raised vocal effort (shouting) and screaming change the voice itself, independent of microphone gain/distance:
  * fundamental frequency rises (shouting: typically +30-60 %; screaming: often > 400-500 Hz)
  * spectral balance tilts toward high frequencies (more energy 1.5-5 kHz relative to 0-1.5 kHz)
  * screams are often rough/noisy (lower harmonicity) or very high and tonal
Loud ordinary speech recorded close to a mic is louder, but its pitch and spectral tilt stay near the speaker's baseline.

`EffortBaseline` keeps a running baseline of the caller's ordinary speech so later segments are judged relative to
that speaker. Without a baseline, conservative absolute thresholds are used. These are heuristics from the
phonetics literature (e.g. Traunmüller & Eriksson 2000; Raitio et al. 2013), not a trained classifier.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-10


@dataclass
class EffortFeatures:
    voiced_fraction: float
    f0_median: float          # Hz, voiced frames only (0 if none)
    f0_p90: float
    hf_ratio_db: float        # 10*log10(E[1.5-5 kHz] / E[100-1500 Hz])
    harmonicity: float        # mean voicing probability of voiced frames (0..1)

    def as_dict(self) -> dict:
        return {k: round(float(v), 3) for k, v in self.__dict__.items()}


def effort_features(x: np.ndarray, sr: int = 32000) -> EffortFeatures | None:
    import librosa
    if len(x) < sr * 0.3 or np.sqrt(np.mean(x ** 2)) < 1e-4:
        return None
    y = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
    f0, vflag, vprob = librosa.pyin(y, fmin=70, fmax=1100, sr=16000, frame_length=1024, hop_length=256)
    voiced = vflag & np.isfinite(f0)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    f = librosa.fft_frequencies(sr=16000, n_fft=1024)
    lo = S[(f >= 100) & (f < 1500)].sum(axis=0)
    hi = S[(f >= 1500) & (f < 5000)].sum(axis=0)
    n = min(len(voiced), S.shape[1])
    v = voiced[:n]
    if v.sum() < 3:
        return EffortFeatures(float(v.mean()) if n else 0.0, 0.0, 0.0,
                              float(10 * np.log10((hi.sum() + EPS) / (lo.sum() + EPS))), 0.0)
    hf = float(10 * np.log10((hi[:n][v].sum() + EPS) / (lo[:n][v].sum() + EPS)))
    fv = f0[:n][v]
    return EffortFeatures(voiced_fraction=float(v.mean()), f0_median=float(np.median(fv)),
                          f0_p90=float(np.percentile(fv, 90)), hf_ratio_db=hf,
                          harmonicity=float(np.nanmean(vprob[:n][v])))


@dataclass
class EffortBaseline:
    """Running baseline of the caller's ordinary speech (median of segments judged 'normal')."""
    f0: list[float] = field(default_factory=list)
    hf: list[float] = field(default_factory=list)

    def ready(self) -> bool:
        return len(self.f0) >= 2

    def update(self, feat: EffortFeatures):
        if feat and feat.f0_median > 0:
            self.f0.append(feat.f0_median)
            self.hf.append(feat.hf_ratio_db)
            self.f0, self.hf = self.f0[-20:], self.hf[-20:]

    @property
    def f0_ref(self) -> float:
        return float(np.median(self.f0))

    @property
    def hf_ref(self) -> float:
        return float(np.median(self.hf))


def effort_score(feat: EffortFeatures | None, baseline: EffortBaseline | None = None) -> tuple[float, str, list[str]]:
    """Return (score 0..1, verdict, evidence). verdict: normal | raised | scream_like | unvoiced | none."""
    if feat is None:
        return 0.0, "none", ["no usable voice signal"]
    if feat.f0_median <= 0 or feat.voiced_fraction < 0.1:
        return 0.0, "unvoiced", [f"little voiced sound (voiced fraction {feat.voiced_fraction:.2f})"]
    ev = [f"median pitch {feat.f0_median:.0f} Hz (90th pct {feat.f0_p90:.0f} Hz)",
          f"high/low frequency balance {feat.hf_ratio_db:+.1f} dB"]
    if baseline is not None and baseline.ready():
        rel_f0 = feat.f0_median / max(baseline.f0_ref, 1.0)
        rel_hf = feat.hf_ratio_db - baseline.hf_ref
        ev.append(f"vs caller baseline: pitch x{rel_f0:.2f}, balance {rel_hf:+.1f} dB")
        s = 0.55 * np.clip((rel_f0 - 1.1) / 0.5, 0, 1) + 0.45 * np.clip((rel_hf - 2.0) / 8.0, 0, 1)
    else:
        ev.append("no caller baseline yet: absolute thresholds used")
        s = 0.55 * np.clip((feat.f0_median - 260) / 200, 0, 1) + 0.45 * np.clip((feat.hf_ratio_db + 8) / 10, 0, 1)
    scream = feat.f0_median >= 450 or feat.f0_p90 >= 700
    if scream:
        s = max(s, 0.75)
        ev.append("very high pitch typical of screaming")
    verdict = "scream_like" if scream else "raised" if s >= 0.4 else "normal"
    return float(s), verdict, ev

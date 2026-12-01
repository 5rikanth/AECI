"""Model-free acoustic cue detectors (signal processing). They give independent evidence next to PANNs.

* detect_impulses     : sharp broadband onsets with fast decay (impacts, bangs, gunshot-like transients).
                        Uses CONTRAST against the local background and rise time, not absolute loudness.
* repeated_impacts    : 3+ impulses within a few seconds.
* detect_tonal_alarm  : narrowband 2-4.5 kHz tone, stable frequency, beeping on/off (smoke / fire alarm pattern).
* detect_siren_sweep  : long continuous tonal track in 400-2500 Hz whose frequency sweeps smoothly (wail / yelp).

All functions take 32 kHz mono float32 audio and return times relative to the start of the given buffer.
They cannot tell WHAT made a sound (a slammed door and a gunshot are both impulses) - the aggregator only uses them
as supporting or contradicting evidence for model labels, and for the composite "repeated impacts" cue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .events import AcousticEvent

EPS = 1e-12


@dataclass
class Impulse:
    t: float
    rise_db: float          # increase over the previous 10 ms
    contrast_db: float      # above local background (1 s median)
    flatness: float         # spectral flatness at onset (1 = noise-like/broadband, 0 = tonal)
    decay_s: float          # time to fall 10 dB below the peak
    peak_dbfs: float


def _frame_db(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.zeros(0)
    e = (x[:n * frame].reshape(n, frame) ** 2).mean(axis=1)
    return 10 * np.log10(e + EPS)


def _flatness(seg: np.ndarray, sr: int, fmin=500, fmax=8000) -> float:
    if len(seg) < 256:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2 + EPS
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    band = spec[(f >= fmin) & (f <= fmax)]
    return float(np.exp(np.mean(np.log(band))) / np.mean(band)) if len(band) else 0.0


def detect_impulses(x: np.ndarray, sr: int = 32000, min_rise_db=12.0, min_contrast_db=15.0, floor_dbfs=-50.0,
                    min_flatness=0.08, max_decay_s=0.35) -> list[Impulse]:
    frame = int(0.005 * sr)                      # 5 ms frames
    db = _frame_db(x, frame)
    if len(db) < 10:
        return []
    bg = median_filter(db, size=min(201, len(db) | 1), mode="nearest")   # ~1 s running median
    out: list[Impulse] = []
    i, refractory = 2, int(0.12 / 0.005)
    while i < len(db) - 1:
        rise = db[i] - db[i - 2]
        if rise >= min_rise_db and db[i] - bg[i] >= min_contrast_db and db[i] > floor_dbfs:
            # local peak within 15 ms
            j = i + int(np.argmax(db[i:i + 4]))
            peak = db[j]
            k = j
            while k < len(db) - 1 and db[k] > peak - 10 and (k - j) * 0.005 < 1.0:
                k += 1
            decay = (k - j) * 0.005
            s0 = i * frame
            flat = _flatness(x[s0:s0 + 1024], sr)
            if decay <= max_decay_s and flat >= min_flatness:
                out.append(Impulse(t=i * 0.005, rise_db=float(rise), contrast_db=float(db[i] - bg[i]),
                                   flatness=flat, decay_s=decay, peak_dbfs=float(peak)))
                i = j + refractory
                continue
        i += 1
    return out


def repeated_impacts(impulses: list[Impulse], window_s=5.0, min_count=3, t_offset=0.0) -> list[AcousticEvent]:
    events: list[AcousticEvent] = []
    ts = [p.t for p in impulses]
    i = 0
    while i < len(ts):
        j = i
        while j + 1 < len(ts) and ts[j + 1] - ts[i] <= window_s:
            j += 1
        n = j - i + 1
        if n >= min_count:
            grp = impulses[i:j + 1]
            conf = min(0.85, 0.3 + 0.1 * n)
            events.append(AcousticEvent(
                group="repeated_impacts", t_start=ts[i] + t_offset, t_end=ts[j] + 0.3 + t_offset, confidence=conf,
                detector="dsp",
                evidence=[f"{n} sharp impulsive sounds in {ts[j] - ts[i]:.1f}s",
                          f"median contrast {np.median([p.contrast_db for p in grp]):.0f} dB over background, "
                          f"median decay {np.median([p.decay_s for p in grp]) * 1000:.0f} ms"],
                uncertainty=["signal analysis cannot tell what caused the impacts (door, object, blows, shots)"]))
            i = j + 1
        else:
            i += 1
    return events


def _stft_peaks(x, sr, fmin, fmax, n_fft=2048, hop=512):
    import librosa
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (f >= fmin) & (f <= fmax)
    Sb, fb = S[band], f[band]
    pk = Sb.argmax(axis=0)
    p = Sb[pk, np.arange(Sb.shape[1])]
    med = np.median(Sb, axis=0) + EPS
    total = S.sum(axis=0) + EPS
    tonality = 10 * np.log10(p / med + EPS)
    share = p / total                      # fraction of the frame's energy in that single bin
    return fb[pk], tonality, share, hop / sr


def _segments(mask: np.ndarray, max_gap=0) -> list[tuple[int, int]]:
    segs, start, gap = [], None, 0
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                segs.append((start, i - gap))
                start, gap = None, 0
    if start is not None:
        segs.append((start, len(mask) - 1 - gap))
    return segs


def detect_tonal_alarm(x: np.ndarray, sr: int = 32000, t_offset=0.0, min_tonality_db=20.0) -> list[AcousticEvent]:
    freq, ton, share, dt = _stft_peaks(x, sr, 2000, 4500)
    tone = (ton >= min_tonality_db) & (share >= 0.05)
    if tone.sum() * dt < 0.4:
        return []
    f0 = float(np.median(freq[tone]))
    tone &= np.abs(freq - f0) <= 80                 # one stable frequency
    segs = [(a, b) for a, b in _segments(tone, max_gap=1) if (b - a + 1) * dt >= 0.08]
    if not segs:
        return []
    on_dur = [(b - a + 1) * dt for a, b in segs]
    total_on = sum(on_dur)
    beeping = len(segs) >= 2 and all(d <= 1.5 for d in on_dur)
    continuous = max(on_dur) >= 1.5
    if not (beeping or continuous) or total_on < 0.4:
        return []
    smoke_band = 2700 <= f0 <= 3700
    group = "smoke_fire_alarm" if (beeping and smoke_band) else "alarm"
    conf = 0.55 if group == "smoke_fire_alarm" else 0.45
    pattern = f"{len(segs)} beeps" if beeping else f"continuous tone {max(on_dur):.1f}s"
    return [AcousticEvent(
        group=group, t_start=segs[0][0] * dt + t_offset, t_end=(segs[-1][1] + 1) * dt + t_offset, confidence=conf,
        detector="dsp",
        evidence=[f"narrowband tone at {f0:.0f} Hz ({pattern}, {total_on:.1f}s on)",
                  "3-3.5 kHz beeping is typical of smoke alarms" if group == "smoke_fire_alarm"
                  else "stable electronic tone"],
        uncertainty=["other beeping devices (microwave, alarm clock, reversing beeper) produce similar tones"])]


def detect_siren_sweep(x: np.ndarray, sr: int = 32000, t_offset=0.0, min_tonality_db=15.0, min_dur_s=2.0,
                       min_range_hz=150.0, min_share=0.15, min_smooth=0.85) -> list[AcousticEvent]:
    """Corroborating evidence only: on ESC-50 the same tonal-sweep features also fire on church bells, roosters and
    cats, so the aggregator never creates a siren event from this detector alone."""
    freq, ton, share, dt = _stft_peaks(x, sr, 400, 2500)
    tonal = (ton >= min_tonality_db) & (share >= 0.02)
    out = []
    for a, b in _segments(tonal, max_gap=2):
        dur = (b - a + 1) * dt
        if dur < min_dur_s:
            continue
        raw = freq[a:b + 1]
        smooth = float(np.mean(np.abs(np.diff(raw)) <= 60)) if len(raw) > 1 else 0.0
        tr = median_filter(raw, size=5, mode="nearest")
        rng = float(np.percentile(tr, 95) - np.percentile(tr, 5))
        if smooth < min_smooth or rng < min_range_hz or float(np.median(share[a:b + 1])) < min_share:
            continue
        d = np.sign(np.diff(median_filter(tr, size=9, mode="nearest")))
        d = d[d != 0]
        reversals = int(np.sum(d[1:] != d[:-1])) if len(d) > 1 else 0
        out.append(AcousticEvent(
            group="siren", t_start=a * dt + t_offset, t_end=(b + 1) * dt + t_offset,
            confidence=0.45 if reversals >= 1 else 0.35, detector="dsp",
            evidence=[f"continuous tone sweeping {np.percentile(tr, 5):.0f}-{np.percentile(tr, 95):.0f} Hz "
                      f"for {dur:.1f}s ({reversals} direction changes)"],
            uncertainty=["sustained sweeping tones can also come from music, singing or machinery"]))
    return out

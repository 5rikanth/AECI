"""Audio loading: any wav -> float32 mono 16 kHz."""
from fractions import Fraction

import numpy as np

SR = 16000


def to_mono(x):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim > 1 else x


def resample(x, sr_in, sr_out=SR):
    if int(sr_in) == int(sr_out):
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    fr = Fraction(int(sr_out), int(sr_in)).limit_denominator(1000)
    return resample_poly(np.asarray(x, dtype=np.float64), fr.numerator, fr.denominator).astype(np.float32)


def load_16k(path):
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001  (odd encodings)
        import librosa
        data, sr = librosa.load(path, sr=None, mono=True)
    return resample(to_mono(data), sr, SR)


def write_wav(path, wav, sr=SR):
    import soundfile as sf
    sf.write(path, np.asarray(wav, dtype=np.float32), sr, subtype="PCM_16")


def windows(n, sr=SR, max_s=8.0, hop_s=None):
    """[(start, end)] covering n samples with windows of max_s (hop = max_s/2). One window if short."""
    w = int(max_s * sr)
    if n <= w:
        return [(0, n)]
    hop = int((hop_s or max_s / 2) * sr)
    out, s = [], 0
    while s + w < n:
        out.append((s, s + w))
        s += hop
    out.append((max(0, n - w), n))
    return out

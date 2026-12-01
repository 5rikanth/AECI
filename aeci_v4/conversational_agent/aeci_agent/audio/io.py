"""Audio file I/O helpers (load/resample/save)."""
from __future__ import annotations

import numpy as np
import soundfile as sf


def load_audio(path: str, sr: int) -> np.ndarray:
    """Load any soundfile/ffmpeg-readable file as mono float32 at `sr`."""
    try:
        y, file_sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        import librosa
        y, file_sr = librosa.load(path, sr=None, mono=True)
    if file_sr != sr:
        y = resample(y, file_sr, sr)
    return y.astype(np.float32)


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32)
    import soxr
    return soxr.resample(y.astype(np.float32), sr_in, sr_out).astype(np.float32)


def save_wav(path: str, y: np.ndarray, sr: int):
    sf.write(path, np.asarray(y, dtype=np.float32), sr, subtype="PCM_16")


def native_rate(path: str) -> int:
    try:
        return sf.info(path).samplerate
    except Exception:
        return 0

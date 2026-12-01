"""
Speech prosody measurements (pure functions, no model, CPU only).

Purpose: give the distress indicators something to say about a caller who IS speaking. These are descriptive measurements of
the speech-only samples of one clip. Most are independent of recording gain (pitch statistics, loudness *variation*, spectral
balance); `speech_level_db` is not and is kept only for transparency.

Nothing here is a verdict. Whether any feature is a useful distress cue is decided from data (tools/analyse_prosody.py), per
feature, by testing on speakers the thresholds were NOT tuned on. Features that do not generalise are not used.

A single clip has no speaker baseline, so every pitch figure is relative to that clip's own median (semitones), never to a
population norm, and absolute Hz values are reported but not used for decisions.
"""
import numpy as np

SR = 16000
MIN_SPEECH_S = 0.8
FMIN, FMAX = 65.0, 500.0
GATE_DB = 35.0            # frames more than this far below the clip's loudest speech frame are ignored for loudness stats

FEATURES = ("f0_median_hz", "f0_std_st", "f0_range_st", "f0_delta_st", "voiced_fraction",
            "db_std", "db_range", "speech_level_db", "hf_ratio_db", "centroid_hz", "flatness")


def _speech_only(wav, spans, sr):
    if spans is not None:                       # [] means "the VAD found no speech" -> nothing to measure, NOT the whole clip
        mask = np.zeros(len(wav), bool)
        for s, e in spans:
            mask[max(0, int(s * sr)):max(0, int(e * sr))] = True
        wav = wav[mask]
    return wav.astype(np.float32)


def prosody_features(wav16, spans=None, sr=SR):
    """-> dict of floats (see FEATURES) or None when there is too little speech / pitch could not be tracked.
    spans: [(start_s, end_s)] speech regions from the VAD; None = use the whole clip."""
    import librosa
    x = _speech_only(np.asarray(wav16, dtype=np.float32), spans, sr)
    if len(x) < MIN_SPEECH_S * sr or float(np.max(np.abs(x))) < 1e-4:      # too short, or digital silence
        return None
    # ---------------- loudness variation (gain independent) ----------------
    rms = librosa.feature.rms(y=x, frame_length=400, hop_length=160)[0]
    db = 20.0 * np.log10(rms + 1e-9)
    keep = db >= db.max() - GATE_DB
    dbk = db[keep]
    if dbk.size < 10:
        return None
    # ---------------- spectral balance ----------------
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=160)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    frame_e = S.sum(axis=0)
    sel = frame_e >= frame_e.max() * 10 ** (-GATE_DB / 10.0)
    if sel.sum() < 5:
        return None
    lo, hi = S[freqs < 2000][:, sel].sum(), S[freqs >= 2000][:, sel].sum()
    hf_ratio_db = float(10 * np.log10((hi + 1e-12) / (lo + 1e-12)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(S=np.sqrt(S[:, sel]), sr=sr)))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=np.sqrt(S[:, sel]))))
    # ---------------- pitch ----------------
    f0, voiced, _ = librosa.pyin(x, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=2048, hop_length=256)
    voiced_fraction = float(np.mean(voiced.astype(np.float32))) if voiced is not None and len(voiced) else 0.0
    v = f0[voiced] if voiced is not None and voiced.any() else np.array([])
    v = v[np.isfinite(v)]
    out = {"voiced_fraction": voiced_fraction, "db_std": float(np.std(dbk)),
           "db_range": float(np.percentile(dbk, 95) - np.percentile(dbk, 5)), "speech_level_db": float(np.mean(dbk)),
           "hf_ratio_db": hf_ratio_db, "centroid_hz": centroid, "flatness": flat,
           "f0_median_hz": None, "f0_std_st": None, "f0_range_st": None, "f0_delta_st": None}
    if v.size >= 10:
        st = 12.0 * np.log2(v / np.median(v))
        out["f0_median_hz"] = float(np.median(v))
        out["f0_std_st"] = float(np.std(st))
        out["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))
        both = np.isfinite(f0[:-1]) & np.isfinite(f0[1:]) & voiced[:-1] & voiced[1:]
        if both.sum() >= 5:
            out["f0_delta_st"] = float(np.mean(np.abs(12.0 * np.log2(f0[1:][both] / f0[:-1][both]))))
    return {k: (None if out.get(k) is None else round(float(out[k]), 4)) for k in FEATURES}

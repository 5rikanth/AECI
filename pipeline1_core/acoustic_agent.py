"""
acoustic_agent.py

Acoustic Agent: analyses the waveform (not the transcript). The concept is
unchanged from the original AECI design -- only the implementation is
reworked so each part actually works and reports honestly:

  Silence & long pauses       -> Silero VAD
  Whisper / low-volume speech -> RMS/dBFS, now measured on VAD speech
                                 regions only (active speech level)
  Sudden speech-level change  -> RMS/dBFS jumps between 1 s speech windows
                                 (energy only -- pitch/rate NOT analysed)
  Non-verbal / background     -> PANNs (AudioSet Cnn14), now TEMPORAL:
    events                       overlapping windows (default) and/or the
                                 frame-wise SED checkpoint, with
                                 timestamps, merging, and persistent-vs-
                                 episodic classification

WHY THE CLIP-LEVEL VERSION MISSED BACKGROUND EVENTS
Cnn14's clip output pools its feature map over time as (max + mean). On a
20 s call where a siren is audible for 3 s under continuous speech, the
mean term is dominated by the speech frames and the siren's sigmoid
output is pulled down -- often below the report threshold. Scoring short
(2 s) overlapping windows keeps the siren's share of each window high, so
the window(s) containing it score close to what the model gives the siren
in isolation. Every reported score is the model's own sigmoid output for
that window; nothing is rescaled.

Each sub-analysis returns a status dict (ok / unavailable / error) so the
risk scorer can tell "PANNs heard nothing" apart from "PANNs did not run".
"""

import csv
import os
import shutil
import time
import warnings

import numpy as np

import aeci_config as C
from aeci_status import ok, error, unavailable, not_applicable, run_stage
from audio_io import AudioStore, dbfs

# Label groups make the UI readable when several AudioSet labels fire on
# the same sound (e.g. "Siren", "Police car (siren)", "Emergency vehicle").
LABEL_GROUPS = {
    "siren": ["Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)", "Emergency vehicle"],
    "alarm": ["Alarm", "Fire alarm", "Smoke detector, smoke alarm", "Car alarm"],
    "glass/breaking": ["Glass", "Shatter", "Breaking", "Smash, crash"],
    "gunshot/explosion": ["Gunshot, gunfire", "Machine gun", "Explosion", "Boom"],
    "fire": ["Fire", "Crackle"],
    "impact": ["Bang", "Slam", "Thump, thud", "Slap, smack"],
    "scream/cry": ["Screaming", "Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan", "Groan"],
    "shout": ["Shout", "Yell", "Children shouting", "Battle cry"],
    "horn": ["Vehicle horn, car horn, honking", "Air horn, truck horn"],
    "crowd": ["Crowd", "Hubbub, speech noise, speech babble"],
    "dog": ["Bark"],
}
LABEL_TO_GROUP = {lab: g for g, labs in LABEL_GROUPS.items() for lab in labs}


# ---------------------------------------------------------------------------
# PANNs asset handling (no silent wget, no empty files)
# ---------------------------------------------------------------------------

def _labels_file_ok(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return sum(1 for _ in f) >= 528
    except OSError:
        return False


def ensure_panns_labels():
    """panns_inference downloads the label CSV with wget AT IMPORT TIME and,
    if offline, leaves an EMPTY file behind -> 0 classes -> confusing crash.
    We ship the official CSV (assets/) and put it in place first."""
    target = C.PANNS_LABELS_CSV
    if _labels_file_ok(target):
        return ok({"labels_csv": target, "action": "already present"})
    if not _labels_file_ok(C.PANNS_LABELS_BUNDLED):
        return unavailable(f"AudioSet label CSV missing both at {target} and bundled copy {C.PANNS_LABELS_BUNDLED}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(C.PANNS_LABELS_BUNDLED, target)
    return ok({"labels_csv": target, "action": "copied bundled CSV"})


def read_labels(path=None):
    path = path or C.PANNS_LABELS_CSV
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return [r[2] for r in rows[1:]]


def checkpoint_status(path):
    if not os.path.exists(path):
        return unavailable(f"PANNs checkpoint not found: {path}", path=path)
    size = os.path.getsize(path)
    if size < 3e8:
        return unavailable(f"PANNs checkpoint at {path} is only {size/1e6:.1f} MB (expected >300 MB) -- "
                           "a previous download was interrupted. Delete it and re-download.", path=path)
    return ok({"path": path, "size_mb": round(size / 1e6, 1)})


PANNS_DOWNLOAD_HELP = (
    "Download once (≈330 MB each) on a machine with internet access:\n"
    "  mkdir -p ~/panns_data\n"
    "  wget -O ~/panns_data/Cnn14_mAP=0.431.pth "
    "'https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1'\n"
    "  # optional, for method='sed':\n"
    "  wget -O ~/panns_data/Cnn14_DecisionLevelMax.pth "
    "'https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1'"
)


def _torch_load(path, device):
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:  # noqa: BLE001 -- official PANNs checkpoints may hold non-tensor metadata
        return torch.load(path, map_location=device, weights_only=False)


# ---------------------------------------------------------------------------
# Temporal event extraction (pure numpy -- unit-tested without the model)
# ---------------------------------------------------------------------------

def hysteresis_segments(scores, onset, offset):
    """Indices [(i, j_inclusive)] where scores rise >= onset and stay >= offset."""
    segs, start = [], None
    for i, s in enumerate(scores):
        if start is None and s >= onset:
            start = i
            # extend backwards over the offset region (event build-up)
            while start > 0 and scores[start - 1] >= offset:
                start -= 1
        elif start is not None and s < offset:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(scores) - 1))
    # backward extension can create overlaps -> merge
    merged = []
    for s, e in segs:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def merge_time_segments(segs, gap_s):
    """segs: list of dicts with start_time/end_time/score... sorted; join if gap < gap_s."""
    segs = sorted(segs, key=lambda d: d["start_time"])
    out = []
    for s in segs:
        if out and s["start_time"] - out[-1]["end_time"] <= gap_s:
            p = out[-1]
            p["end_time"] = max(p["end_time"], s["end_time"])
            if s["score"] > p["score"]:
                p["score"], p["peak_time"] = s["score"], s["peak_time"]
            p["mean_score"] = round((p["mean_score"] * p["_n"] + s["mean_score"] * s["_n"]) / (p["_n"] + s["_n"]), 3)
            p["_n"] += s["_n"]
        else:
            out.append(dict(s))
    return out


def overlap_fraction(a0, a1, spans):
    """Share of [a0,a1] covered by list of (s,e) spans."""
    if a1 <= a0:
        return 0.0
    cov = 0.0
    for s, e in spans:
        cov += max(0.0, min(a1, e) - max(a0, s))
    return min(1.0, cov / (a1 - a0))


def localise(times, seg_scores, i, mode, plateau_frac=0.8):
    """Estimate event start/end from the rows i.. of one above-threshold run.

    mode "plateau" (overlapping windows): take the rows scoring >= 80 % of
    the run's peak. If those windows share a common region (event shorter
    than a window) report their INTERSECTION; otherwise (event longer than
    a window) report their UNION. For an event [a, b] and window length W
    this recovers [a, b] to within one hop in both cases.
    mode "span" (SED frames): union of all above-threshold frames.
    """
    idx = list(range(len(seg_scores)))
    if mode == "plateau":
        peak = max(seg_scores)
        idx = [k for k in idx if seg_scores[k] >= plateau_frac * peak]
    rows = [times[i + k] for k in idx]
    starts, ends = [r[0] for r in rows], [r[1] for r in rows]
    if mode == "plateau" and max(starts) < min(ends):
        return max(starts), min(ends), "intersection"
    return min(starts), max(ends), "union"


def events_from_score_matrix(score_mat, times, labels, label_cfg, duration_s, resolution_s,
                             speech_spans=None, onset_default=C.EVENT_ONSET_DEFAULT,
                             offset_default=C.EVENT_OFFSET_DEFAULT, merge_gap_s=C.MERGE_GAP_S,
                             localisation="plateau"):
    """Turn a (T, n_classes) matrix of model probabilities into timed events.

    times: (start_s, end_s) of the audio each row describes (a window for
    windowed tagging, a frame for SED). resolution_s is reported with each
    event so the UI can show the timing uncertainty honestly.
    """
    speech_spans = speech_spans or []
    raw = []
    lab_index = {lab: i for i, lab in enumerate(labels)}
    for label, cfg in label_cfg.items():
        if label not in lab_index:
            continue
        col = score_mat[:, lab_index[label]]
        onset = cfg.get("onset", onset_default)
        off = cfg.get("offset", min(offset_default, onset))
        for i, j in hysteresis_segments(col, onset, off):
            seg = col[i:j + 1]
            k = i + int(np.argmax(seg))
            t0, t1, how = localise(times, list(seg), i, localisation)
            raw.append({
                "label": label,
                "category": cfg["category"],
                "group": LABEL_TO_GROUP.get(label, label),
                "score": round(float(col[k]), 3),
                "mean_score": round(float(seg.mean()), 3),
                "start_time": round(float(max(0.0, t0)), 2),
                "end_time": round(float(min(duration_s, t1)), 2),
                "peak_time": round(float((times[k][0] + times[k][1]) / 2), 2),
                "detected_span": [round(float(max(0.0, times[i][0])), 2), round(float(min(duration_s, times[j][1])), 2)],
                "localisation": how,
                "time_resolution_s": round(float(resolution_s), 2),
                "_n": j - i + 1,
            })
    by_label = {}
    for ev in raw:
        by_label.setdefault(ev["label"], []).append(ev)
    events = []
    for lab, evs in by_label.items():
        for ev in merge_time_segments(evs, merge_gap_s):
            ev.pop("_n", None)
            dur = ev["end_time"] - ev["start_time"]
            ev["duration_s"] = round(float(dur), 2)
            persistent = dur >= C.PERSISTENT_MIN_S or (duration_s > 0 and dur / duration_s >= C.PERSISTENT_MIN_FRACTION)
            ev["temporal_type"] = "persistent_background" if persistent else "episodic"
            ev["overlaps_speech_fraction"] = round(overlap_fraction(ev["start_time"], ev["end_time"], speech_spans), 2)
            events.append(ev)
    events.sort(key=lambda d: (-d["score"], d["start_time"]))
    return events


def group_events(events):
    """Collapse co-firing labels of the same group that overlap in time."""
    groups = []
    for ev in sorted(events, key=lambda d: (d["group"], d["start_time"])):
        g = groups[-1] if groups else None
        if g and g["group"] == ev["group"] and ev["start_time"] <= g["end_time"]:
            g["end_time"] = max(g["end_time"], ev["end_time"])
            g["labels"].append(f'{ev["label"]} ({ev["score"]:.2f})')
            if ev["score"] > g["score"]:
                g.update({"score": ev["score"], "label": ev["label"], "peak_time": ev["peak_time"]})
        else:
            groups.append({"group": ev["group"], "label": ev["label"], "category": ev["category"],
                           "score": ev["score"], "start_time": ev["start_time"], "end_time": ev["end_time"],
                           "peak_time": ev["peak_time"], "labels": [f'{ev["label"]} ({ev["score"]:.2f})']})
    for g in groups:
        dur = g["end_time"] - g["start_time"]
        g["duration_s"] = round(float(dur), 2)
    groups.sort(key=lambda d: -d["score"])
    return groups


def input_bandwidth(native_sr):
    """What the INPUT recording can contain. PANNs (Cnn14) looks up to C.PANNS_FMAX_HZ; a recording whose Nyquist is
    lower (e.g. 16 kHz -> 8 kHz) has no energy in the top mel bands, where glass breaking / gunshots are broadband.
    Detection of such events is then less reliable, so a negative result must not be read as 'absent'."""
    if not native_sr:
        return {"native_sr": None, "nyquist_hz": None, "limited_for_hf_events": None,
                "note": "native sample rate unknown"}
    nyq = native_sr / 2.0
    limited = nyq < C.PANNS_FMAX_HZ
    return {"native_sr": int(native_sr), "nyquist_hz": nyq, "limited_for_hf_events": limited,
            "note": (f"Input is band-limited to {nyq / 1000:.1f} kHz (PANNs uses up to {C.PANNS_FMAX_HZ / 1000:.0f} kHz). "
                     "High-frequency events (glass breaking, gunshots) may be under-detected; "
                     "no detection does not mean they are absent.") if limited else None}


def make_windows(n_samples, sr, window_s, hop_s):
    """Window start indices covering the whole signal (last window may be padded)."""
    win = int(round(window_s * sr))
    hop = int(round(hop_s * sr))
    if n_samples <= win:
        return [0], win
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:  # make sure the tail is covered
        starts.append(n_samples - win)
    return starts, win


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

import threading
_VAD_LOCK = threading.Lock()

class AcousticAgent:
    def __init__(self, device="cpu", panns_device=None, method=None, window_s=C.PANNS_WINDOW_S,
                 hop_s=C.PANNS_HOP_S, include_clip_level=True, tagging_model=None, sed_model=None,
                 labels=None, verbose=True):
        """
        device: device for Silero VAD (CPU recommended; the model is ~2 MB).
        panns_device: device for PANNs; defaults to `device`. CPU keeps the
            6 GB RTX 3050 free for the ASR + LLM.
        method: "windowed" | "sed" | "both" (default from aeci_config).
        tagging_model / sed_model / labels: dependency injection for tests.
            tagging_model(batch (B, n), starts_s=list[float]) -> (B, 527) probabilities
            sed_model(np.ndarray (1, n)) -> (1, T, 527) frame probabilities
        """
        self.device = device
        self.panns_device = panns_device or device
        self.method = method or C.PANNS_METHOD
        self.window_s = window_s
        self.hop_s = hop_s
        self.include_clip_level = include_clip_level
        self.verbose = verbose
        self._vad = None          # (model, get_speech_timestamps, source)
        self._tagging = tagging_model
        self._sed = sed_model
        self._labels = labels

    def log(self, *a):
        if self.verbose:
            print("[acoustic_agent]", *a, flush=True)

    # ----------------------------------------------------------- loaders
    def _load_vad(self):
        if self._vad is not None:
            return
        try:
            from silero_vad import load_silero_vad, get_speech_timestamps
            self._vad = (load_silero_vad(), get_speech_timestamps, "silero-vad pip package")
            return
        except ImportError:
            pass
        import torch
        model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False)
        self._vad = (model, utils[0], "torch.hub snakers4/silero-vad")

    def _labels_list(self):
        if self._labels is None:
            st = ensure_panns_labels()
            if st["status"] != "ok":
                raise FileNotFoundError(st["message"])
            self._labels = read_labels()
        return self._labels

    def _load_tagging(self):
        if self._tagging is not None:
            return
        st = checkpoint_status(C.PANNS_TAGGING_CKPT)
        if st["status"] != "ok":
            raise FileNotFoundError(st["message"] + "\n" + PANNS_DOWNLOAD_HELP)
        self._labels_list()           # must precede the panns_inference import
        import torch
        from panns_inference.models import Cnn14
        model = Cnn14(sample_rate=C.PANNS_SR, window_size=1024, hop_size=320, mel_bins=64,
                      fmin=50, fmax=14000, classes_num=len(self._labels))
        ckpt = _torch_load(C.PANNS_TAGGING_CKPT, self.panns_device)
        model.load_state_dict(ckpt["model"])
        model.to(self.panns_device).eval()

        def run(batch, starts_s=None):  # starts_s only used by test doubles
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.panns_device)
                return model(x, None)["clipwise_output"].cpu().numpy()
        self._tagging = run

    def _load_sed(self):
        if self._sed is not None:
            return
        st = checkpoint_status(C.PANNS_SED_CKPT)
        if st["status"] != "ok":
            raise FileNotFoundError(st["message"] + "\n" + PANNS_DOWNLOAD_HELP)
        self._labels_list()
        import torch
        from panns_inference.models import Cnn14_DecisionLevelMax
        model = Cnn14_DecisionLevelMax(sample_rate=C.PANNS_SR, window_size=1024, hop_size=320, mel_bins=64,
                                       fmin=50, fmax=14000, classes_num=len(self._labels))
        ckpt = _torch_load(C.PANNS_SED_CKPT, self.panns_device)
        model.load_state_dict(ckpt["model"])
        model.to(self.panns_device).eval()

        def run(x):
            with torch.no_grad():
                t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.panns_device)
                return model(t, None)["framewise_output"].cpu().numpy()
        self._sed = run

    # --------------------------------------------------------- readiness
    def availability(self):
        """What can run right now (no heavy loading)."""
        rep = {}
        try:
            import silero_vad  # noqa: F401
            rep["vad"] = ok({"source": "silero-vad pip package"})
        except ImportError:
            hub = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "snakers4_silero-vad_master")
            rep["vad"] = ok({"source": "torch.hub cache"}) if os.path.isdir(hub) else unavailable(
                "Silero VAD not installed. Fix: pip install silero-vad")
        rep["panns_labels"] = ensure_panns_labels()
        rep["panns_tagging_ckpt"] = checkpoint_status(C.PANNS_TAGGING_CKPT)
        rep["panns_sed_ckpt"] = checkpoint_status(C.PANNS_SED_CKPT)
        try:
            import panns_inference  # noqa: F401  (labels are in place, so no wget)
            rep["panns_package"] = ok({"version": getattr(panns_inference, "__version__", "?")})
        except Exception as e:  # noqa: BLE001
            rep["panns_package"] = error(e)
        return rep

    # ------------------------------------------------------------ VAD
    def speech_spans(self, wav16, threshold=None, sr=C.MASTER_SR):
        """Silero VAD speech spans [(start_s, end_s)] for the pre-ASR guard. `threshold` below the library default (0.5)
        makes the VAD more sensitive (whispers). The acoustic stage's own VAD call is unchanged."""
        import torch
        with _VAD_LOCK:                      # the Silero model is not thread-safe; ASR and acoustic stages run in parallel threads
            self._load_vad()
            model, get_ts, _src = self._vad
            kw = {} if threshold is None else {"threshold": float(threshold)}
            ts = get_ts(torch.from_numpy(np.asarray(wav16, dtype=np.float32)), model, sampling_rate=sr, **kw)
        return [(seg["start"] / sr, seg["end"] / sr) for seg in ts]

    def analyze_silence(self, wav16, sr=C.MASTER_SR):
        import torch
        with _VAD_LOCK:
            self._load_vad()
            model, get_ts, source = self._vad
            ts = get_ts(torch.from_numpy(wav16.astype(np.float32)), model, sampling_rate=sr)
        spans = [(seg["start"] / sr, seg["end"] / sr) for seg in ts]
        total = len(wav16) / sr
        speech = sum(e - s for s, e in spans)
        pauses, prev = [], 0.0
        for s, e in spans:
            if s - prev > 0.05:
                pauses.append({"start_time": round(prev, 2), "end_time": round(s, 2), "duration_s": round(s - prev, 2),
                               "position": "leading" if prev == 0.0 else "between_speech"})
            prev = e
        if total - prev > 0.05:
            pauses.append({"start_time": round(prev, 2), "end_time": round(total, 2), "duration_s": round(total - prev, 2),
                           "position": "trailing" if spans else "whole_call"})
        between = [p for p in pauses if p["position"] == "between_speech"]
        longest_between = max([p["duration_s"] for p in between], default=0.0)
        longest_any = max([p["duration_s"] for p in pauses], default=0.0)
        return ok({
            "vad_source": source,
            "total_duration_s": round(total, 2),
            "speech_duration_s": round(speech, 2),
            "silence_duration_s": round(max(0.0, total - speech), 2),
            "speech_ratio": round(speech / total, 3) if total else 0.0,
            "num_speech_segments": len(spans),
            "speech_segments": [{"start_time": round(s, 2), "end_time": round(e, 2)} for s, e in spans],
            "pauses": pauses,
            # "long pause" = a gap BETWEEN speech; leading/trailing silence is
            # mostly record-button latency and is reported but not counted.
            "longest_pause_s": longest_between,
            "longest_silence_any_s": longest_any,
            "long_pauses": [p for p in between if p["duration_s"] >= C.LONG_PAUSE_S],
            "has_long_pause": longest_between >= C.LONG_PAUSE_S,
            "no_speech_detected": len(spans) == 0,
        })

    # --------------------------------------------------------- volume
    def analyze_volume(self, wav16, speech_spans, sr=C.MASTER_SR, vad_ran=True):
        """vad_ran=True and no spans -> VAD heard no speech: report that,
        do NOT invent a speech level from noise. vad_ran=False -> VAD itself
        is unavailable: fall back to an energy gate and say so."""
        whole_rms = float(np.sqrt(np.mean(wav16.astype(np.float64) ** 2))) if len(wav16) else 0.0
        seg_levels = []
        if speech_spans:
            parts = []
            for s, e in speech_spans:
                x = wav16[int(s * sr):int(e * sr)]
                if len(x):
                    parts.append(x)
                    seg_levels.append({"start_time": round(s, 2), "end_time": round(e, 2),
                                       "dbfs": round(dbfs(float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))), 1)})
            speech = np.concatenate(parts) if parts else np.zeros(0, np.float32)
            method = "vad_speech_regions"
        elif vad_ran:
            return ok({"method": "vad_speech_regions", "active_speech_dbfs": None,
                       "whole_file_dbfs": round(dbfs(whole_rms), 1), "is_low_volume": None,
                       "possible_whisper": None, "segment_levels": [], "low_volume_segments": [],
                       "note": "VAD found no speech, so there is no speech level to judge. "
                               "See silence analysis (possible silent call)."})
        else:
            # No VAD speech -> energy gate: frames within 30 dB of the loudest frame
            frame = int(0.03 * sr)
            n = len(wav16) // frame
            if n == 0:
                return unavailable("Audio too short for volume analysis")
            fr = wav16[: n * frame].reshape(n, frame)
            fdb = np.array([dbfs(float(np.sqrt(np.mean(f.astype(np.float64) ** 2)))) for f in fr])
            keep = (fdb > fdb.max() - 30) & (fdb > -60)
            speech = fr[keep].ravel()
            method = "energy_gate_fallback (VAD unavailable)"
        if speech.size == 0:
            return ok({"method": method, "active_speech_dbfs": None, "whole_file_dbfs": round(dbfs(whole_rms), 1),
                       "is_low_volume": None, "possible_whisper": None, "segment_levels": [],
                       "note": "No active signal to measure."})
        act = dbfs(float(np.sqrt(np.mean(speech.astype(np.float64) ** 2))))
        low_segments = [s for s in seg_levels if s["dbfs"] < C.LOW_VOLUME_DBFS]
        return ok({
            "method": method,
            "active_speech_dbfs": round(act, 1),
            "whole_file_dbfs": round(dbfs(whole_rms), 1),
            "is_low_volume": bool(act < C.LOW_VOLUME_DBFS),
            "possible_whisper": bool(act < C.WHISPER_DBFS),
            "low_volume_segments": low_segments,
            "segment_levels": seg_levels,
            "thresholds_dbfs": {"low_volume": C.LOW_VOLUME_DBFS, "whisper": C.WHISPER_DBFS},
            "note": ("dBFS depends on microphone gain and distance; thresholds are uncalibrated "
                     "starting points. Level alone cannot distinguish a whisper from a far-away caller."),
        })

    # --------------------------------------------------- whisper (pitch)
    def analyze_whisper_pitch(self, wav16, speech_spans, sr=C.MASTER_SR):
        """dBFS-only whisper detection (analyze_volume above) fails when
        the capture path applies automatic gain control -- a true
        whisper can still read as normal-loudness dBFS if AGC boosted it,
        which is exactly the false-negative reported in testing. A real
        whisper is physiologically different regardless of loudness: no
        vocal-fold vibration, so no fundamental frequency. This measures
        the fraction of VAD speech frames that have a detectable pitch
        (voiced) via librosa's pYIN tracker -- a genuinely whispered
        passage should have a low voiced fraction even when its dBFS
        looks like normal speech."""
        if not speech_spans:
            return not_applicable("VAD found no speech, so there is nothing to pitch-track.")
        try:
            import librosa
        except ImportError:
            return unavailable("librosa not installed. Fix: pip install librosa")

        mask = np.zeros(len(wav16), bool)
        for s, e in speech_spans:
            mask[int(s * sr):int(e * sr)] = True
        speech = wav16[mask]
        if len(speech) < sr * 0.3:
            return not_applicable("Too little speech (<0.3s) for a reliable pitch estimate.")

        try:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                speech.astype(np.float32), fmin=60, fmax=400, sr=sr,
                frame_length=2048, hop_length=256,
            )
        except Exception as e:  # noqa: BLE001
            return error(e)

        n_frames = len(voiced_flag) if voiced_flag is not None else 0
        if n_frames == 0:
            return unavailable("Pitch tracker returned no frames.")
        voiced_fraction = float(np.nanmean(voiced_flag.astype(np.float32)))
        voiced_f0 = f0[voiced_flag] if voiced_flag.any() else np.array([])
        mean_f0 = float(np.nanmean(voiced_f0)) if voiced_f0.size else None

        # Threshold is a starting point, same honesty standard as the
        # rest of this file -- normal conversational speech is typically
        # voiced 60-90%+ of the time; whispering has no voicing source,
        # so a genuinely whispered passage should sit well below that.
        pitch_based_whisper = voiced_fraction < C.WHISPER_VOICED_FRACTION

        return ok({
            "method": "pyin_voiced_fraction",
            "voiced_fraction": round(voiced_fraction, 3),
            "mean_f0_hz": round(mean_f0, 1) if mean_f0 is not None else None,
            "pitch_based_whisper": bool(pitch_based_whisper),
            "threshold_voiced_fraction": C.WHISPER_VOICED_FRACTION,
            "note": ("Independent of recording gain/AGC, unlike the dBFS-based whisper "
                     "flag in 'volume' -- a whisper has no fundamental frequency "
                     "regardless of how loud it was captured. Still a starting-point "
                     "threshold, not validated against labelled whisper recordings."),
        })

    # --------------------------------------------------- speech change
    def analyze_speech_change(self, wav16, speech_spans, sr=C.MASTER_SR):
        if not speech_spans:
            return not_applicable("VAD found no speech, so there is no speech level to compare.")
        w = int(C.SPEECH_CHANGE_WINDOW_S * sr)
        mask = np.zeros(len(wav16), bool)
        for s, e in speech_spans:
            mask[int(s * sr):int(e * sr)] = True
        levels = []
        for i in range(0, len(wav16) - w + 1, w):
            m = mask[i:i + w]
            if m.mean() >= 0.5:
                x = wav16[i:i + w][m]
                levels.append((i / sr, dbfs(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))))))
        if len(levels) < 3:
            return ok({"method": "energy_jump_1s", "n_windows": len(levels), "max_jump_db": None,
                       "jumps": [], "note": "Too little speech for a change estimate (<3 one-second windows)."})
        jumps = []
        for (t0, l0), (t1, l1) in zip(levels, levels[1:]):
            # consecutive speech windows, allowing a short pause between them
            # (a level change right after a pause is still a sudden change)
            if t1 - t0 <= C.SPEECH_CHANGE_WINDOW_S + 3.0:
                jumps.append({"time": round(t1, 2), "delta_db": round(l1 - l0, 1)})
        max_jump = max((abs(j["delta_db"]) for j in jumps), default=0.0)
        return ok({"method": "energy_jump_1s", "n_windows": len(levels), "max_jump_db": round(max_jump, 1),
                   "jumps": [j for j in jumps if abs(j["delta_db"]) >= 10.0],
                   "note": "Energy only. Pitch and speaking-rate change are not analysed; "
                           "per Demareva (2026) this is supporting evidence, never a stress verdict."})

    # ------------------------------------------------------------ PANNs
    def _windowed(self, wav32, duration_s, speech_spans):
        self._load_tagging()
        labels = self._labels_list()
        # Pad (window - hop) of silence at both ends so that every instant,
        # including the first and last second of the call, is seen by the
        # same number of windows -- otherwise an event at t=0 is covered by
        # a single window and cannot be localised better than 2 s.
        pad = int(round((self.window_s - self.hop_s) * C.PANNS_SR))
        padded = np.pad(wav32, (pad, pad))
        starts, win = make_windows(len(padded), C.PANNS_SR, self.window_s, self.hop_s)
        batch_out = []
        for b in range(0, len(starts), C.PANNS_BATCH):
            chunk = []
            for st in starts[b:b + C.PANNS_BATCH]:
                x = padded[st:st + win]
                if len(x) < win:
                    x = np.pad(x, (0, win - len(x)))
                chunk.append(x)
            batch_out.append(self._tagging(np.stack(chunk),
                                           starts_s=[(st - pad) / C.PANNS_SR for st in starts[b:b + C.PANNS_BATCH]]))
        mat = np.concatenate(batch_out, axis=0)
        times = [((st - pad) / C.PANNS_SR, (st - pad + win) / C.PANNS_SR) for st in starts]
        events = events_from_score_matrix(mat, times, labels, C.EMERGENCY_LABELS, duration_s,
                                          resolution_s=self.hop_s, speech_spans=speech_spans)
        return events, mat, times

    def _sed_frames(self, wav32, duration_s, speech_spans):
        self._load_sed()
        labels = self._labels_list()
        chunk = 30 * C.PANNS_SR
        frames = []
        for st in range(0, len(wav32), chunk):
            x = wav32[st:st + chunk]
            if len(x) < C.PANNS_SR:          # model needs >= ~1 s
                x = np.pad(x, (0, C.PANNS_SR - len(x)))
            fo = self._sed(x[None, :])[0]
            n_valid = int(np.ceil(min(len(wav32) - st, chunk) / 320))
            frames.append(fo[:n_valid])
        mat = np.concatenate(frames, axis=0)
        fps = C.PANNS_SR / 320.0
        times = [(i / fps, (i + 1) / fps) for i in range(len(mat))]
        # The DecisionLevelMax model outputs a new value every 32 frames
        # (0.32 s) and interpolates; use that as the honest resolution.
        events = events_from_score_matrix(mat, times, labels, C.EMERGENCY_LABELS, duration_s,
                                          resolution_s=32 / fps, speech_spans=speech_spans, localisation="span")
        return events

    def analyze_events(self, wav32, duration_s, speech_spans):
        methods = {"windowed": ["windowed"], "sed": ["sed"], "both": ["windowed", "sed"]}[self.method]
        per_method, mat, times, errs = {}, None, None, {}
        for m in methods:
            try:
                if m == "windowed":
                    ev, mat, times = self._windowed(wav32, duration_s, speech_spans)
                else:
                    ev = self._sed_frames(wav32, duration_s, speech_spans)
                per_method[m] = ev
            except FileNotFoundError as e:
                errs[m] = unavailable(str(e))
            except Exception as e:  # noqa: BLE001
                errs[m] = error(e)
        if not per_method:
            # every requested method failed -> pass the most informative status up
            first = dict(next(iter(errs.values())))
            first["per_method"] = {k: {kk: vv for kk, vv in v.items() if kk != "traceback"} for k, v in errs.items()}
            return first
        events = [dict(e, method=m) for m, evs in per_method.items() for e in evs]
        events.sort(key=lambda d: (-d["score"], d["start_time"]))
        labels = self._labels_list()
        data = {
            "methods_run": list(per_method),
            "methods_failed": {k: v.get("message") for k, v in errs.items()},
            "window_s": self.window_s if "windowed" in per_method else None,
            "hop_s": self.hop_s if "windowed" in per_method else None,
            "n_windows": len(times) if times else None,
            "detected_events": events,
            "event_groups": group_events(events),
            "has_distress_sound": any(e["category"] == "distress" for e in events),
            "has_hazard_sound": any(e["category"] == "hazard" for e in events),
            "max_distress_score": max((e["score"] for e in events if e["category"] == "distress"), default=0.0),
            "max_hazard_score": max((e["score"] for e in events if e["category"] == "hazard"), default=0.0),
        }
        if mat is not None:
            # strongest emergency-relevant labels even if below threshold -- debugging aid
            idx = {lab: i for i, lab in enumerate(labels)}
            top = sorted(((lab, float(mat[:, idx[lab]].max())) for lab in C.EMERGENCY_LABELS if lab in idx),
                         key=lambda t: -t[1])[:8]
            data["top_window_scores"] = [{"label": l, "max_window_score": round(s, 3)} for l, s in top]
            if self.include_clip_level:
                # The ORIGINAL clip-level approach, kept for side-by-side comparison
                clip = self._tagging(wav32[None, :] if len(wav32) >= C.PANNS_SR else
                                     np.pad(wav32, (0, C.PANNS_SR - len(wav32)))[None, :], starts_s=[0.0])[0]
                data["clip_level_scores"] = {l: round(float(clip[idx[l]]), 3)
                                             for l, _ in top}
        return ok(data)

    # ------------------------------------------------------------ main
    def analyze(self, wav_path=None, store=None):
        """wav_path: 16 kHz master (or any wav); store: an AudioStore to reuse."""
        t_all = time.time()
        result = {"silence": None, "volume": None, "whisper_pitch": None, "speech_change": None, "events": None}
        try:
            store = store or AudioStore(wav_path)
            wav16 = store.get(C.MASTER_SR)
        except Exception as e:  # noqa: BLE001
            err = error(e)
            return {"status": "error", "silence": err, "volume": err, "speech_change": err, "events": err,
                    "_errors": [f"Could not read audio: {e}"]}
        duration = len(wav16) / C.MASTER_SR
        self.log(f"audio {duration:.1f}s -> VAD")
        result["silence"] = run_stage("vad", self.analyze_silence, wav16, log=self.log)
        spans = []
        if result["silence"]["status"] == "ok":
            spans = [(s["start_time"], s["end_time"]) for s in result["silence"]["data"]["speech_segments"]]
        vad_ok = result["silence"]["status"] == "ok"
        result["volume"] = run_stage("volume", self.analyze_volume, wav16, spans, vad_ran=vad_ok, log=self.log)
        result["whisper_pitch"] = run_stage("whisper_pitch", self.analyze_whisper_pitch, wav16, spans, log=self.log)
        if result["silence"]["status"] != "ok":
            result["speech_change"] = unavailable("VAD failed, so speech regions are unknown.")
        else:
            result["speech_change"] = run_stage("speech_change", self.analyze_speech_change, wav16, spans, log=self.log)
        self.log(f"PANNs ({self.method}) ...")
        result["events"] = run_stage("panns", lambda: self.analyze_events(store.get(C.PANNS_SR), duration, spans),
                                     log=self.log)
        if result["events"].get("status") == "ok" and isinstance(result["events"].get("data"), dict):
            result["events"]["data"]["input_bandwidth"] = input_bandwidth(getattr(store, "native_sr", None))
        good = ("ok", "not_applicable")
        stage_keys = ("silence", "volume", "whisper_pitch", "speech_change", "events")
        statuses = [result[k]["status"] for k in stage_keys]
        result["status"] = "ok" if all(s in good for s in statuses) else (
            "error" if all(s not in good for s in statuses) else "partial")
        result["_errors"] = [f'{k}: {result[k].get("message")}' for k in stage_keys
                             if result[k]["status"] not in good]

        # Combined whisper verdict: either real signal firing is enough.
        # dBFS alone is the weaker, gain-dependent signal (per volume's
        # own note); pitch is the stronger, gain-independent one.
        v, w = result["volume"], result["whisper_pitch"]
        dbfs_flag = v["data"].get("possible_whisper") if v["status"] == "ok" and v["data"] else None
        pitch_flag = w["data"].get("pitch_based_whisper") if w["status"] == "ok" and w["data"] else None
        if dbfs_flag is None and pitch_flag is None:
            result["possible_whisper_combined"] = None
        else:
            result["possible_whisper_combined"] = bool(dbfs_flag) or bool(pitch_flag)
        result["elapsed_s"] = round(time.time() - t_all, 2)
        self.log(f"done in {result['elapsed_s']}s status={result['status']}")
        return result


if __name__ == "__main__":
    import argparse
    import json

    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser(description="Standalone acoustic agent test")
    p.add_argument("wav_path")
    p.add_argument("--method", default=None, choices=["windowed", "sed", "both"])
    a = p.parse_args()
    agent = AcousticAgent(method=a.method)
    print(json.dumps(agent.availability(), indent=2, default=str))
    print(json.dumps(agent.analyze(a.wav_path), indent=2, ensure_ascii=False, default=str))

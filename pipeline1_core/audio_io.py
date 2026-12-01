"""
audio_io.py

Audio input layer for AECI: device discovery, live microphone capture,
validation, and the single "master WAV" every downstream agent reads.

    LIVE MIC / BROWSER MIC / UPLOADED FILE
                    |
            ORIGINAL (kept on disk, untouched, for evidence/debugging)
                    |
               VALIDATE  (duration, peak/RMS dBFS, clipping, silence)
                    |
         16 kHz MONO PCM-16 MASTER WAV   <- ASR, Silero VAD, RMS/dBFS
                    |
         AudioStore.get(32000)           <- PANNs (resampled once, cached)

Capture backends (pick with backend=...):

  "sounddevice"  PortAudio via the `sounddevice` package. Enumerates every
                 input device with its index, so the index is never assumed
                 to be 0. Records at the device's native rate if it refuses
                 16 kHz, then resamples.
  "parec"        PulseAudio command-line capture. Kept because it is what
                 works on WSLg (source "RDPSource"), but the source is now
                 a parameter / auto-detected default, not hard-coded.
  browser        Streamlit's st.audio_input records in the browser and
                 hands WAV bytes to prepare_master_from_bytes(). On WSL this
                 is usually the most reliable path, because the browser runs
                 on Windows and talks to the real microphone directly.

Nothing here swallows errors: every public function returns a status dict
(see aeci_status.py) with a human-readable diagnostic.
"""

import io
import os
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from fractions import Fraction

import numpy as np

import aeci_config as C
from aeci_status import ok, error, unavailable

# ---------------------------------------------------------------------------
# Basic signal helpers
# ---------------------------------------------------------------------------

def to_mono(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    if x.ndim == 2:
        # soundfile gives (frames, channels)
        if x.shape[0] < x.shape[1] and x.shape[0] <= 8:
            x = x.T
        return x.mean(axis=1).astype(np.float32)
    raise ValueError(f"Unsupported audio shape {x.shape}")


def resample(x, sr_in, sr_out):
    """Polyphase resampling (scipy). Exact rational ratio, deterministic."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    frac = Fraction(int(sr_out), int(sr_in)).limit_denominator(1000)
    y = resample_poly(np.asarray(x, dtype=np.float64), frac.numerator, frac.denominator)
    return y.astype(np.float32)


def dbfs(value):
    return float(20.0 * np.log10(value)) if value > 1e-10 else -200.0


def signal_presence(wav, min_peak_dbfs=None):
    """Is there any signal worth sending to ASR? Model-free and cheap. Only the PEAK level is used, so quiet or
    attenuated speech and whispers pass; digital silence / dead-mic / a few LSBs of dither do not.
    -> {"has_signal", "peak_dbfs", "rms_dbfs", "threshold_dbfs"}"""
    thr = C.ASR_MIN_PEAK_DBFS if min_peak_dbfs is None else min_peak_dbfs
    x = np.asarray(wav, dtype=np.float64).ravel()
    if x.size == 0:
        return {"has_signal": False, "peak_dbfs": -200.0, "rms_dbfs": -200.0, "threshold_dbfs": thr}
    peak, rms = dbfs(float(np.max(np.abs(x)))), dbfs(float(np.sqrt(np.mean(x ** 2))))
    return {"has_signal": peak >= thr, "peak_dbfs": round(peak, 1), "rms_dbfs": round(rms, 1), "threshold_dbfs": thr}


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------

def _import_sounddevice():
    try:
        import sounddevice as sd  # noqa: F401
        return sd, None
    except OSError as e:
        return None, (f"sounddevice is installed but PortAudio is missing ({e}). "
                      "Fix: sudo apt install libportaudio2   (WSL/Ubuntu)")
    except ImportError as e:
        return None, f"sounddevice not installed ({e}). Fix: pip install sounddevice"


def list_pulse_sources():
    """PulseAudio sources via pactl (WSLg exposes the Windows mic as RDPSource)."""
    if not shutil.which("pactl"):
        return unavailable("pactl not found (PulseAudio utilities not installed). "
                           "Fix: sudo apt install pulseaudio-utils")
    try:
        r = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return error("pactl timed out -- PulseAudio server not responding", "PulseTimeout")
    if r.returncode != 0:
        return error(f"pactl failed: {r.stderr.strip() or r.stdout.strip()}", "PulseError")
    sources = []
    for line in r.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            sources.append({"index": parts[0], "name": parts[1],
                            "driver": parts[2] if len(parts) > 2 else "",
                            "spec": parts[3] if len(parts) > 3 else "",
                            "state": parts[4] if len(parts) > 4 else "",
                            "is_monitor": parts[1].endswith(".monitor")})
    default = None
    d = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=5)
    if d.returncode == 0:
        default = d.stdout.strip() or None
    return ok({"sources": sources, "default_source": default})


def list_audio_devices():
    """Enumerate capture devices for every available backend.

    Returns ok({"sounddevice": {...}, "pulse": {...}}); each sub-entry is
    itself a status dict so one backend failing does not hide the other.
    """
    out = {}
    sd, err = _import_sounddevice()
    if sd is None:
        out["sounddevice"] = unavailable(err)
    else:
        try:
            devs = sd.query_devices()
            try:
                default_in = sd.default.device[0]
            except Exception:  # noqa: BLE001 -- recorded below
                default_in = None
            inputs = []
            for i, d in enumerate(devs):
                if d.get("max_input_channels", 0) > 0:
                    host = sd.query_hostapis(d["hostapi"])["name"]
                    inputs.append({
                        "index": i,
                        "name": d["name"],
                        "hostapi": host,
                        "max_input_channels": int(d["max_input_channels"]),
                        "default_samplerate": float(d["default_samplerate"]),
                        "is_default": i == default_in,
                    })
            if not inputs:
                out["sounddevice"] = unavailable(
                    "PortAudio found no input devices. On WSL this usually means "
                    "the ALSA->PulseAudio bridge is missing (sudo apt install libasound2-plugins) "
                    "or the Windows microphone is not shared with WSLg.",
                    data={"devices": [], "default_input": None})
            else:
                out["sounddevice"] = ok({"devices": inputs,
                                         "default_input": default_in if default_in is not None and default_in >= 0 else None})
        except Exception as e:  # noqa: BLE001 -- converted to status
            out["sounddevice"] = error(e)
    out["pulse"] = list_pulse_sources()
    usable = [k for k, v in out.items() if v.get("status") == "ok"]
    return ok(out, usable_backends=usable)


def check_input_device(device_index=None, sample_rate=C.MASTER_SR, channels=1, seconds=1.0):
    """Open the device, capture `seconds` of audio, report level. Diagnostic only."""
    sd, err = _import_sounddevice()
    if sd is None:
        return unavailable(err)
    try:
        sr = _pick_samplerate(sd, device_index, sample_rate, channels)
        data = sd.rec(int(seconds * sr), samplerate=sr, channels=channels, dtype="float32", device=device_index)
        sd.wait()
        mono = to_mono(data)
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
        return ok({"device_index": device_index, "samplerate": sr, "peak_dbfs": round(dbfs(peak), 1),
                   "rms_dbfs": round(dbfs(rms), 1),
                   "signal_present": dbfs(peak) > C.SILENT_PEAK_DBFS})
    except Exception as e:  # noqa: BLE001
        return error(e, hint=_portaudio_hint(e))


def _pick_samplerate(sd, device_index, wanted, channels):
    try:
        sd.check_input_settings(device=device_index, samplerate=wanted, channels=channels, dtype="float32")
        return int(wanted)
    except Exception:  # noqa: BLE001 -- fall back to the device's own rate, resample later
        info = sd.query_devices(device_index, "input")
        return int(info["default_samplerate"])


def _portaudio_hint(e):
    s = str(e).lower()
    if "invalid device" in s or "device unavailable" in s:
        return "Device index is wrong or the device was unplugged. Run: python tools/mic_check.py --list"
    if "invalid sample rate" in s:
        return "Device does not support this sample rate; AECI will record at the native rate and resample."
    if "error opening" in s or "unanticipated host error" in s:
        return "The OS refused the device. Check microphone privacy permissions and that no other app holds it."
    return "Run: python tools/mic_check.py --list  to see devices and test each one."


# ---------------------------------------------------------------------------
# Recorders (start/stop -- used by the GUI and CLI)
# ---------------------------------------------------------------------------

class SoundDeviceRecorder:
    """Non-blocking recorder. start() returns immediately; stop() returns audio."""

    backend = "sounddevice"

    def __init__(self, device_index=None, sample_rate=C.CAPTURE_SR, channels=1):
        self.device_index = device_index
        self.requested_sr = sample_rate
        self.channels = channels
        self.sr = None
        self._chunks = []
        self._lock = threading.Lock()
        self._stream = None
        self._status_msgs = []
        self.started_at = None

    def _cb(self, indata, frames, time_info, status):
        if status:
            self._status_msgs.append(str(status))
        with self._lock:
            self._chunks.append(indata.copy())

    def start(self):
        sd, err = _import_sounddevice()
        if sd is None:
            return unavailable(err)
        try:
            self.sr = _pick_samplerate(sd, self.device_index, self.requested_sr, self.channels)
            self._stream = sd.InputStream(device=self.device_index, samplerate=self.sr,
                                          channels=self.channels, dtype="float32", callback=self._cb)
            self._stream.start()
            self.started_at = time.time()
            return ok({"backend": self.backend, "device_index": self.device_index, "samplerate": self.sr})
        except Exception as e:  # noqa: BLE001
            return error(e, hint=_portaudio_hint(e))

    def stop(self):
        if self._stream is None:
            return error("Recorder was never started", "NotStarted")
        try:
            self._stream.stop()
            self._stream.close()
        except Exception as e:  # noqa: BLE001
            return error(e)
        finally:
            self._stream = None
        with self._lock:
            data = np.concatenate(self._chunks, axis=0) if self._chunks else np.zeros((0, self.channels), np.float32)
            self._chunks = []
        return ok({"audio": data, "samplerate": self.sr, "channels": self.channels,
                   "stream_warnings": self._status_msgs[:20]})


class ParecRecorder:
    """PulseAudio capture through `parec`. Source is configurable; None = PulseAudio default."""

    backend = "parec"

    def __init__(self, source=None, sample_rate=C.CAPTURE_SR, channels=1):
        self.source = source
        self.sr = int(sample_rate)
        self.channels = channels
        self._proc = None
        self._fh = None
        self._raw = None
        self.started_at = None

    def start(self):
        if not shutil.which("parec"):
            return unavailable("parec not found. Fix: sudo apt install pulseaudio-utils")
        fd, self._raw = tempfile.mkstemp(suffix=".raw")
        os.close(fd)
        cmd = ["parec", "--format=s16le", f"--rate={self.sr}", f"--channels={self.channels}"]
        if self.source:
            cmd.append(f"--device={self.source}")
        try:
            self._fh = open(self._raw, "wb")
            self._proc = subprocess.Popen(cmd, stdout=self._fh, stderr=subprocess.PIPE)
        except Exception as e:  # noqa: BLE001
            return error(e)
        time.sleep(0.3)
        if self._proc.poll() is not None:  # died immediately -> bad source name / no server
            err = self._proc.stderr.read().decode(errors="replace").strip()
            self._fh.close()
            return error(f"parec exited immediately: {err or 'no message'}", "ParecFailed",
                         hint="Check the source name with: pactl list short sources")
        self.started_at = time.time()
        return ok({"backend": self.backend, "source": self.source or "(PulseAudio default)", "samplerate": self.sr})

    def stop(self):
        if self._proc is None:
            return error("Recorder was never started", "NotStarted")
        self._proc.terminate()
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        stderr = self._proc.stderr.read().decode(errors="replace").strip()
        self._fh.close()
        raw = np.fromfile(self._raw, dtype="<i2")
        os.remove(self._raw)
        if raw.size % self.channels:
            raw = raw[: raw.size - raw.size % self.channels]
        audio = (raw.astype(np.float32) / 32768.0).reshape(-1, self.channels)
        return ok({"audio": audio, "samplerate": self.sr, "channels": self.channels,
                   "stream_warnings": [stderr] if stderr else []})


def make_recorder(backend="sounddevice", device=None, sample_rate=C.CAPTURE_SR, channels=1):
    if backend == "sounddevice":
        return SoundDeviceRecorder(device_index=device, sample_rate=sample_rate, channels=channels)
    if backend == "parec":
        return ParecRecorder(source=device, sample_rate=sample_rate, channels=channels)
    raise ValueError(f"Unknown backend {backend!r}")


def record_audio(device_index=None, sample_rate=C.CAPTURE_SR, channels=1, duration=5.0,
                 backend="sounddevice", out_dir=None):
    """Blocking fixed-length recording -> original + validated 16 kHz master."""
    rec = make_recorder(backend, device_index, sample_rate, channels)
    st = rec.start()
    if st["status"] != "ok":
        return st
    time.sleep(duration)
    res = rec.stop()
    if res["status"] != "ok":
        return res
    d = res["data"]
    return prepare_master_from_array(d["audio"], d["samplerate"], out_dir=out_dir,
                                     source=f"{backend}:{device_index}",
                                     extra={"stream_warnings": d.get("stream_warnings")})


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_audio(audio, sr):
    """Measure the signal and list problems. audio: mono float32 in [-1, 1]."""
    audio = np.asarray(audio, dtype=np.float32)
    issues = []
    n = audio.size
    dur = n / sr if sr else 0.0
    if n == 0:
        return {"valid": False, "duration_s": 0.0, "samplerate": sr, "issues": ["Recording is empty (0 samples)."],
                "is_silent": True, "peak_dbfs": -200.0, "rms_dbfs": -200.0, "clipping_fraction": 0.0,
                "dc_offset": 0.0}
    if not np.all(np.isfinite(audio)):
        issues.append("Audio contains NaN/Inf samples.")
        audio = np.nan_to_num(audio)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    clip = float(np.mean(np.abs(audio) >= 0.999))
    dc = float(np.mean(audio))
    silent = dbfs(peak) < C.SILENT_PEAK_DBFS
    if dur < C.MIN_RECORDING_S:
        issues.append(f"Recording is only {dur:.2f}s (minimum {C.MIN_RECORDING_S}s).")
    if silent:
        issues.append(f"No signal: peak level {dbfs(peak):.1f} dBFS. The microphone is probably muted, "
                      "the wrong device was selected, or the OS blocked access.")
    if clip > C.CLIPPING_FRACTION_WARN:
        issues.append(f"{clip*100:.1f}% of samples are clipped -- input gain too high.")
    if abs(dc) > 0.05:
        issues.append(f"Large DC offset ({dc:.3f}).")
    valid = (dur >= C.MIN_RECORDING_S) and not silent
    return {"valid": bool(valid), "duration_s": round(dur, 3), "samplerate": int(sr),
            "peak_dbfs": round(dbfs(peak), 1), "rms_dbfs": round(dbfs(rms), 1),
            "clipping_fraction": round(clip, 5), "dc_offset": round(dc, 5),
            "is_silent": bool(silent), "issues": issues}


# ---------------------------------------------------------------------------
# Master WAV preparation
# ---------------------------------------------------------------------------

def _stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def _write_wav(path, audio, sr):
    import soundfile as sf
    sf.write(path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")


def read_any(path):
    """Read an audio file of any common format. soundfile first, ffmpeg fallback (m4a/webm/mp3...)."""
    import soundfile as sf
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data, int(sr), "soundfile"
    except Exception as sf_err:  # noqa: BLE001 -- try ffmpeg next, report both if it fails
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"soundfile could not read {path} ({sf_err}) and ffmpeg is not installed") from sf_err
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ac", "1", "-ar", str(C.MASTER_SR),
                            "-c:a", "pcm_s16le", tmp], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            os.remove(tmp)
            raise RuntimeError(f"ffmpeg could not decode {path}: {r.stderr.strip()}") from sf_err
        data, sr = sf.read(tmp, dtype="float32", always_2d=True)
        os.remove(tmp)
        return data, int(sr), "ffmpeg"


def prepare_master_from_array(audio, sr, out_dir=None, source="array", original_path=None, extra=None):
    """Save original (if not already on disk), validate, write 16 kHz mono master."""
    try:
        out_dir = out_dir or C.RECORDINGS_DIR
        os.makedirs(out_dir, exist_ok=True)
        stamp = _stamp()
        audio = np.asarray(audio, dtype=np.float32)
        orig_channels = 1 if audio.ndim == 1 else min(audio.shape)
        if original_path is None:
            original_path = os.path.join(out_dir, f"{stamp}_original.wav")
            _write_wav(original_path, audio if audio.ndim == 1 else audio.reshape(audio.shape[0], -1), sr)
        mono = to_mono(audio)
        orig_val = validate_audio(mono, sr)
        master = resample(mono, sr, C.MASTER_SR)
        master_path = os.path.join(out_dir, f"{stamp}_master16k.wav")
        _write_wav(master_path, master, C.MASTER_SR)
        master_val = validate_audio(master, C.MASTER_SR)
        info = {"source": source, "original_path": original_path, "original_samplerate": int(sr),
                "original_channels": int(orig_channels), "master_path": master_path,
                "master_samplerate": C.MASTER_SR, "validation": master_val,
                "original_validation": orig_val}
        if extra:
            info.update(extra)
        if not master_val["valid"]:
            return error("; ".join(master_val["issues"]) or "invalid audio", "InvalidRecording", data=info)
        return ok(info)
    except Exception as e:  # noqa: BLE001
        return error(e)


def prepare_master_from_file(path, out_dir=None):
    """Any file -> keep the original as-is, produce the 16 kHz master next to it."""
    if not os.path.isfile(path):
        return error(f"File not found: {path}", "FileNotFound")
    try:
        data, sr, reader = read_any(path)
    except Exception as e:  # noqa: BLE001
        return error(e)
    out_dir = out_dir or C.RECORDINGS_DIR
    os.makedirs(out_dir, exist_ok=True)
    kept = os.path.join(out_dir, f"{_stamp()}_original{os.path.splitext(path)[1] or '.wav'}")
    shutil.copy2(path, kept)
    return prepare_master_from_array(data, sr, out_dir=out_dir, source=f"file:{os.path.basename(path)}",
                                     original_path=kept, extra={"decoder": reader})


def prepare_master_from_bytes(raw_bytes, filename="browser.wav", out_dir=None):
    """Bytes from st.audio_input / st.file_uploader -> original + master."""
    out_dir = out_dir or C.RECORDINGS_DIR
    os.makedirs(out_dir, exist_ok=True)
    if not raw_bytes:
        return error("Browser returned no audio bytes (did you allow microphone access?)", "EmptyUpload")
    ext = os.path.splitext(filename)[1] or ".wav"
    orig = os.path.join(out_dir, f"{_stamp()}_original{ext}")
    with open(orig, "wb") as f:
        f.write(raw_bytes)
    try:
        data, sr, reader = read_any(orig)
    except Exception as e:  # noqa: BLE001
        return error(e, data={"original_path": orig})
    return prepare_master_from_array(data, sr, out_dir=out_dir, source=f"upload:{filename}",
                                     original_path=orig, extra={"decoder": reader})


# ---------------------------------------------------------------------------
# Central loader with caching (one read of the master, one resample to 32k)
# ---------------------------------------------------------------------------

class AudioStore:
    """Load the master once; hand out cached resampled copies by rate."""

    def __init__(self, master_path):
        import soundfile as sf
        data, sr = sf.read(master_path, dtype="float32", always_2d=True)
        self.path = master_path
        self.native_sr = int(sr)
        self._cache = {int(sr): to_mono(data)}

    def get(self, sr=C.MASTER_SR):
        sr = int(sr)
        if sr not in self._cache:
            self._cache[sr] = resample(self._cache[self.native_sr], self.native_sr, sr)
        return self._cache[sr]

    @property
    def duration_s(self):
        return len(self._cache[self.native_sr]) / self.native_sr

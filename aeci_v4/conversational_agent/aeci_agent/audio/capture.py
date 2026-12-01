"""Microphone capture (sounddevice / PortAudio) delivering 32 kHz mono float32 blocks to a queue.

If the device cannot open at 32 kHz, it is opened at its default rate and resampled with soxr.
Failures (cannot open, stream errors, callbacks stopping) are reported through `status` / `error` so the engine can
mark the conversation for human review instead of silently assuming nothing is happening.
"""
from __future__ import annotations

import logging
import queue
import time

import numpy as np

log = logging.getLogger(__name__)


def list_input_devices() -> list[dict]:
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append({"index": i, "name": d["name"], "hostapi": sd.query_hostapis(d["hostapi"])["name"],
                        "default_samplerate": d["default_samplerate"]})
    return out


class MicCapture:
    def __init__(self, sr: int = 32000, device=None, block_s: float = 0.1):
        self.sr, self.device, self.block_s = sr, device, block_s
        self.q: queue.Queue = queue.Queue(maxsize=600)
        self.stream = None
        self.status = "stopped"           # stopped | running | error
        self.error: str | None = None
        self.device_name = ""
        self.native_sr = sr
        self._resampler = None
        self.last_callback = 0.0
        self.overflows = 0
        self.channels = 1

    def _callback(self, indata, frames, t, status):
        if status:
            if status.input_overflow:
                self.overflows += 1
        x = indata.mean(axis=1).astype(np.float32) if indata.ndim == 2 else indata.astype(np.float32)
        if self._resampler is not None:
            x = self._resampler.resample_chunk(x)
        self.last_callback = time.time()
        try:
            self.q.put_nowait(x.copy())
        except queue.Full:
            self.overflows += 1

    def start(self):
        import sounddevice as sd
        try:
            dev = sd.query_devices(self.device, "input")
            self.device_name = dev["name"]
            last = None
            # Try 32 kHz first, then the device's native rate (resampled); mono first, then the device's own
            # channel count (WASAPI / DirectSound array mics often refuse mono) mixed down to mono.
            for rate in (self.sr, int(dev["default_samplerate"])):
                for ch in dict.fromkeys((1, min(2, dev["max_input_channels"]), dev["max_input_channels"])):
                    try:
                        self.stream = sd.InputStream(samplerate=rate, channels=ch, dtype="float32",
                                                     device=self.device, blocksize=int(rate * self.block_s),
                                                     callback=self._callback)
                        self.native_sr, self.channels = rate, ch
                        break
                    except Exception as e:
                        last = e
                if self.stream is not None:
                    break
            if self.stream is None:
                raise last or RuntimeError("cannot open input stream")
            if self.native_sr != self.sr:
                import soxr
                self._resampler = soxr.ResampleStream(self.native_sr, self.sr, 1, dtype="float32")
            self.stream.start()
            self.last_callback = time.time()
            self.status = "running"
            log.info("microphone '%s' at %d Hz (delivering %d Hz)", self.device_name, self.native_sr, self.sr)
        except Exception as e:
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
            raise

    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            if self.status == "running" and time.time() - self.last_callback > 3.0:
                self.status, self.error = "error", "no audio received from the microphone for 3 s"
            return None

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None
        if self.status != "error":
            self.status = "stopped"


class FileSource:
    """Plays a file into the engine as if it were a microphone (real-time or faster)."""

    def __init__(self, path: str, sr: int = 32000, block_s: float = 0.1, speed: float = 1.0):
        from .io import load_audio
        self.y = load_audio(path, sr)
        self.sr, self.block = sr, int(sr * block_s)
        self.pos, self.speed = 0, speed
        self.status, self.error, self.device_name = "running", None, f"file: {path}"
        self.overflows = 0
        self._t_next = time.time()

    def start(self):
        self._t_next = time.time()

    def read(self, timeout: float = 0.5):
        if self.pos >= len(self.y):
            self.status = "finished"
            return None
        x = self.y[self.pos:self.pos + self.block]
        self.pos += self.block
        if self.speed > 0:
            self._t_next += len(x) / self.sr / self.speed
            d = self._t_next - time.time()
            if d > 0:
                time.sleep(d)
        return x

    def stop(self):
        self.status = "stopped"

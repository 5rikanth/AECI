"""Text-to-speech with interruptible playback.

SapiTTS synthesises with the Windows SAPI5 voices (pyttsx3, offline, no GPU, no download) to a WAV file, then the
Player streams it through sounddevice so playback can be stopped instantly (barge-in). pyttsx3 is initialised inside
the synthesis call because SAPI COM objects are thread-bound.
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time

import numpy as np

log = logging.getLogger(__name__)


class SapiTTS:
    name = "sapi"

    def __init__(self, voice: str | None = "Zira", rate: int = 175):
        self.voice, self.rate = voice, rate
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        import pyttsx3
        import soundfile as sf
        with self._lock:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
            if self.voice:
                for v in eng.getProperty("voices"):
                    if self.voice.lower() in v.name.lower():
                        eng.setProperty("voice", v.id)
                        break
            fd, path = tempfile.mkstemp(suffix=".wav", prefix="aeci_tts_")
            os.close(fd)
            try:
                eng.save_to_file(text, path)
                eng.runAndWait()
                eng.stop()
                y, sr = sf.read(path, dtype="float32", always_2d=True)
                return y.mean(axis=1), sr
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass


class Player:
    """Plays audio on a background OutputStream; `stop()` interrupts immediately."""

    def __init__(self, device=None):
        self.device = device
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.playing = False
        self.level = 0.0                 # current playback RMS (used by the echo guard)
        self.started_at = 0.0
        self.finished_at = 0.0
        self.interrupted = False
        self.error: str | None = None

    def play(self, y: np.ndarray, sr: int, on_done=None):
        self.stop()
        self._stop.clear()
        self.interrupted = False
        self._thread = threading.Thread(target=self._run, args=(y, sr, on_done), daemon=True)
        self.playing = True
        self.started_at = time.time()
        self._thread.start()

    def _run(self, y, sr, on_done):
        import sounddevice as sd
        pos, block = 0, int(sr * 0.05)
        try:
            with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=self.device) as out:
                while pos < len(y) and not self._stop.is_set():
                    chunk = y[pos:pos + block]
                    self.level = float(np.sqrt(np.mean(chunk ** 2)))
                    out.write(chunk.reshape(-1, 1))
                    pos += block
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            log.error("playback failed: %s", e)
        self.interrupted = self._stop.is_set()
        self.playing = False
        self.level = 0.0
        self.finished_at = time.time()
        if on_done:
            on_done(self.interrupted)

    def stop(self):
        if self.playing:
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=1.0)

    def wait(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)


class Speaker:
    """TTS + player facade. With tts disabled (engine none) it only records the text."""

    def __init__(self, cfg: dict, output_device=None):
        self.enabled = bool(cfg.get("enabled", True)) and cfg.get("engine", "sapi") != "none"
        self.tts = SapiTTS(cfg.get("voice"), int(cfg.get("rate", 175))) if self.enabled else None
        self.player = Player(output_device)
        self.last_error: str | None = None

    @property
    def speaking(self) -> bool:
        return self.player.playing

    def say(self, text: str, on_done=None, block: bool = False):
        if not self.enabled:
            if on_done:
                on_done(False)
            return
        try:
            y, sr = self.tts.synthesize(text)
        except Exception as e:
            self.last_error = f"TTS failed: {e}"
            log.error(self.last_error)
            if on_done:
                on_done(False)
            return
        self.player.play(y, sr, on_done)
        if block:
            self.player.wait()

    def interrupt(self):
        self.player.stop()

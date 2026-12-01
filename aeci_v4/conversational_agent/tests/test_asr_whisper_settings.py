"""12 Nov 2026: Whisper beam search (was greedy), a fallback model when the configured one cannot load, and the
download folder. faster_whisper.WhisperModel is replaced by a stand-in: no model download."""
import sys
import types

import numpy as np
import pytest

from aeci_agent.speech.asr import FasterWhisperASR, build_asr


class Seg:
    def __init__(self, text):
        self.text, self.avg_logprob, self.no_speech_prob = text, -0.2, 0.01


@pytest.fixture
def fake_whisper(monkeypatch):
    calls = {"init": [], "transcribe": []}

    class WM:
        def __init__(self, name, device=None, compute_type=None, download_root=None):
            calls["init"].append({"name": name, "download_root": download_root})
            if name == "broken-model":
                raise OSError("no internet")
            self.name = name

        def transcribe(self, audio, **kw):
            calls["transcribe"].append(kw)
            return [Seg(f"hello from {self.name}")], None
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WM))
    return calls


def test_beam_search_is_used(fake_whisper):
    a = FasterWhisperASR("large-v3-turbo", beam_size=5, download_root="D:/aeci_models/whisper")
    r = a.transcribe(np.zeros(16000, np.float32))
    assert r.text == "hello from large-v3-turbo"
    assert fake_whisper["transcribe"][0]["beam_size"] == 5
    assert fake_whisper["init"][0]["download_root"] == "D:/aeci_models/whisper"


def test_fallback_model_keeps_speech_recognition_on(fake_whisper):
    a = FasterWhisperASR("broken-model", fallback_model="medium.en")
    r = a.transcribe(np.zeros(16000, np.float32))
    assert r.text == "hello from medium.en" and a.model_name == "medium.en"
    assert "broken-model unavailable" in a.load_error


def test_no_fallback_reports_the_error(fake_whisper):
    r = FasterWhisperASR("broken-model").transcribe(np.zeros(16000, np.float32))
    assert r.text == "" and "ASR unavailable" in r.error


def test_config_values_reach_the_asr(fake_whisper):
    a = build_asr({"engine": "faster-whisper", "model": "large-v3-turbo", "beam_size": 3,
                   "fallback_model": "medium.en", "download_root": "D:/m"})
    assert (a.model_name, a.beam_size, a.fallback_model, a.download_root) == ("large-v3-turbo", 3, "medium.en", "D:/m")


def test_default_beam_is_5_not_greedy():
    assert FasterWhisperASR("small.en").beam_size == 5
    assert build_asr({"engine": "faster-whisper"}).beam_size == 5

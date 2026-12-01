import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# results must not depend on the developer's personal config/local.yaml (it turned the bridge + drive mode on and
# made 3 "default behaviour" tests fail on the laptop)
os.environ["AECI_IGNORE_LOCAL_CONFIG"] = "1"
sys.path.insert(0, ROOT)

from aeci_agent.config import load_settings  # noqa: E402

FIX = os.path.join(ROOT, "tests", "audio", "original_fixtures")
CLIPS = os.path.join(ROOT, "data", "test_clips")
MIX = os.path.join(ROOT, "data", "mixtures")
ESC = os.path.join(ROOT, "data", "esc50_extract", "ESC-50-master")
SPEECH_EN = os.path.join(FIX, "sources", "speech_english.wav")


def need(path):
    if not os.path.exists(path):
        pytest.skip(f"test audio not available: {os.path.relpath(path, ROOT)} "
                    f"(run tools/fetch_test_audio.py / tools/make_mixtures.py)")
    return path


@pytest.fixture(scope="session")
def settings():
    # the ~6 GB service LoRA is off for most tests; tests/test_services_model.py enables it explicitly
    return load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}}})


@pytest.fixture(scope="session")
def analyzer(settings):
    from aeci_agent.acoustic.aggregator import AcousticAnalyzer
    an = AcousticAnalyzer(settings.acoustic)
    try:
        an.tagger.load()
    except Exception as e:
        pytest.skip(f"PANNs model not available: {e}")
    return an


@pytest.fixture(scope="session")
def analyze(analyzer):
    cache = {}

    def run(path):
        if path not in cache:
            cache[path] = analyzer.analyze_file(need(path))
        return cache[path]
    return run


@pytest.fixture
def manager(settings):
    from aeci_agent.dialogue.manager import ConversationManager

    def make():
        m = ConversationManager(settings)
        m.start()
        return m
    return make


@pytest.fixture(scope="session")
def asr(settings):
    from aeci_agent.speech.asr import FasterWhisperASR
    a = FasterWhisperASR(settings.asr["model"])
    try:
        a.load()
    except Exception as e:
        pytest.skip(f"faster-whisper model not available: {e}")
    return a


def esc_files(category, n=None):
    meta = os.path.join(ESC, "meta", "esc50.csv")
    if not os.path.exists(meta):
        pytest.skip("ESC-50 not downloaded")
    import csv
    rows = [r for r in csv.DictReader(open(meta)) if r["category"] == category]
    return [os.path.join(ESC, "audio", r["filename"]) for r in rows[:n]]


def clip_manifest():
    p = os.path.join(CLIPS, "manifest.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

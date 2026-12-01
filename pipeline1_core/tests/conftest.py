import os
import shutil
import subprocess
import sys
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

AUDIO = os.path.join(ROOT, "tests", "audio")


@pytest.fixture(scope="session")
def audio_dir():
    if not os.path.exists(os.path.join(AUDIO, "manifest.json")):
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_test_audio.py")], check=True)
    return AUDIO


@pytest.fixture(scope="session")
def manifest(audio_dir):
    import json
    return {m["case"]: m for m in json.load(open(os.path.join(audio_dir, "manifest.json")))}


@pytest.fixture()
def tmp_rec(tmp_path, monkeypatch):
    import aeci_config
    d = tmp_path / "rec"
    monkeypatch.setattr(aeci_config, "RECORDINGS_DIR", str(d))
    return str(d)


@pytest.fixture(scope="session")
def labels():
    from acoustic_agent import ensure_panns_labels, read_labels
    ensure_panns_labels()
    return read_labels()


@pytest.fixture(scope="session")
def acoustic_real():
    """Real Silero VAD + dBFS; PANNs as installed (unavailable if no checkpoint)."""
    from acoustic_agent import AcousticAgent
    return AcousticAgent(verbose=False)


def pulse_virtual_mic():
    """True if a PulseAudio server with a source is reachable (CI: virtual mic)."""
    if not shutil.which("pactl"):
        return False
    r = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_recordings_leak(tmp_path, monkeypatch):
    """No test may write recordings / saved results into the project's real recordings/ folder (they would later be
    mistaken for real calls by the CRCS evaluation). aeci_config reads AECI_RECORDINGS_DIR only at import time, so the
    value in use is patched directly."""
    import aeci_config
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path / "recordings"))
    monkeypatch.setattr(aeci_config, "RECORDINGS_DIR", str(tmp_path / "recordings"))
    yield


@pytest.fixture(autouse=True)
def _implicit_rules_only_unless_model_test(request, monkeypatch):
    """The rule tests must test the RULES. The learned implicit-help classifier (models/implicit_clf*) is an extra, separately
    evaluated component, so it is switched off for every test except those marked @pytest.mark.learned_model."""
    if "learned_model" not in request.keywords:
        monkeypatch.setenv("AECI_IH_CLF", "off")


def pytest_configure(config):
    config.addinivalue_line("markers", "learned_model: test that uses the real trained implicit-help classifier (skipped if absent)")

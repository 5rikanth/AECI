"""Dashboard renders without exceptions (Streamlit AppTest), with no engine and with a finished file session."""
import os
import time

import pytest

from conftest import ROOT, SPEECH_EN, need

APP = os.path.join(ROOT, "dashboard", "app.py")


def test_dashboard_renders_idle():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("AECI Emergency Intelligence Console" in str(m.value) for m in at.markdown)


def test_dashboard_renders_session(settings, analyzer, tmp_path):
    """Render all panels from a real engine snapshot (file engine on the real team recording, no ASR)."""
    from streamlit.testing.v1 import AppTest
    from aeci_agent.engine.live_engine import file_engine
    from aeci_agent.speech.asr import NullASR
    s = dict(settings)
    s["storage"] = {"sessions_dir": str(tmp_path)}
    eng = file_engine(need(os.path.join(ROOT, "data", "mixtures", "speech_glass_snr+0.wav")), s, speed=0.0,
                      speak=False, analyzer=analyzer, asr=NullASR())
    eng.start()
    deadline = time.time() + 60
    while eng.status == "running" and time.time() < deadline:
        time.sleep(0.2)
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["engine"] = eng
    at.run()
    assert not at.exception, at.exception
    html_text = " ".join(str(m.value) for m in at.markdown)
    for sec in ("A · Incident overview", "B · Live audio intelligence", "C · Conversation", "D · Emergency analysis",
                "E · Recommended emergency services", "F · Information collection", "G · Human review"):
        assert sec in html_text, sec
    assert any("glass" in df.value.to_csv().lower() for df in at.dataframe)
    # glass breaking alone: clarification needed, police only PROVISIONAL (no crime assumed)
    assert "Clarification needed" in html_text or "Not enough information" in html_text
    assert "Provisional" in html_text

"""Dashboard (11 Nov 2026): the 'trained models in use?' banner and the plain-text transcript panel."""
import os
import sys

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def snap(bridge, decided_by="V2 LoRA (via bridge, GPU)", turns=3, asr_engine="faster-whisper"):
    return {"bridge": bridge, "last_asr": {"engine": asr_engine},
            "summary": {"turns": turns, "session_id": "S1", "service_recommendation": {"decided_by": decided_by}},
            "transcript": [{"speaker": "agent", "text": "Emergency assistance.", "t": 0.0},
                           {"speaker": "caller", "text": "मेरे घर में आग लग गई है", "t": 5.0}]}


def render(fn_body: str):
    """Run one components call inside a real Streamlit script and return the app."""
    code = f"""
import sys
sys.path.insert(0, {repr(os.path.join(ROOT, 'dashboard'))})
sys.path.insert(0, {repr(ROOT)})
import components as ui
{fn_body}
"""
    path = os.path.join(ROOT, "tests", "_tmp_dash_script.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    try:
        return st_testing.AppTest.from_file(path, default_timeout=30).run()
    finally:
        os.remove(path)


def all_text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.code])


@pytest.mark.parametrize("bridge, expect", [
    ({"enabled": True, "status": "down", "events": [{"kind": "status", "text": "down (connection refused)"}]},
     "TRAINED MODELS NOT IN USE"),
    ({"enabled": True, "status": "degraded", "events": []}, "TRAINED MODELS NOT IN USE"),
    ({"enabled": False, "status": "disabled"}, "Trained models OFF"),
    ({"enabled": True, "status": "connecting"}, "Connecting to the bridge"),
    ({"enabled": True, "status": "up"}, "Trained models active"),
])
def test_banner_states(bridge, expect):
    at = render(f"ui.models_banner({snap(bridge)!r})")
    assert not at.exception, at.exception
    assert expect in all_text(at)


def test_banner_waiting_for_first_model_answer():
    s = snap({"enabled": True, "status": "up"}, decided_by="rules fallback - waiting for the first LoRA result")
    at = render(f"ui.models_banner({s!r})")
    assert "waiting for the first trained-model answer" in all_text(at)


def test_banner_hinglish_asr_fallback_is_flagged():
    s = snap({"enabled": True, "status": "up"}, asr_engine="faster-whisper (FALLBACK: bridge down: refused)")
    at = render(f"ui.models_banner({s!r})")
    assert "Hinglish speech recognition was NOT used" in all_text(at)


def test_transcript_panel_shows_text_and_download():
    at = render(f"ui.transcript_panel({snap({'enabled': True, 'status': 'up'})!r})")
    assert not at.exception, at.exception
    txt = all_text(at)
    assert "AGENT: Emergency assistance." in txt and "CALLER: मेरे घर में आग लग गई है" in txt


def test_transcript_text_matches_saved_format():
    sys.path.insert(0, os.path.join(ROOT, "dashboard"))
    import components as ui
    t = ui.transcript_text({"transcript": [{"speaker": "caller", "text": "help", "t": 0.0}]})
    assert t.endswith("] CALLER: help\n") and t.startswith("[")

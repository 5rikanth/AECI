"""AECI v4 dispatcher layout: renders from a real engine snapshot (drive mode, fake bridge, no audio hardware)."""
import os

from test_bridge_link import FakeBridge, wait_for  # noqa: F401  (fixture module)
from test_old_driver import CHECK, fb, make, nqs, say, spoken  # noqa: F401

from conftest import ROOT

APP = os.path.join(ROOT, "dashboard", "app.py")


def _voice_call():
    return {"status": "ok", "decision": "ESCALATE", "voice_score": 66.8, "reasons": ["distressed vocal sound"],
            "triggers": ["Whimper p=0.51"], "action": "Escalate now.", "per_turn_scores": [11.4, 0.0, 66.8]}


def _latest_voice():
    return {"status": "ok", "decision": "ESCALATE", "voice_score": 66.8, "duration_s": 6.3, "elapsed_s": 2.1,
            "cues": [{"label": "stressed voice", "strength": 0.29, "weight": 0.85, "detail": "P=0.56"},
                     {"label": "distressed vocal sound (scream, cry, whimper, groan)", "strength": 0.51, "weight": 1.0,
                      "detail": "Whimper p=0.51"},
                     {"label": "sudden shouting / loudness jump", "strength": None, "weight": 0.3, "detail": "n/a"}]}


def test_v4_layout_renders_live_call(fb, tmp_path):
    from streamlit.testing.v1 import AppTest
    fb.next_q = {1: nqs(CHECK)}
    eng, sc = make(fb, tmp_path)
    try:
        say(eng, sc, "I would like to order a pizza.")
        assert wait_for(lambda: spoken(eng)[-1] == CHECK[1], timeout=10)
        snap_fn = eng.snapshot

        def snapshot():                                  # add what the voice add-on would have returned
            s = snap_fn()
            d = s["bridge"].setdefault("distress", {})
            d.update(available=True, voice_call=_voice_call(), latest={"voice": _latest_voice()})
            return s
        eng.snapshot = snapshot
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["engine"] = eng
        at.run()
        assert not at.exception, at.exception
        html = " ".join(str(m.value) for m in at.markdown)
        assert "Call decision" in html and "ESCALATE" in html
        assert "Live transcript" in html and "pizza" in html
        assert "Voice analysis" in html and "Whimper" in html and "Voice score per utterance" in html
        assert "Recommended service" in html and "Caller situation" in html
        for sec in ("A · Incident overview", "C · Conversation", "E · Recommended emergency services"):
            assert sec in html, sec                       # v3 panels still there, now in tabs
        assert len(at.tabs) == 5
    finally:
        eng._stop_test()


def test_v4_banner_without_any_result(monkeypatch):
    from dashboard import components as ui
    calls = []
    monkeypatch.setattr(ui.st, "markdown", lambda *a, **k: calls.append(a[0]))   # restored after the test
    ui.v4_banner({"bridge": {"enabled": True}})
    assert any("Assessing" in c for c in calls)

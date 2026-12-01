"""AECI v3: voice add-on on the dashboard side (decision rules + link bookkeeping + panel smoke test)."""
import importlib

import pytest

from aeci_agent.voice import combined
from aeci_agent.voice.fusion import ESCALATE, MONITOR, NO_ACTION


def test_combined_voice_escalates_when_words_are_neutral():
    r = combined({"risk": {"score": 0.0}}, {"decision": ESCALATE, "voice_score": 70.0})
    assert r["fused_decision"] == ESCALATE and r["pipeline1_decision"] == NO_ACTION


def test_combined_calm_voice_keeps_verbal_evidence():
    r = combined({"risk": {"score": 80.0}}, {"decision": NO_ACTION, "voice_score": 2.0})
    assert r["fused_decision"] == ESCALATE and r["fused_score"] >= 80.0


def test_combined_without_voice_or_assessment():
    assert combined(None, None)["fused_decision"] is None
    assert combined({"risk": {"score": 30.0}}, None)["fused_decision"] == MONITOR


def test_link_keeps_voice_call():
    link_mod = importlib.import_module("aeci_agent.bridge.link")
    src = open(link_mod.__file__, encoding="utf-8").read()
    assert 'rec["voice"] = resp.get("voice")' in src and '"voice_call": self.v_call' in src


def test_voice_panel_renders(monkeypatch):
    st = pytest.importorskip("streamlit")
    from dashboard import components as ui
    calls = []
    for name in ("markdown", "caption", "info", "warning", "dataframe"):
        monkeypatch.setattr(ui.st, name, lambda *a, **k: calls.append(a))

    class _Exp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(ui.st, "expander", lambda *a, **k: _Exp())
    snap = {"bridge": {"enabled": True, "latest": {"risk": {"score": 5.0}},
                       "distress": {"available": True,
                                    "voice_call": {"decision": ESCALATE, "voice_score": 66.8, "reasons": ["scream"],
                                                   "triggers": ["Screaming p=0.6"], "action": "Escalate now.",
                                                   "per_turn_scores": [66.8]},
                                    "latest": {"voice": {"status": "ok", "decision": ESCALATE, "voice_score": 66.8,
                                                         "cues": [{"label": "scream", "strength": 0.6, "weight": 1.0,
                                                                   "detail": "x"}]}}}}}
    ui.voice_panel(snap)
    assert any("ESCALATE" in str(a) for a in calls)

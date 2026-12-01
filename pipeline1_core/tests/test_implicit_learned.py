"""Learned detector plumbing (no real model needed): English gate, evidence mapping, graceful absence, integration."""
import os
import pytest
import implicit_learned as L
import implicit_help_agent as H

D, C = "dispatcher", "caller"


def t(*p):
    return [{"speaker": a, "text": b} for a, b in p]


def test_english_gate():
    assert L.is_english(t((D, "What is your emergency?"), (C, "I'd like a pizza.")))
    assert not L.is_english(t((D, "Kya hua?"), (C, "Mujhe pizza chahiye")))
    assert not L.is_english(t((D, "Hello"), (C, "मुझे पिज़्ज़ा चाहिए")))


def test_evidence_mapping():
    assert L.to_evidence([0.01, 0.01, 0.98]) == (0.70, "covert")
    assert L.to_evidence([0.2, 0.1, 0.7])[0] == 0.50
    assert L.to_evidence([0.1, 0.8, 0.1])[0] == 0.25
    assert L.to_evidence([0.97, 0.02, 0.01]) is None


def test_score_none_when_model_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("AECI_IH_CLF", str(tmp_path / "missing"))
    L._state.update(model=None, tok=None, error=None, tried=False)
    assert L.score(t((D, "911?"), (C, "A pizza please."))) is None
    L._state.update(model=None, tok=None, error=None, tried=False)


def test_score_off_switch(monkeypatch):
    monkeypatch.setenv("AECI_IH_CLF", "off")
    assert L.score(t((D, "911?"), (C, "A pizza please."))) is None


def test_integration_adds_signal_and_evidence(monkeypatch):
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.01, 0.01, 0.98], "weight": 0.70, "label": "covert"})
    r = H.analyze_conversation(t((D, "911, what's your emergency?"), (C, "Hi, I'd like to schedule a delivery of a sofa for Tuesday.")))
    assert "learned_classifier" in r["signals"] and r["level"] in ("strong", "moderate")
    assert any("Learned detector" in e for e in r["evidence"]) and r["learned"]["label"] == "covert"


def test_ordinary_incident_report_ignores_learned(monkeypatch):
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.0, 0.0, 1.0], "weight": 0.70, "label": "covert"})
    r = H.analyze_conversation(t((D, "911, what's your emergency?"), (C, "My father fell off a ladder and he can't move his leg.")))
    assert "learned_classifier" not in r["signals"]


def test_can_be_disabled_per_call(monkeypatch):
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.0, 0.0, 1.0], "weight": 0.70, "label": "covert"})
    r = H.analyze_conversation(t((D, "911, what's your emergency?"), (C, "A pizza please.")), learned=False)
    assert "learned_classifier" not in r["signals"]


_JOKE = t((D, "911, what's your emergency?"), (C, "I'd like to order a pizza."), (D, "This is 911, are you in any danger?"),
          (C, "Ha, no, I was only testing whether the phone works, a large pizza would be nice though."))


def test_confident_ordinary_vetoes_weak_rule_only_flag(monkeypatch):
    # without the learned detector this reaches at least "weak"; build a case that reaches moderate from rules alone first
    monkeypatch.setattr(L, "score", lambda turns: None)
    base = H.analyze_conversation(_JOKE)
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.99, 0.005, 0.005], "weight": None, "label": "none"})
    r = H.analyze_conversation(_JOKE)
    assert r["implicit_help_score"] <= base["implicit_help_score"]
    if base["level"] in ("moderate",):
        assert r["learned_veto"] and r["level"] == "weak"


def test_veto_never_applies_when_learned_unsure(monkeypatch):
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.80, 0.10, 0.10], "weight": None, "label": "none"})
    r = H.analyze_conversation(_JOKE)
    assert r["learned_veto"] is False


def test_veto_never_applies_to_cue_words(monkeypatch):
    monkeypatch.setattr(L, "score", lambda turns: {"probs": [0.99, 0.005, 0.005], "weight": None, "label": "none"})
    r = H.analyze_conversation(t((D, "911, what's your emergency?"), (C, "A pizza please."), (D, "Is anyone with you?"),
                                 (C, "I can't talk freely, he's here, please don't ask me anything.")))
    assert r["learned_veto"] is False and r["level"] in ("moderate", "strong")


# ---- real trained model (skipped when the model folder is not present, e.g. in the submission ZIP) ------------------------------
def _real_model_dir():
    p = os.environ.get("AECI_IH_CLF_TEST") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "implicit_clf")
    return p if os.path.exists(os.path.join(p, "model.safetensors")) else None


@pytest.mark.learned_model
@pytest.mark.skipif(_real_model_dir() is None, reason="trained model folder not present")
def test_real_model_flags_ohio_pizza_call_and_not_the_ladder_fall(monkeypatch):
    monkeypatch.setenv("AECI_IH_CLF", _real_model_dir())
    L._state.update(model=None, tok=None, error=None, tried=False)
    pizza = t((D, "Oregon 911."), (C, "I would like to order a pizza at..."), (D, "You called 911 to order a pizza?"), (C, "Uh, yeah, apartment..."),
              (D, "This is the wrong number to call for a pizza."), (C, "No no no... you're not understanding me."),
              (D, "Is the other guy still there?"), (C, "Yep. I need a large pizza."))
    assert H.analyze_conversation(pizza)["level"] in ("moderate", "strong")
    fall = t((D, "911, do you require police, fire or ambulance?"), (C, "I need an ambulance please."), (D, "What's the address?"),
             (C, "3507 35th Street."), (D, "Tell me exactly what happened."), (C, "My dad fell off a ladder."), (D, "Is he awake?"), (C, "Yes."))
    assert H.analyze_conversation(fall)["level"] in ("none", "weak")
    L._state.update(model=None, tok=None, error=None, tried=False)

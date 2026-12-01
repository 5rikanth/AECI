"""Fitted credibility + expert urgency scores (aeci_agent/scoring)."""
import json
import os
import types

import pytest
from streamlit.testing.v1 import AppTest

from aeci_agent.scoring import IncidentScorer, credibility_features, parse_dialogue, urgency_features
from aeci_agent.scoring.scores import WEIGHTS_PATH

S = IncidentScorer()
BREAKIN = [("caller", "Someone is trying to break into my house, please help"), ("dispatcher", "Are you safe right now?"),
           ("caller", "No. He's inside, I'm hiding in the bedroom"), ("caller", "Yes, I think he might be armed")]
PIZZA = [("dispatcher", "Emergency services, are you safe right now?"), ("caller", "Hi, I'd like to order a large pizza please."),
         ("dispatcher", "Is someone with you?"), ("caller", "Yes. A large pizza to 12 Park Road, quickly.")]
WRONG = [("dispatcher", "Emergency, what is happening?"), ("caller", "Oh sorry, wrong number, I was trying to reach my daughter.")]
PRANK = [("caller", "hehe my friend dared me to call, bye")]
FIRE_HI = [("caller", "kitchen mein aag lag gayi hai, mere papa andar phans gaye hain, jaldi help chahiye")]


def test_weights_are_fitted_and_documented():
    w = json.load(open(WEIGHTS_PATH, encoding="utf-8"))
    assert "SYNTHETIC" in w["basis"]
    assert w["credibility"]["coef"]["apology_wrong_number"] < 0 < w["credibility"]["coef"]["help_request"]
    assert "held-out AUC" in w["credibility"]["metrics_headline"]
    assert w["urgency"]["fitted"] is False and "not learnable" in w["urgency"]["reason"]


def test_credibility_ranks_genuine_calls_above_non_genuine():
    p = {n: S.score(t)["credibility"]["probability"] for n, t in
         {"breakin": BREAKIN, "pizza": PIZZA, "fire": FIRE_HI, "wrong": WRONG, "prank": PRANK}.items()}
    assert min(p["breakin"], p["pizza"], p["fire"]) >= 0.8
    assert max(p["wrong"], p["prank"]) < 0.3


def test_prior_correction_shifts_the_intercept_by_the_log_odds_difference():
    import math
    a, b = IncidentScorer(prior=0.5), IncidentScorer(prior=0.2)
    assert abs((a.intercept - b.intercept) - (math.log(1) - math.log(0.25))) < 1e-9
    assert 40 <= a.score([])["credibility"]["start"]["percent"] <= 60
    assert b.score(WRONG)["credibility"]["probability"] < a.score(WRONG)["credibility"]["probability"]


def test_contributions_explain_the_score():
    c = S.score(WRONG)["credibility"]
    assert c["contributions"][0]["feature"] == "apology_wrong_number" and c["contributions"][0]["factor"] < 1
    assert all(x["fitted"] for x in c["contributions"])
    c2 = S.score(PRANK, {"scream"}, "indicated")["credibility"]
    assert {x["feature"] for x in c2["contributions"] if not x["fitted"]} == {"alarming_sound", "voice_distress_indicated"}
    assert c2["probability"] > S.score(PRANK)["credibility"]["probability"]


def test_urgency_points():
    u = S.score(BREAKIN)["urgency"]
    assert u["level"] == "immediate" and u["points"] == 6
    assert any(i["factor"] == "weapon" and i["points"] == 1 and i["hedged"] for i in u["items"])   # "might be armed"
    assert S.score(FIRE_HI)["urgency"]["level"] == "immediate"
    assert S.score(PIZZA)["urgency"]["level"] == "urgent"                                           # coded call
    assert S.score(PRANK)["urgency"]["level"] == "routine"
    assert S.score([("caller", "kitchen mein fire ho gayi, koi injured nahi hai")])["urgency"]["points"] == 3


def test_features_hinglish_negation_and_dialogue_parsing():
    t = parse_dialogue("Dispatcher: Are you hurt?\nCaller: Yes, exactly.")
    assert t == [("dispatcher", "Are you hurt?"), ("caller", "Yes, exactly.")]
    assert credibility_features(t)["probe_concerning_answer"] == 1
    assert urgency_features([("caller", "nobody is injured")])["injury"] == 0
    assert urgency_features([("caller", "mere bhai ko chot lagi hai")])["injury"] == 1


def test_engine_snapshot_carries_scores(tmp_path):
    from aeci_agent.config import load_settings
    from aeci_agent.engine.live_engine import LiveEngine
    cfg = load_settings({"tts": {"enabled": False}, "services": {"model": {"enabled": False}}, "bridge": {"enabled": False},
                         "storage": {"sessions_dir": str(tmp_path)}})
    an = types.SimpleNamespace(tagger=types.SimpleNamespace(load=lambda: None), window_s=2.0, hop_s=0.5)
    eng = LiveEngine(cfg, source=types.SimpleNamespace(status="running", start=lambda: None, stop=lambda: None,
                                                       read=lambda timeout=0.5: None, device_name="x"),
                     speak=False, analyzer=an, asr=types.SimpleNamespace(name="none"))
    eng._agent(eng.manager.start())
    eng.manager.handle_caller_utterance("Someone is trying to break into my house, please help", 0.9, events=[])
    sc = eng.snapshot()["scores"]
    assert sc["credibility"]["percent"] >= 80 and sc["urgency"]["points"] >= 3


def test_scores_panel_renders():
    def app(snap):
        import sys
        sys.path.insert(0, "dashboard")
        import components as ui
        ui.scores_panel(snap)
    snap = {"scores": S.score(BREAKIN), "bridge": {"latest": {"risk": {"score": 49.0, "band": "Weak"}}}}
    at = AppTest.from_function(app, args=(snap,), default_timeout=20).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Credibility" in text and "6 pts · immediate" in text and "49.0" in text and "held-out AUC" in text
    for bad in ({"error": "boom"}, None):
        assert not AppTest.from_function(app, args=({"scores": bad},), default_timeout=20).run().exception


@pytest.mark.skipif(not os.path.exists("/home/claude/r3/aeci_fixed_merged/eval_data/ih_train_v4"), reason="training data not here")
def test_feature_extraction_is_identical_for_training_and_live():
    """The fit script and live scorer import the same function: one sample checked end to end."""
    import sys
    sys.path.insert(0, "tools")
    import fit_scores as F
    X, y, kinds, _ = F.load_ih("/home/claude/r3/aeci_fixed_merged/eval_data/ih_train_v4", "test_heldout_both")
    row = json.loads(open("/home/claude/r3/aeci_fixed_merged/eval_data/ih_train_v4/test_heldout_both.jsonl").readline())
    f = credibility_features(parse_dialogue(row["text"]))
    assert list(X[0]) == [f[k] for k in F.CREDIBILITY_FEATURES] or F.cred_label(row) is None

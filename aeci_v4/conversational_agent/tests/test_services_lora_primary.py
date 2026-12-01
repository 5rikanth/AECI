"""The trained V2 LoRA as the PRIMARY service recommender (11 Nov 2026), with a rules safety net.

No model is loaded: the LoRA's answer is injected as a bridge assessment (the bridge runs the same LoRA on the GPU).
"""
import types

import pytest

from aeci_agent.bridge.link import BridgeLink


def bridge_assessment(label, services=None):
    return {"agents": {"service": {"adapter_used": True, "label": label, "label_score": 0.8,
                                   "reasoning": "test reasoning"}},
            "recommended_services": services or []}


def run(manager, lines, label=None, seq=1, services=None):
    m = manager()
    for t in lines:
        m.handle_caller_utterance(t, 0.9, [])
    if label is not None:
        assert m.services.set_external_result(seq, bridge_assessment(label, services))
    return m, m.refresh_services()


def active(rec):
    return {r["service"] for r in rec["recommendations"] if r["role"] in ("primary", "additional")}


def test_lora_decides_where_rules_found_nothing(manager):
    # rules alone return no service for stalking; the LoRA chose police on the independent test
    m, rec = run(manager, ["A stranger has been following me since I left the metro. Please respond quickly."], "police")
    assert rec["status"] == "recommended" and rec["primary"] == "police"
    assert rec["decided_by"].startswith("V2 LoRA (via bridge")
    assert rec["model"]["agreement"] == "primary (the model decides)"
    card = rec["recommendations"][0]
    assert card["decided_by"] == "model" and "LoRA" in card["source"]


def test_rules_shown_until_the_lora_answers(manager):
    m, rec = run(manager, ["There is a fire in my kitchen and smoke everywhere."])
    assert rec["primary"] == "fire_rescue"
    assert rec["decided_by"].startswith("rules fallback")


def test_safety_net_adds_requested_service_and_flags_review(manager):
    m, rec = run(manager, ["My father collapsed and is not breathing", "please send police too"], "ambulance")
    assert active(rec) == {"ambulance", "police"}
    assert rec["primary"] == "ambulance"                       # the model's choice stays first
    net = [r for r in rec["recommendations"] if r["decided_by"] == "safety_net"]
    assert [r["service"] for r in net] == ["police"] and "asked" in net[0]["evidence"][0]
    assert m.state.human_review_required
    assert "safety net" in rec["decided_by"]


def test_safety_net_never_removes_the_models_choice(manager):
    m, rec = run(manager, ["There is a fire in my kitchen"], "ambulance")
    assert "ambulance" in active(rec) and "fire_rescue" in active(rec)


def test_weapon_mention_adds_police(manager):
    m, rec = run(manager, ["my husband is hurting me", "he has a knife"], "ambulance")
    assert "police" in active(rec)


def test_keyword_injury_alone_does_not_add_ambulance(manager):
    # "collapsed lift" must not pull in an ambulance through the safety net (only confirmed injuries do)
    m, rec = run(manager, ["Main collapsed lift ke andar phansa hua hoon, medical symptoms nahi hain."], "rescue")
    assert active(rec) == {"fire_rescue"}


def test_unknown_label_keeps_rule_cards_provisional(manager):
    m, rec = run(manager, ["I heard a loud noise downstairs and I am scared"], "unknown")
    assert rec["primary"] is None
    assert rec["status"] in ("clarification_needed", "insufficient_information")
    assert all(r["role"] in ("provisional", "conditional") for r in rec["recommendations"])


def test_multiple_names_services_from_the_words(manager):
    m, rec = run(manager, ["A bus crashed into a shop; people are injured and the building is partially collapsed."],
                 "multiple")
    assert len(active(rec)) >= 2


def test_multiple_uses_the_bridge_service_set(manager):
    m, rec = run(manager, ["There is a fight and someone is bleeding"], "multiple", services=["police", "ambulance"])
    assert active(rec) == {"police", "ambulance"}


def test_late_result_for_an_older_turn_is_ignored(manager):
    m, _ = run(manager, ["someone is following me"], "police", seq=2)
    assert not m.services.set_external_result(1, bridge_assessment("ambulance"))
    assert m.refresh_services()["primary"] == "police"


def test_invalid_bridge_result_falls_back_to_rules(manager):
    m = manager()
    m.handle_caller_utterance("There is a fire in my kitchen", 0.9, [])
    assert not m.services.set_external_result(1, {"agents": {"service": {"adapter_used": False, "label": None}}})
    rec = m.refresh_services()
    assert rec["decided_by"].startswith("rules fallback") and rec["primary"] == "fire_rescue"


def test_stale_result_is_used_but_marked(manager):
    m, _ = run(manager, ["someone is following me"], "police", seq=1)
    m.services.note_external_submitted(2)
    rec = m.refresh_services()
    assert rec["primary"] == "police" and any("earlier turn" in n for n in rec["notes"])


def test_rules_primary_mode_restores_old_behaviour(manager):
    m = manager()
    m.services.primary_mode = "rules"
    m.handle_caller_utterance("A stranger has been following me", 0.9, [])
    m.services.set_external_result(1, bridge_assessment("police"))
    rec = m.refresh_services()
    assert rec["decided_by"].startswith("rules")
    assert rec["model"].get("agreement") != "primary (the model decides)"


def test_bridge_link_calls_extra_listeners():
    got = []
    ns = types.SimpleNamespace(on_result=lambda *a: got.append(("driver",) + a), listeners=[lambda *a: got.append(("svc",) + a)])
    BridgeLink._notify(ns, {"seq": 3}, {"x": 1}, None)
    assert [g[0] for g in got] == ["driver", "svc"] and got[1][1] == 3


@pytest.mark.parametrize("text", ["kitchen mein aag lagi, abhi kisi ko injury nahi hui"])
def test_hindi_negation_after_injury_word(text):
    from aeci_agent.nlu.slots import extract_injuries
    assert extract_injuries(text)[0] is not True

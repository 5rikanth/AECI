"""Emergency service recommendations (rule engine + model plumbing). Real acoustic events from real audio; the
conversation goes through the unchanged dialogue manager."""
import os

import pytest

from conftest import MIX


def run(manager, analyze, lines, audio=None):
    events = analyze(os.path.join(MIX, audio)).events if audio else None
    m = manager()
    for line in lines:
        m.handle_caller_utterance(line, events=events)
    return m, m.state.service_recommendation


def active(rec):
    return {r["service"] for r in rec["recommendations"] if r["role"] in ("primary", "additional")}


def test_1_fire_recommends_fire_and_rescue(manager, analyze):
    m, rec = run(manager, analyze, ["There is a fire in my kitchen and the whole house is full of smoke.", "yes",
                                    "no", "24 Residency Road, Bengaluru"])
    assert rec["status"] == "recommended" and rec["primary"] == "fire_rescue"
    card = next(r for r in rec["recommendations"] if r["service"] == "fire_rescue")
    assert card["reason"] and card["evidence"] and 0 < card["confidence"] <= 1
    assert card["human_confirmation"] == "awaiting human confirmation"
    assert card["source"] == "rule-based"                     # model disabled in these tests: never shown as model


def test_2_road_accident_with_injuries_recommends_ambulance(manager, analyze):
    m, rec = run(manager, analyze, ["There has been a road accident. A man is injured and bleeding.",
                                    "near the bus stand on Hosur Road, Bengaluru"], audio="speech_siren_snr-6.wav")
    assert rec["status"] == "recommended" and rec["primary"] == "ambulance"
    assert any("injur" in e for e in next(r for r in rec["recommendations"] if r["service"] == "ambulance")["evidence"])


def test_3_gunshots_with_threat_recommend_police(manager, analyze):
    m, rec = run(manager, analyze, ["I am at home. I don't know what is happening.", "yes",
                                    "House number 22, MG Road, Bengaluru", "yes"], audio="speech_gunshot_snr+0.wav")
    assert rec["status"] == "recommended" and rec["primary"] == "police"
    amb = [r for r in rec["recommendations"] if r["service"] == "ambulance"]
    assert amb and amb[0]["role"] == "conditional" and "injur" in amb[0]["condition"]   # only if injuries confirmed
    assert rec["risk_level"] == "critical"


def test_3b_gunshots_with_injury_add_ambulance(manager, analyze):
    m, rec = run(manager, analyze, ["I am at home. I don't know what is happening.", "yes",
                                    "House number 22, MG Road, Bengaluru", "yes", "yes"], audio="speech_gunshot_snr+0.wav")
    assert m.state.injuries.value is True
    assert {"police", "ambulance"} <= active(rec)


def test_4_glass_breaking_alone_is_not_assumed_crime(manager, analyze):
    m, rec = run(manager, analyze, ["Hello, I heard something downstairs."], audio="speech_glass_snr+0.wav")
    assert rec["status"] == "clarification_needed"
    assert not active(rec)                                    # no definitive recommendation
    police = next(r for r in rec["recommendations"] if r["service"] == "police")
    assert police["role"] == "provisional" and "investigate" in police["reason"]


def test_5_medical_emergency_recommends_ambulance(manager, analyze):
    m, rec = run(manager, analyze, ["My father collapsed, he has chest pain and is not breathing properly. "
                                    "We are at 7 Lake View Road, Chennai."])
    assert rec["status"] == "recommended" and rec["primary"] == "ambulance"


def test_6_normal_pizza_order_no_service(manager, analyze):
    m, rec = run(manager, analyze, ["I want to order two pizzas to my house.", "no"])
    assert rec["status"] == "no_service_indicated" and rec["recommendations"] == []
    assert rec["risk_level"] == "none"


def test_7_ambiguous_pizza_with_suspicious_audio_clarifies_first(manager, analyze):
    m, rec = run(manager, analyze, ["I need a pizza. The address is House No. 681, Bengaluru. There are two of us."],
                 audio="speech_glass_snr+0.wav")
    assert m.state.last_agent_turn().kind == "coded_check"     # agent asks the clarification question
    assert rec["status"] == "clarification_needed" and not active(rec)
    # once the caller confirms they are unsafe, a definitive police recommendation follows
    m.handle_caller_utterance("I am somewhere unsafe")
    rec = m.state.service_recommendation
    assert rec["status"] == "recommended" and rec["primary"] == "police"


def test_recommendation_has_required_fields(manager, analyze):
    m, rec = run(manager, analyze, ["There has been a road accident. A man is injured and bleeding."])
    for k in ("status", "primary", "additional", "recommendations", "overall_confidence", "missing_information",
              "human_confirmation_required", "model", "explanation", "engine", "risk_level"):
        assert k in rec
    assert rec["human_confirmation_required"] is True
    assert "exact location" in rec["missing_information"] or "location" in " ".join(rec["missing_information"])
    for r in rec["recommendations"]:
        for k in ("name", "reason", "evidence", "confidence", "priority", "human_confirmation", "source", "role"):
            assert k in r


def test_model_failure_is_visible_and_rules_still_work(settings):
    """A broken model path must show 'unavailable' with the error - never an empty or silent result."""
    from aeci_agent.dialogue.manager import ConversationManager
    from aeci_agent.services.lora_model import LoraServiceModel
    m = ConversationManager(settings)
    m.services.model_enabled = True
    m.services.model = LoraServiceModel(adapter_path="C:/does/not/exist")
    m.start()
    m.handle_caller_utterance("There is a fire in my kitchen and smoke everywhere.")
    rec = m.refresh_services(wait_for_model=True)
    assert rec["model"]["status"] == "unavailable" and "adapter_config.json" in rec["model"]["error"]
    assert rec["primary"] == "fire_rescue"
    assert all(r["source"] == "rule-based" and r["model_agreement"] == "model unavailable"
               for r in rec["recommendations"])


def test_human_confirmation_recorded_not_dispatched(manager, analyze):
    m, rec = run(manager, analyze, ["There is a fire in my kitchen and smoke everywhere."])
    m.confirm_escalation_by_human("tester")
    rec = m.refresh_services()
    assert rec["human_confirmed"] is True
    assert any("no external contact" in t.text for t in m.state.transcript if t.speaker == "system")


def test_conversation_unchanged_by_services(manager):
    """The service layer must not change what the agent says."""
    m = manager()
    t = m.handle_caller_utterance("I need a pizza. The address is House No. 681, Bengaluru. There are two of us.")
    assert t.question_id == "coded_check"

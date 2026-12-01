"""Regression: a father collapsed and has trouble breathing was labelled personal_safety / police by the model."""
import fusion_agent as FA
import incident_facts as IF
import question_planner as QP

TEXT = "मेरे घर में पापा अचानक से collapsed हो गये,और onenessसाँस लेने में तकलीफ हो रही हैं। मुझे help चाह"
TURNS = [{"speaker": "caller", "text": TEXT}]
EXT = {"emergency_type": "personal_safety", "severity": "high", "required_service": "police", "location": "home",
       "affected_people": [{"description": "caller's father", "evidence": "collapsed",
                           "conditions": [{"condition": "collapsed", "evidence": "से collapsed हो गये"}]}],
       "required_services": [{"service": "ambulance", "evidence": "collapsed", "reason": "collapsed"}]}


def _o():
    return IF.reconcile_incident(EXT, TURNS)


def test_asr_glued_word_does_not_hide_the_symptom():
    toks = [t for t, _, _ in IF.tokens("onenessसाँस लेने")]
    assert toks[:2] == ["oneness", "सांस"]
    assert any("breathing_difficulty" in m for m in _o()["emergency_validation"]["grounded_evidence"]["medical"])


def test_wrong_crime_label_is_corrected_from_the_callers_words():
    o = _o()
    assert o["emergency_type"] == "medical_emergency" and o["type_corrected"]["from"] == "personal_safety"
    assert o["incident_established"] is True and o["model_proposal"]["emergency_type"] == "personal_safety"
    assert o["required_service"] != "police"


def test_collapse_is_grounds_for_an_ambulance():
    assert [s["service"] for s in _o()["required_services"]] == ["ambulance"]


def test_police_without_a_described_crime_is_only_a_suggestion():
    f = FA.fuse(TEXT, _o(), {"recommended_service": "police", "service_scores": {"police": 0.96}})
    assert f["recommended_service"] == "ambulance"
    assert f["service_suggestion"]["service"] == "police" and "did not describe a crime" in f["service_suggestion"]["reason"]


def test_real_crime_calls_keep_personal_safety_and_police():
    for t in ["Someone is breaking into my house", "He is beating me, please send police", "Ek aadmi mujhe follow kar raha hai",
              "mere ghar mein chori ho gayi hai", "उसके पास चाकू है और वो मुझे धमकी दे रहा है"]:
        o = IF.reconcile_incident({"emergency_type": "personal_safety", "severity": "high", "required_service": "police"},
                                  [{"speaker": "caller", "text": t}])
        assert o["emergency_type"] == "personal_safety", t
        assert FA.fuse(t, o, {"recommended_service": "police"})["recommended_service"] == "police", t


def test_vague_call_with_a_crime_label_is_left_as_before():
    """'someone is outside, please help' is ambiguous (implicit-help territory); with no other evidence the label is not second-guessed."""
    o = IF.reconcile_incident({"emergency_type": "personal_safety", "severity": "high", "required_service": "police"},
                              [{"speaker": "caller", "text": "There is someone outside, please help me"}])
    assert o["emergency_type"] == "personal_safety" and "type_corrected" not in o


def test_planner_uses_the_corrected_type_and_does_not_re_ask_breathing():
    o = _o()
    r = QP.plan(o, TURNS)
    allq = r["next"] + r["later"]
    assert r["scenario"] == "medical_emergency"
    assert not any(q["slot"] in ("suspect", "weapon") for q in allq)
    assert not any(q["slot"] == "breathing" for q in allq)
    assert not any("the caller's" in q["text"] for q in allq) and any("your father" in q["text"] for q in allq)


def test_unknown_hazard_setting_does_not_invent_a_road_incident():
    import incident_facts as IF
    out = IF.build_narrative([], {"setting": "both"}, None, None, [], None)
    assert "Road/vehicle" not in out

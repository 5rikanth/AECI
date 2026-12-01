"""A caller's YES to a danger-polarity dispatcher question ("are you in danger?") is kept as conversational evidence and makes a
benign request (pizza order) suspicious context. It never sets an emergency type, severity or service. A yes to a
safe-polarity question ("are you safe?") means safe and is NOT an affirmation of danger."""
import sys

import pytest

import implicit_help_agent as I

sys.path.insert(0, "tests")


def turns(*pairs):
    return [{"speaker": "caller" if s == "C" else "dispatcher", "text": t} for s, t in pairs]


PIZZA = ("C", "मुझे मेरे घर पे एक pizza order का होना था।")


def test_pizza_then_yes_to_danger_is_flagged_for_dispatcher_review():
    r = I.analyze_conversation(turns(PIZZA, ("D", "are you in danger"), ("C", "Yes yes I am. I need a pizza for two people. ,,")))
    assert r["direct_help_affirmation"]["present"] is True
    assert "benign_pretext_request" in r["signals"] and r["suppressed"] == []
    a = I.adjudicate(r, incident_confirmed=False)
    assert a["classification"] == "possible_ambiguous_request" and a["dispatcher_review_warranted"] is True
    assert a["dispatcher_message"] == I.AMBIGUOUS_MESSAGE
    assert a["confirmed_emergency_evidence"] is False


def test_the_affirmation_records_question_and_answer():
    r = I.analyze_conversation(turns(("D", "Are you in danger?"), ("C", "Yes, I'd like a pizza please")))
    ev = r["direct_help_affirmation"]["evidence"][0]
    assert ev["question"].lower().startswith("are you in danger") and "pizza" in ev["answer"].lower()


@pytest.mark.parametrize("q,a", [
    ("Are you in trouble?", "Haan, ek pizza bhej do"),
    ("Is someone hurting you?", "Yes. I want to order a pizza"),
    ("क्या आप खतरे में हैं", "हाँ, मुझे पिज़्ज़ा चाहिए"),
    ("Aap khatre mein hain?", "Haan, ek pizza chahiye"),
])
def test_other_phrasings_and_languages(q, a):
    r = I.analyze_conversation(turns(("D", q), ("C", a)))
    assert r["direct_help_affirmation"]["present"] is True
    assert I.adjudicate(r, False)["classification"] == "possible_ambiguous_request"


def test_yes_to_a_SAFE_polarity_question_is_not_danger():
    for q in ("Are you safe?", "Is everything okay?", "Are you alright?", "Do you feel safe?"):
        r = I.analyze_conversation(turns(("D", q), ("C", "Yes, I want to order a pizza")))
        assert r["direct_help_affirmation"]["present"] is False, q
        assert "benign_request_without_suspicious_context" in r["suppressed"], q
        assert I.adjudicate(r, False)["classification"] == "none", q


def test_no_to_danger_question_is_not_an_affirmation():
    r = I.analyze_conversation(turns(("D", "Are you in danger?"), ("C", "No, I just want a pizza")))
    assert r["direct_help_affirmation"]["present"] is False
    assert I.adjudicate(r, False)["classification"] == "none"


def test_pizza_without_a_danger_question_behaves_exactly_as_before_this_change():
    """Regression against the pre-change detector (copy kept in _backup_before_distress_vram/)."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("ih_before", os.path.join("_backup_before_distress_vram", "implicit_help_agent.py"))
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    for t in (turns(("D", "What is your emergency?"), ("C", "I want to order a pizza")),
              turns(("D", "Do you need help?"), ("C", "Yes jaldi")),
              turns(("D", "Are you safe?"), ("C", "Yes, a pizza please")),
              turns(PIZZA)):
        new_r, old_r = I.analyze_conversation(t), old.analyze_conversation(t)
        for k in ("signals", "level", "implicit_help_score", "suppressed", "ambiguous_help_pattern"):
            assert new_r[k] == old_r[k], (t, k)
        assert new_r["direct_help_affirmation"]["present"] == old_r["direct_help_affirmation"]["present"]


def test_real_incident_with_yes_to_danger_stays_confirmed_not_ambiguous():
    r = I.analyze_conversation(turns(("D", "Are you in danger?"), ("C", "Yes there is a fire in my building, please hurry")))
    a = I.adjudicate(r, incident_confirmed=True)
    assert a["classification"] == "confirmed_emergency_evidence" and a["dispatcher_message"] is None


def test_help_need_keeps_its_own_unchanged_path():
    r = I.analyze_conversation(turns(("D", "Do you need help?"), ("C", "Yes jaldi")))
    assert r["direct_help_affirmation"]["present"] is True
    assert not any(p.search("do you need help") for p in I.DANGER_Q)     # not routed through the new danger path


def test_weights_and_thresholds_untouched():
    assert I.SIGNAL_WEIGHTS["benign_pretext_request"] == 0.25 and (I.STRONG_AT, I.MODERATE_AT) == (65, 40)


def test_session_flags_review_but_sets_no_type_severity_or_service():
    """The extractor proposes an ambulance emergency (as the real model did); grounding rejects it, because the caller never
    described any medical event, and the call is still flagged for the dispatcher."""
    import copy
    from aeci_pipeline import AECIPipeline
    from emergency_processor import _normalize
    from fakes import FakeASR, FakeExtractor, FakeService
    from incident_session import IncidentSession
    from service_merge import merge_services
    raw = {"emergency_type": "medical_emergency", "severity": "medium", "required_service": "ambulance", "location": "home",
           "injuries": None, "people_involved": None, "additional_information": None, "affected_people": [],
           "required_services": [{"service": "ambulance", "reason": "model guess", "evidence": "एक pizza order का होना था।"}]}

    class Ext(FakeExtractor):
        def extract(self, transcript):
            return _normalize(copy.deepcopy(raw), transcript)

    class Svc(FakeService):
        def recommend(self, transcript, extraction):
            return dict(super().recommend(transcript, extraction), **merge_services(extraction, "unknown"), adapter_label="unknown")

    pipe = AECIPipeline(asr_agent=FakeASR(), extractor=Ext(), service_agent=Svc(), enable_acoustic=False, verbose=False)
    pipe.load_all()
    s = IncidentSession(pipe, save=False)
    s.add_typed_dialogue("C: मुझे मेरे घर पे एक pizza order का होना था।\nD: are you in danger\nC: Yes yes I am. I need a pizza for two people. ,,")
    f = s.result["final"]
    assert f["incident_established"] is False and f["emergency_type"] == "unknown" and f["severity"] == "unknown"
    assert not f["required_services"]
    assert f["help_assessment"]["classification"] == "possible_ambiguous_request"
    assert f["help_assessment"]["dispatcher_review_warranted"] is True
    assert f["help_assessment"]["confirmed_emergency_evidence"] is False
    assert any("ambiguous request" in line.lower() for line in f["dispatcher_support"])

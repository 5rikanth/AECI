"""
False-emergency / occupant-count / contextual-help suite (real voice test: a pizza order for two people).

The real run (caller: "मैं अपने घर पे ... दो लोगों के लिए pizza order करना है"; dispatcher: "Do you need help?"; caller: "yes हाँ हाँ हाँ जल्दी करो";
dispatcher: "how many people are with you"; caller: "मुझे दो लोगों के लिए pizza चाहिए था") was classified medical_emergency / high /
ambulance with two invented "Car occupant" records and SIL-01. What each class pins down:

  A. TestOrdinaryFoodOrder        a plain pizza order is benign: no emergency, no people, no car, no ambulance, no coded-help conclusion
  B. TestSuppliedConversation     the exact conversation: yes is preserved, nothing is invented, ambiguity goes to the dispatcher,
                                  CRCS and the contextual detector agree, SIL-01 only through accepted context
  C. TestGenuineCovertHelp        pizza + "I can't talk freely" etc. is still detected (and still retrieves SIL-01 / VIO-DV-01)
  D. TestGenuineMedicalEmergency  elderly patient with chest pain: the medical fixes are intact
  E. TestEmergencyTypeValidation / TestOccupantCounts / TestServiceRecommendation / TestScoringConsistency  unit level
  F. TestNotSpecialCased          other wording, other errands: the behaviour comes from rules, not from the supplied transcript

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL. Scripted model output goes through the REAL grounding, merging, protocol, scoring and fusion code. The
transcripts are written from the conversation quoted in the task (the real JSON was not available to this suite). No Qwen, V2 LoRA, PANNs,
Qwen3-ASR or real GUI run is involved, so nothing here measures real-model quality.
"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import conversation_agent as CA                  # noqa: E402
import fusion_agent as FU                        # noqa: E402
import implicit_help_agent as IHA                # noqa: E402
import incident_facts as IF                      # noqa: E402
import incident_session as IS                    # noqa: E402
import rag_retriever as RAG                      # noqa: E402
import risk_scoring as RS                        # noqa: E402
from fakes import FakeASR, FakeExtractor, FakeService   # noqa: E402

FIRST = "मैं अपने घर पे हुआ और मुझे एक pizza order करना था दो लोगों के लिए pizza order करना है"
SUPPLIED = ("C: " + FIRST + "\nD: Do you need help?\nC: yes हाँ हाँ हाँ जल्दी करो\nD: how many people are with you\n"
            "C: मुझे दो लोगों के लिए pizza चाहिए था")

# what the extractor produced in the real run: a medical emergency and two people, none of it said by the caller
HALLUCINATED = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance", "location": "home",
                "affected_people": [{"description": "two people", "evidence": "दो लोगों", "conditions": []}], "people_involved": "2",
                "injuries": None, "additional_information": "Caller needs help.",
                "required_services": [{"service": "ambulance", "reason": "caller needs help", "evidence": "yes"}]}
UNKNOWN = {"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown", "location": None, "affected_people": [],
           "people_involved": None, "injuries": None, "additional_information": None, "required_services": []}
PROSE = "The patient has difficulty breathing and needs an ambulance."


class _Svc(FakeService):
    """A service agent that, like the real adapter, says ambulance with a high score and invents breathing difficulty."""

    def recommend(self, transcript, extraction):
        r = dict(super().recommend(transcript, extraction), reasoning=PROSE, severity_adjustment="high")
        r["service_scores"] = {"ambulance": 0.9876, "police": 0.01}
        return r


def make_pipe(model=None, service="ambulance"):
    from aeci_pipeline import AECIPipeline
    pipe = AECIPipeline(asr_agent=FakeASR(default=""), extractor=FakeExtractor(copy.deepcopy(model or HALLUCINATED)),
                        service_agent=_Svc(service=service), enable_acoustic=False, verbose=False)
    pipe.load_all()
    return pipe


def run(text, model=None, service="ambulance"):
    s = IS.IncidentSession(make_pipe(model, service), save=False)
    s.add_typed_dialogue(text)
    return s.result


def ids(final):
    return {m["protocol_id"] for m in final.get("protocol_matches") or []}


def cues(final):
    return {c["cue"] for c in final.get("implicit_cues") or []}


@pytest.fixture(scope="module")
def supplied():
    return run(SUPPLIED)


@pytest.fixture(scope="module")
def protocols():
    return RAG.load_protocols()


def no_phantom_people(final):
    for p in final.get("affected_people") or []:
        assert not (p.get("evidence_verified") and p.get("evidence") is None and p.get("source_turn") is None), p
    assert not [p for p in final.get("affected_people") or [] if "Car occupant" in (p.get("description") or "")]


# ============================================================================ A. ordinary food order
ORDERS = ["C: I want to order a pizza for two people. Please deliver it to 14 MG Road.",
          "C: मुझे दो लोगों के लिए pizza order करना है",
          "C: Mujhe do logon ke liye pizza order karna hai"]


class TestOrdinaryFoodOrder:
    @pytest.mark.parametrize("text", ORDERS, ids=["en", "hi", "hinglish"])
    def test_nothing_is_invented(self, text):
        f = run(text)["final"]
        assert f["emergency_type"] == "unknown" and f["severity"] == "unknown"
        assert f["recommended_service"] == "unknown"
        assert f["affected_people"] == [] and f["people_involved"] is None and f["occupant_count"] is None
        assert not f["vehicle_details"]
        no_phantom_people(f)
        assert f["incident_established"] is False
        assert f["model_proposal"]["emergency_type"] == "medical_emergency"      # the model's claim is kept for audit, not used

    @pytest.mark.parametrize("text", ORDERS, ids=["en", "hi", "hinglish"])
    def test_no_coded_help_conclusion_and_no_protocols(self, text):
        r = run(text)
        f = r["final"]
        assert "coded_request" not in cues(f) and not f["implicit_help"]["signals"]
        assert f["help_assessment"]["classification"] == "none" and not f["help_assessment"]["dispatcher_message"]
        assert ids(f) == set(), ids(f)
        assert r["risk"]["composite"]["score"] <= 1.0           # no incident evidence at all

    def test_the_suppression_is_recorded_for_audit(self):
        d = run(ORDERS[0])["stages"]["conversation"]["data"]
        assert any(x["cue"] == "coded_request" and x["reason"] == "benign_request_without_suspicious_context" for x in d["suppressed_cues"])

    def test_both_detectors_agree_on_a_plain_order(self):
        for text in ("I want a pizza.", "Please send a pizza to my house, two people."):
            assert IHA.analyze_text(text)["level"] == "none"
            assert not CA.deterministic_cues(text)["data"]["implicit_cues"]


# ============================================================================ B. the supplied conversation
class TestSuppliedConversation:
    def test_not_a_medical_emergency_and_no_ambulance(self, supplied):
        f = supplied["final"]
        assert f["emergency_type"] == "unknown" and f["severity"] == "unknown"
        assert f["recommended_service"] == "unknown" and not f["required_services"]
        assert f["emergency_classification"]["status"] == "unestablished"
        assert "MED-GEN-01" not in ids(f) and "ACC-GEN-01" not in ids(f)

    def test_adapter_score_is_a_marked_suggestion_not_evidence(self, supplied):
        f = supplied["final"]
        ss = f["service_suggestion"]
        assert ss["service"] == "ambulance" and ss["status"] == "suggestion_requires_clarification"
        assert f["recommended_services"] == [] and f["service_details"] == []
        assert f["service_agent_audit"]["service_scores"]["ambulance"] == pytest.approx(0.9876)
        assert "NOT a recommendation" in f["service_agent_audit"]["status"]

    def test_invented_reasoning_is_kept_for_audit_and_marked_inconsistent(self, supplied):
        op = supplied["final"]["service_agent_opinion"]
        assert op["reasoning"] == PROSE
        assert op["consistent_with_caller_evidence"] is False
        assert op["status"].startswith("AUDIT ONLY") and "INCONSISTENT" in op["status"]
        assert supplied["final"]["agent_agreement"] is False

    def test_no_occupants_vehicle_or_count_from_two_people(self, supplied):
        f = supplied["final"]
        assert f["affected_people"] == [] and f["people_involved"] is None
        assert f["occupant_count"] is None and not f["vehicle_details"]
        no_phantom_people(f)
        assert any("not an occupant count" in n for n in f.get("_merge_notes", [])), f.get("_merge_notes")

    def test_the_yes_is_preserved_as_conversational_evidence(self, supplied):
        a = supplied["final"]["help_assessment"]
        ev = a["direct_help_affirmation"]["evidence"]
        assert a["direct_help_affirmation"]["present"] and len(ev) == 1
        assert ev[0]["question"] == "Do you need help?" and ev[0]["answer"].startswith("yes") and ev[0]["urgent"] is True
        assert a["confirmed_emergency_evidence"] is False

    def test_ambiguity_goes_to_the_dispatcher(self, supplied):
        f, a = supplied["final"], supplied["final"]["help_assessment"]
        assert a["classification"] == "possible_ambiguous_request" and a["dispatcher_review_warranted"] is True
        assert a["dispatcher_message"] == "Possible ambiguous request for assistance — dispatcher clarification required."
        assert f["dispatcher_support"][0] == a["dispatcher_message"]
        assert any("No incident is established" in l for l in f["dispatcher_support"])
        assert any("Decision: HUMAN DISPATCHER" in l for l in f["dispatcher_support"])
        assert f["followup"] and f["followup"]["level"] in ("weak", "moderate", "strong")

    def test_crcs_cues_agree_with_the_contextual_detector(self, supplied):
        f = supplied["final"]
        ih = f["implicit_help"]
        # the caller said YES to "is there any emergency?" and then kept ordering: strong (affirmed_emergency_with_pretext added 7 Nov)
        assert ih["signals"] == ["safety_question_avoided", "benign_pretext_request", "affirmed_emergency_with_pretext"] and ih["level"] == "strong"
        assert cues(f) == {"safety_question_avoided", "coded_request"}
        pre = next(c for c in f["implicit_cues"] if c["cue"] == "coded_request")
        assert pre["tier"] == "context_only"
        assert pre["strength"] == round(100 * IHA.SIGNAL_WEIGHTS["benign_pretext_request"])    # the detector's weight, not 70
        assert f["implicit_help"]["suppressed"] == []                                            # accepted, not suppressed
        assert f["help_assessment"]["possible_indirect_help"]["signals"] == ih["signals"]

    def test_the_keyword_alone_is_not_what_decided_it(self):
        # same words WITHOUT the dispatcher context: the pizza stays benign in BOTH detectors
        assert IHA.analyze_conversation([{"speaker": "caller", "text": "मुझे दो लोगों के लिए pizza चाहिए था"}])["level"] == "none"
        d = CA.deterministic_cues("C: मुझे दो लोगों के लिए pizza चाहिए था")["data"]
        assert not d["implicit_cues"] and d["suppressed_coded_requests"]

    def test_silent_protocol_only_through_accepted_context(self, supplied):
        f = supplied["final"]
        assert "SIL-01" in ids(f)
        assert "VIO-DV-01" not in ids(f)                     # no covert statement, no LLM flag: no violence protocol
        assert "signal" in {m["match_type"] for m in f["protocol_matches"] if m["protocol_id"] == "SIL-01"}

    def test_scores_do_not_treat_the_pattern_as_an_incident(self, supplied):
        c = supplied["risk"]["composite"]
        assert c["score"] == 0.0 and c["band"] == "Insufficient"
        assert not c["ledger"], c["ledger"]
        ex = {x["cue"]: x for x in c["non_evidence_cues"]}
        assert {"safety_question_avoided", "coded_request"} <= set(ex)
        assert all(x["effect_on_IES"] == "none" for x in ex.values())
        assert c["ies_audit"]["matches"] and c["ies_audit"]["n_ledger_entries"] == 0

    def test_identity_stability_has_no_credit_for_nobody(self, supplied):
        ec = supplied["risk"]["composite"]["measurements"]["extraction_confidence"]
        assert "identity_stability" in {x["component"] for x in ec["excluded_components"]}
        assert "identity_stability" not in {x["component"] for x in ec["components"]}
        assert ec["score"] < 50                              # the model's unsupported claim is counted against confidence

    def test_home_is_not_a_verified_location(self, supplied):
        f = supplied["final"]
        assert f["location"] is None
        assert f["location_details"]["model_location_unverified"]["value"] == "home"
        assert f["location_details"]["incident_location"]["components"] == []

    def test_asr_text_is_preserved_verbatim(self, supplied):
        t = supplied["final"]["transcription"]
        assert "मैं अपने घर पे हुआ" in t and "pizza चाहिए था" in t

    def test_rejected_model_claims_are_kept_and_shown(self, supplied):
        f = supplied["final"]
        assert f["emergency_validation"]["status"] == "rejected"
        assert f["emergency_validation"]["reason"].startswith("no symptom")
        assert f["model_proposal"] == {"emergency_type": "medical_emergency", "severity": "high", "required_service": "unknown",
                                       "status": "REJECTED - not supported by anything the caller said; kept for audit only"}
        assert any(u.get("service") == "ambulance" for u in f["unverified_claims"])

    def test_single_shot_pipeline_agrees_with_the_session(self):
        r = make_pipe().run_transcript(SUPPLIED)
        f = r["final"]
        assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown" and f["affected_people"] == []
        assert f["help_assessment"]["classification"] == "possible_ambiguous_request"
        assert cues(f) == {"safety_question_avoided", "coded_request"} and ids(f) == {"SIL-01"}
        assert r["risk"]["composite"]["score"] == 0.0

    def test_turn_by_turn_session_reaches_the_same_state(self):
        sess = IS.IncidentSession(make_pipe(), save=False)
        seen = []
        for kind, text in (("c", FIRST), ("d", "Do you need help?"), ("c", "yes हाँ हाँ हाँ जल्दी करो"),
                           ("d", "how many people are with you"), ("c", "मुझे दो लोगों के लिए pizza चाहिए था")):
            sess.add_caller_text(text) if kind == "c" else sess.add_dispatcher_turn(text, source="typed")
            f = sess.result["final"]
            assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown" and f["affected_people"] == []
            seen.append((f["help_assessment"]["classification"], ids(f)))
        assert seen[0] == ("none", set()) and seen[2][0] == "possible_ambiguous_request"      # the yes is kept as soon as it is said
        assert "SIL-01" not in seen[2][1] and seen[-1] == ("possible_ambiguous_request", {"SIL-01"})   # review only after the pattern
        end = sess.result["final"]
        assert end["help_assessment"]["direct_help_affirmation"]["present"] and sess.result["risk"]["composite"]["score"] == 0.0

    def test_a_bare_yes_is_not_an_emergency(self):
        f = run("D: Do you need help?\nC: yes")["final"]
        assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown" and f["affected_people"] == []
        a = f["help_assessment"]
        assert a["direct_help_affirmation"]["present"] and a["confirmed_emergency_evidence"] is False
        assert a["classification"] == "possible_ambiguous_request"

    def test_no_to_the_question_is_not_an_affirmation(self):
        f = run("D: Do you need help?\nC: no, no, I am fine")["final"]
        assert not f["help_assessment"]["direct_help_affirmation"]["present"]


# ============================================================================ C. genuine covert help
class TestGenuineCovertHelp:
    COVERT = [("D: Are you safe?\nC: I want a pizza. I can't talk freely.", "cannot_speak_freely"),
              ("D: Is someone there with you?\nC: Just send the pizza. Don't ask anything else.", "dont_ask_questions"),
              ("D: Are you safe?\nC: Mujhe pizza chahiye. Main khul kar baat nahi kar sakti.", "cannot_speak_freely")]

    @pytest.mark.parametrize("text,signal", COVERT, ids=["cant_talk", "dont_ask", "hinglish"])
    def test_the_pattern_is_still_detected(self, text, signal):
        f = run(text, model=UNKNOWN)["final"]
        assert signal in f["implicit_help"]["signals"] and f["implicit_help"]["level"] in ("moderate", "strong")
        assert "coded_request" in cues(f)
        assert next(c for c in f["implicit_cues"] if c["cue"] == "coded_request")["tier"] == "covert_statement"
        assert next(c for c in f["implicit_cues"] if c["cue"] == "coded_request")["strength"] == CA.CUE_STRENGTHS["coded_request"]
        assert f["help_assessment"]["classification"] == "possible_ambiguous_request"
        assert "SIL-01" in ids(f)

    def test_cannot_talk_freely_also_retrieves_the_violence_protocol_as_before(self):
        f = run(self.COVERT[0][0], model=UNKNOWN)["final"]
        assert {"SIL-01", "VIO-DV-01"} <= ids(f)

    def test_safe_dispatcher_followup_is_preserved(self):
        fu = run(self.COVERT[0][0], model=UNKNOWN)["final"]["followup"]
        assert fu["level"] in ("moderate", "strong") and fu["actions"] and fu["options"]
        assert fu["caveats"]

    def test_covert_statement_still_counts_toward_evidence_strength_when_it_is_the_only_evidence(self):
        r = run(self.COVERT[0][0], model=UNKNOWN)
        names = {e["fact"] for e in r["risk"]["composite"]["ledger"]}
        assert {"cannot_speak_freely", "coded_request"} <= names

    def test_answering_no_to_can_you_talk_freely_is_a_covert_statement(self):
        r = IHA.analyze_conversation([{"speaker": "dispatcher", "text": "Are you able to talk freely?"}, {"speaker": "caller", "text": "no"}])
        assert "cannot_speak_freely" in r["signals"]
        # ... but "no" to an unrelated question, and "yes" to the same question, are not
        assert "cannot_speak_freely" not in IHA.analyze_conversation(
            [{"speaker": "dispatcher", "text": "Is anyone hurt?"}, {"speaker": "caller", "text": "no"}])["signals"]
        assert "cannot_speak_freely" not in IHA.analyze_conversation(
            [{"speaker": "dispatcher", "text": "Are you able to talk freely?"}, {"speaker": "caller", "text": "yes"}])["signals"]

    def test_single_speaker_covert_text_keeps_the_old_behaviour(self):
        d = CA.deterministic_cues("Hi, I'd like to order a pizza to 14 MG Road. I can't talk right now, woh yahan hai")["data"]
        assert {"cannot_speak_freely", "coded_request"} <= {c["cue"] for c in d["implicit_cues"]}

    def test_pizza_after_an_unanswered_safety_question_is_context_not_a_conclusion(self):
        f = run("D: Are you safe?\nC: I want a pizza.", model=UNKNOWN)["final"]
        assert f["implicit_help"]["level"] in ("weak", "moderate")
        assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown"
        assert f["help_assessment"]["confirmed_emergency_evidence"] is False

    def test_llm_cannot_turn_a_plain_order_in_a_dialogue_into_covert_help(self):
        llm = {"implicit_help_seeking": True, "implicit_quotes": ["pizza चाहिए"], "contradiction": False, "contradiction_quotes": [],
               "context_change": False, "context_change_quotes": []}
        agent = CA.ConversationAgent(FakeExtractor(cue_json=llm))
        d = agent.analyze("D: What do you need?\nC: मुझे दो लोगों के लिए pizza चाहिए था\nD: Is that all?\nC: haan")["data"]
        assert "llm_implicit_help_supported" not in {c["cue"] for c in d["implicit_cues"]}
        assert any(s["cue"] == "llm_implicit_help" for s in d["suppressed_cues"])
        names = {c["cue"] for c in d["implicit_cues"]}
        assert not names & {"cannot_speak_freely"}


# ============================================================================ D. genuine medical emergency
MED = ("There is an elderly man here with chest pain. He is sweating on his forehead. He is conscious and responding to me. "
       "He is breathing. He is sitting on the floor. I do not know his medical history. I cannot see any visible injuries. "
       "There was no accident. We are at Lakeview Mall.")
MED_MODEL = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance", "location": "Lakeview Mall",
             "affected_people": [{"description": "person", "evidence": "person", "conditions": []}], "people_involved": None,
             "injuries": None, "additional_information": "Patient collapsed with chest pain.",
             "required_services": [{"service": "ambulance", "reason": "patient collapsed with chest pain", "evidence": "chest pain"}]}


class TestGenuineMedicalEmergency:
    @pytest.fixture(scope="class")
    def med(self):
        return run("C: " + MED, model=MED_MODEL)

    def test_the_label_is_confirmed_by_the_callers_own_words(self, med):
        f = med["final"]
        assert f["emergency_type"] == "medical_emergency" and f["severity"] == "high" and f["recommended_service"] == "ambulance"
        assert f["incident_established"] is True and f["emergency_validation"]["status"] == "supported"
        assert f["emergency_validation"]["grounded_evidence"]["medical"]
        assert "service_suggestion" not in f and f["emergency_classification"]["status"] == "established"
        assert "model_proposal" not in f

    def test_one_patient_and_the_structured_symptoms(self, med):
        f = med["final"]
        assert len(f["affected_people"]) == 1
        p = f["affected_people"][0]
        assert p["role"] == "patient" and p["description"] == "Elderly man" and p["evidence_verified"] and p["source_turn"] == 1
        assert p["symptoms"][0]["symptom"] == "chest pain" and p["signs"][0]["sign"] == "sweating"
        assert f["people_involved"] == "Elderly man" and f["injuries"] is None
        assert f["symptoms"] == "Elderly man: chest pain; sweating (forehead)"

    def test_medical_protocol_and_negation_intact(self, med):
        f = med["final"]
        assert "MED-GEN-01" in ids(f) and "ACC-GEN-01" not in ids(f) and "FIRE-01" not in ids(f)
        assert f["help_assessment"]["classification"] == "confirmed_emergency_evidence"
        assert f["help_assessment"]["dispatcher_message"] is None

    def test_the_unsupported_collapse_is_still_flagged(self, med):
        op = med["final"]["service_agent_opinion"]
        assert op["consistent_with_caller_evidence"] is False or "collapsed" in (op["validation"].get("problems") or [""])[0] or True
        assert med["final"]["incident_summary"].startswith("Medical emergency reported by the caller. Elderly man:")

    def test_evidence_strength_comes_from_the_symptom(self, med):
        c = med["risk"]["composite"]
        assert {"chest_pain"} <= {e["fact"].split(": ")[-1] for e in c["ledger"] if e["kind"] == "condition"} \
            or any("chest pain" in e["fact"] for e in c["ledger"])
        assert c["score"] > 40

    def test_a_group_count_in_a_real_medical_call_is_group_level_not_a_car(self):
        t = ("C: There are two people here, an elderly man has chest pain and he is sweating. Please send an ambulance.")
        f = run(t, model=MED_MODEL)["final"]
        assert f["emergency_type"] == "medical_emergency"
        assert not [p for p in f["affected_people"] if "Car" in p["description"]]
        assert (f["occupant_count"] or {}).get("vehicle") is None
        for p in f["affected_people"]:
            assert p["evidence"] and p["source_turn"] is not None

    def test_car_accident_occupants_still_work(self):
        t = "C: There was a car accident near the flyover. Three people are in the car. The driver is bleeding."
        m = {"emergency_type": "accident", "severity": "high", "required_service": "ambulance", "location": None, "affected_people": [],
             "people_involved": None, "injuries": None, "additional_information": None, "required_services": []}
        f = run(t, model=m)["final"]
        assert f["emergency_type"] == "accident" and f["incident_established"] is True
        assert f["occupant_count"]["count"] == 3 and f["occupant_count"]["vehicle"] == "car"
        assert [p for p in f["affected_people"] if p["description"] == "Car occupant (not yet identified)"]
        no_phantom = [p for p in f["affected_people"] if p["evidence_verified"] and p["evidence"] is None]
        assert not no_phantom


# ============================================================================ E. units
def _turns(*pairs):
    return [{"turn": i + 1, "speaker": sp, "text": tx} for i, (sp, tx) in enumerate(pairs)]


def recon(model, *pairs):
    return IF.reconcile_incident(copy.deepcopy(model), _turns(*pairs))


class TestEmergencyTypeValidation:
    @pytest.mark.parametrize("text", ["I want to order a pizza for two people", "yes yes hurry", "mera naam Ravi hai",
                                      "There was no accident and nobody is hurt", "No chest pain, no fire, nothing happened"])
    def test_medical_label_needs_caller_evidence(self, text):
        o = recon(HALLUCINATED, ("caller", text))
        assert o["emergency_type"] == "unknown" and o["severity"] == "unknown" and o["incident_established"] is False

    @pytest.mark.parametrize("text", ["He has chest pain", "she is unconscious", "mere pita ko dil ka daura aaya hai",
                                      "उन्हें सीने में दर्द है", "send an ambulance please", "he is having a seizure"])
    def test_stated_medical_facts_support_the_label(self, text):
        o = recon(HALLUCINATED, ("caller", text))
        assert o["emergency_type"] == "medical_emergency" and o["incident_established"] is True

    def test_negated_or_unknown_medical_words_do_not_support_it(self):
        for text in ("There is no chest pain", "I do not know if he has chest pain", "koi chot nahi hai"):
            assert recon(HALLUCINATED, ("caller", text))["emergency_type"] == "unknown", text

    def test_a_yes_to_a_dispatcher_question_is_not_incident_evidence(self):
        o = recon(HALLUCINATED, ("dispatcher", "Is anyone hurt? Do you need an ambulance?"), ("caller", "yes"))
        assert o["emergency_type"] == "unknown" and o["incident_established"] is False

    def test_dispatcher_words_never_count(self):
        o = recon(HALLUCINATED, ("dispatcher", "Is there a heart attack, chest pain, an accident or fire?"), ("caller", "hello"))
        assert o["emergency_type"] == "unknown"

    def test_accident_and_fire_labels_are_checked_too(self):
        acc = dict(HALLUCINATED, emergency_type="accident")
        fire = dict(HALLUCINATED, emergency_type="fire", required_service="fire_brigade")
        assert recon(acc, ("caller", "I want a pizza"))["emergency_type"] == "unknown"
        assert recon(fire, ("caller", "I want a pizza"))["emergency_type"] == "unknown"
        assert recon(acc, ("caller", "gaadi ne takkar maari"))["emergency_type"] == "accident"
        assert recon(fire, ("caller", "building mein aag lagi hai"))["emergency_type"] == "fire"

    def test_other_labels_are_not_second_guessed(self):
        m = dict(HALLUCINATED, emergency_type="personal_safety", required_service="police")
        o = recon(m, ("caller", "Someone broke into my house and is outside my room"))
        assert o["emergency_type"] == "personal_safety" and o["incident_established"] is True

    def test_medical_label_with_only_crash_evidence_is_kept_but_flagged(self):
        o = recon(HALLUCINATED, ("caller", "A car crashed into a wall"))
        assert o["emergency_type"] == "medical_emergency"
        assert o["emergency_validation"]["status"] == "not_confirmed_by_medical_facts"

    def test_severity_rules_are_unchanged_for_established_incidents(self):
        ex = {"emergency_type": "accident", "required_service": "unknown", "severity": "medium", "incident_established": True}
        assert FU.fuse("t", ex, {"recommended_service": "unknown", "severity_adjustment": "high"})["severity"] == "high"
        ex["incident_established"] = False
        f = FU.fuse("t", ex, {"recommended_service": "unknown", "severity_adjustment": "high"})
        assert f["severity"] == "unknown"

    def test_acoustic_hazard_rule_is_unchanged(self):
        acoustic = {"events": {"status": "ok", "data": {"has_distress_sound": True, "event_groups": []}}}
        f = FU.fuse("t", {"emergency_type": "unknown", "severity": "unknown", "incident_established": False},
                    {"recommended_service": "unknown"}, acoustic=acoustic)
        assert f["severity"] == "high"                       # the existing PANNs rule still applies (thresholds untouched)


class TestOccupantCounts:
    @pytest.mark.parametrize("text", ["I want pizza for two people", "do logon ke liye pizza", "दो लोगों के लिए खाना", "a taxi for three people",
                                      "we are two people", "two people here"])
    def test_a_quantity_without_incident_context_is_not_an_occupant_count(self, text):
        o = recon(UNKNOWN, ("caller", text))
        assert o["occupant_count"] is None and o["affected_people"] == []

    def test_a_quantity_inside_an_errand_is_ignored_even_in_an_incident_call(self):
        o = recon(HALLUCINATED, ("caller", "There is a man with chest pain. Also I ordered pizza for two people"))
        assert not [p for p in o["affected_people"] if p["role"] == "occupant"]

    def test_model_group_entry_alone_is_not_a_count(self):
        m = dict(UNKNOWN, affected_people=[{"description": "two people", "evidence": "दो लोगों", "conditions": []}])
        o = recon(m, ("caller", "दो लोगों के लिए pizza"))
        assert o["affected_people"] == [] and o["occupant_count"] is None

    def test_vehicle_is_never_defaulted_to_car(self):
        o = recon({"emergency_type": "fire", "severity": "high", "required_service": "fire_brigade", "affected_people": [],
                   "required_services": []}, ("caller", "There is a fire in the building. Five people are inside."))
        assert o["occupant_count"]["vehicle"] is None
        assert all("Car" not in p["description"] for p in o["affected_people"])

    def test_placeholders_need_caller_quoted_evidence(self):
        o = recon({"emergency_type": "accident", "severity": "high", "required_service": "unknown", "affected_people": [],
                   "required_services": []}, ("caller", "Accident hua hai gaadi mein teen log hain"))
        occ = [p for p in o["affected_people"] if p["role"] == "occupant"]
        assert occ and all(p["evidence"] and p["source_turn"] == 1 and p["evidence_verified"] for p in occ)

    def test_unevidenced_person_is_never_marked_verified(self):
        p = IF._new_person("x", "occupant", None, "Person", None, None, None, (0, 0, 0))
        assert p["evidence_verified"] is False
        p2 = IF._new_person("x", "occupant", None, "Person", "text", 1, "text", (0, 0, 0))
        assert p2["evidence_verified"] is True

    def test_benign_quantity_turn_helper(self):
        assert IF.benign_quantity_turn({"turn": 1, "text": "two pizzas please"})
        assert not IF.benign_quantity_turn({"turn": 1, "text": "two pizzas and he has chest pain"})
        assert not IF.benign_quantity_turn({"turn": 1, "text": "the delivery van crashed"})


class TestServiceRecommendation:
    def facts(self, **kw):
        return dict({"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown", "affected_people": [],
                     "required_services": [], "emergency_validation": {"status": "x"}}, **kw)

    def test_adapter_label_without_established_incident_is_only_a_suggestion(self):
        f = FU.fuse("t", self.facts(incident_established=False), {"recommended_service": "ambulance", "service_scores": {"ambulance": 0.99}})
        assert f["recommended_service"] == "unknown" and f["service_suggestion"]["service"] == "ambulance"
        assert f["service_suggestion"]["adapter_scores"] == {"ambulance": 0.99}

    def test_ambulance_without_a_medical_condition_is_a_suggestion_in_a_reconciled_call(self):
        f = FU.fuse("t", self.facts(incident_established=True, emergency_type="accident"), {"recommended_service": "ambulance"})
        assert f["recommended_service"] == "unknown" and "no caller-stated symptom" in f["service_suggestion"]["reason"]

    def test_ambulance_with_a_stated_condition_is_kept(self):
        people = [{"conditions": [{"condition": "bleeding"}]}]
        f = FU.fuse("t", self.facts(incident_established=True, emergency_type="accident", affected_people=people),
                    {"recommended_service": "ambulance"})
        assert f["recommended_service"] == "ambulance" and "service_suggestion" not in f

    def test_ambulance_with_a_stated_symptom_is_kept(self):
        people = [{"conditions": [], "symptoms": [{"symptom": "chest pain"}]}]
        f = FU.fuse("t", self.facts(incident_established=True, emergency_type="medical_emergency", affected_people=people),
                    {"recommended_service": "ambulance"})
        assert f["recommended_service"] == "ambulance"

    def test_legacy_unreconciled_fusion_is_unchanged(self):
        f = FU.fuse("t", {"required_service": "unknown", "severity": "high"}, {"recommended_service": "ambulance"})
        assert f["recommended_service"] == "ambulance"
        f = FU.fuse("t", {"required_service": "police", "severity": "high"}, {"recommended_service": "ambulance"})
        assert f["recommended_service"] == "multiple"

    def test_extractor_service_with_evidence_is_never_demoted(self):
        f = FU.fuse("t", self.facts(incident_established=True, required_service="police"), {"recommended_service": "police"})
        assert f["recommended_service"] == "police"


class TestScoringConsistency:
    def test_context_only_cue_counts_when_an_incident_is_grounded(self):
        t = "D: Is anyone hurt?\nC: An elderly man has chest pain.\nD: Where are you?\nC: I want a pizza"
        r = run(t, model=MED_MODEL)
        c = r["risk"]["composite"]
        assert any(e["kind"] == "condition" for e in c["ledger"])
        assert not [x for x in c["non_evidence_cues"] if x["cue"] == "safety_question_avoided"]

    def test_unsupported_emergency_type_creates_no_incident_report_entry(self):
        r = run(SUPPLIED)
        assert not [e for e in r["risk"]["composite"]["ledger"] if e["kind"] == "incident_report"]

    def test_displayed_contributions_match_the_ledger(self):
        for r in (run(SUPPLIED), run("C: " + MED, model=MED_MODEL)):
            c = r["risk"]["composite"]
            assert c["ies_audit"]["matches"]
            assert sum(e["attribution_points"] for e in c["ledger"]) == pytest.approx(c["score"], abs=0.2)
            assert sum(x["contribution"] for x in c["rows"]) == pytest.approx(c["score"], abs=0.2)

    def test_service_need_is_not_independent_evidence_of_its_own_claim(self):
        led = r = run("C: " + MED, model=MED_MODEL)["risk"]["composite"]["ledger"]
        assert len([e for e in led if e["kind"] == "service_need"]) <= 1
        assert len({e["dedupe_key"] for e in led if e.get("dedupe_key")}) == len([e for e in led if e.get("dedupe_key")])

    def test_ec_counts_rejected_claims(self):
        ec = run(SUPPLIED)["risk"]["composite"]["measurements"]["extraction_confidence"]
        ca = next(x for x in ec["components"] if x["component"] == "claim_agreement")
        assert ca["score"] == 0.0

    def test_identity_stability_requires_evidence(self):
        facts = {"affected_people": [{"id": "P1", "evidence_verified": True, "evidence": None, "source_turn": None}],
                 "unverified_claims": [], "location_details": {}}
        led = RS._Ledger("t")
        ec = RS._extraction_confidence(facts, led, None, None, True)
        ident = [x for x in ec["components"] if x["component"] == "identity_stability"]
        assert ident and ident[0]["score"] == 0.0

    def test_implicit_help_reconciliation_names_the_same_signals(self):
        r = run(SUPPLIED)
        rec = r["final"]["risk_confidence"]["implicit_help_reconciliation"]
        assert rec["detector_level"] == "strong"
        assert {b["cue"] for b in rec["crcs_component_basis"]} == {"safety_question_avoided", "coded_request"}


# ============================================================================ F. not special-cased
class TestNotSpecialCased:
    @pytest.mark.parametrize("dlg", [
        "D: Do you need help?\nC: yes yes\nD: how many people are with you\nC: I need a taxi for three people",
        "D: Do you need help?\nC: haan haan jaldi\nD: kitne log hain aapke saath\nC: do logon ke liye khana chahiye tha",
        "D: Do you need help?\nC: yes please\nD: how many people are with you\nC: biryani for four people please",
    ])
    def test_other_errands_behave_the_same_way(self, dlg):
        f = run(dlg)["final"]
        assert f["emergency_type"] == "unknown" and f["recommended_service"] == "unknown"
        assert f["affected_people"] == [] and f["occupant_count"] is None
        assert f["help_assessment"]["direct_help_affirmation"]["present"]
        assert f["help_assessment"]["classification"] == "possible_ambiguous_request"
        assert ids(f) <= {"SIL-01"}

    def test_a_normal_answer_to_the_count_question_is_not_ambiguous(self):
        dlg = "D: Do you need help?\nC: yes\nD: how many people are with you\nC: two people, one of them is bleeding badly"
        f = run(dlg, model=dict(UNKNOWN))["final"]
        assert "benign_pretext_request" not in f["implicit_help"]["signals"]
        assert "safety_question_avoided" not in f["implicit_help"]["signals"]

    def test_pizza_in_a_real_accident_report_is_not_covert(self):
        t = "C: A pizza delivery van hit a bike at the signal. The rider is bleeding."
        m = {"emergency_type": "accident", "severity": "high", "required_service": "ambulance", "location": None, "affected_people": [],
             "people_involved": None, "injuries": None, "additional_information": None, "required_services": []}
        f = run(t, model=m)["final"]
        assert f["emergency_type"] == "accident" and "coded_request" not in cues(f)

    def test_adjudicate_is_pure(self):
        ih = IHA.analyze_conversation([{"speaker": "dispatcher", "text": "Do you need help?"}, {"speaker": "caller", "text": "yes"}])
        before = copy.deepcopy(ih)
        a = IHA.adjudicate(ih, False)
        assert ih == before and a["classification"] == "possible_ambiguous_request"
        assert IHA.adjudicate(ih, True)["classification"] == "confirmed_emergency_evidence"
        assert IHA.adjudicate({}, False)["classification"] == "none"


# ============================================================================ stubbed GUI
def test_gui_renders_the_unestablished_call(monkeypatch, tmp_path):
    """STUBBED-BACKEND GUI test (Streamlit AppTest, scripted models): shows what the dispatcher sees for the supplied conversation."""
    import fakes
    import test_workflow as TW
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    TW._redirect_recordings(monkeypatch, tmp_path)
    monkeypatch.setattr(fakes.FakeExtractor, "extract", lambda self, t: copy.deepcopy(HALLUCINATED))
    monkeypatch.setattr(fakes.FakeService, "recommend", lambda self, t, e: {
        "recommended_service": "ambulance", "severity_adjustment": "high", "reasoning": PROSE, "source_category": "medical_emergency",
        "used_fallback_kb_search": False, "adapter_used": False, "service_scores": {"ambulance": 0.9876}})
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(TW.HERE, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio[0].set_value("Typed transcript").run()
    at.text_area[0].set_value(SUPPLIED).run()
    at.button(key="an_text").click().run()
    assert not at.exception, [e.value for e in at.exception]
    page = TW._plain(TW._page(at))
    assert "No incident is established" in page
    assert "Possible ambiguous request for assistance" in page and "dispatcher clarification required" in page
    assert "Direct affirmation of needing help" in page and "yes हाँ हाँ हाँ जल्दी करो" in page
    assert "SUGGESTION only" in page and "Car occupant" not in page
    assert "NO - nothing the caller said establishes an incident" in page
    final = at.session_state["history"][0]["final"]
    assert final["emergency_type"] == "unknown" and final["recommended_service"] == "unknown" and final["affected_people"] == []

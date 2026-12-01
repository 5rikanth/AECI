"""
Medical-emergency suite (real voice-only test: one elderly man, chest pain, sweating, conscious, breathing, sitting on the floor).

What the real run got wrong, and what each class below pins down:

  1. people_involved = null / affected_people = [] / "person: not found"        -> TestPatientIdentification
  2. nothing structured: chest pain, sweating, consciousness, breathing, ...      -> TestStructuredMedicalFacts
  3. summary "Road/vehicle incident."                                             -> TestIncidentSummary
  4. service-agent prose said "collapsed" (caller: "sitting on the floor")        -> TestServiceAgentValidation
  5. "There was no accident." still retrieved ACC-GEN-01                          -> TestNegatedProtocolRetrieval
  6. mis-heard place name, missing location detail                                -> TestAsrAndLocationPreservation
  7. IES / EC after the fix                                                       -> TestCrcsAfterExtraction
  8. English, Hindi and Hinglish; accident / fire / rescue behaviour unchanged    -> TestLanguages, TestExistingBehaviourUnchanged

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL. The transcripts are written from the facts the caller reported (the JSON itself was not
available to this suite); scripted model output goes through the REAL grounding, merging, protocol, scoring and fusion code.
No Qwen, V2 LoRA, PANNs, Qwen3-ASR or real GUI run is involved, so nothing here measures real-model quality.
"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aeci_config as C                          # noqa: E402
import asr_agent as AA                           # noqa: E402
import fusion_agent as FU                        # noqa: E402,F401
import incident_facts as IF                      # noqa: E402
import incident_session as IS                    # noqa: E402
import rag_retriever as RAG                      # noqa: E402
import risk_scoring as RS                        # noqa: E402
from fakes import FakeASR, FakeExtractor, FakeService   # noqa: E402

EN = ("There is an elderly man here with chest pain. He is sweating on his forehead. He is conscious and responding to me. "
      "He is breathing. He is sitting on the floor. I do not know his medical history. I cannot see any visible injuries. "
      "There was no accident. We are at Lakeview Mall.")
HI = ("यहाँ एक बुजुर्ग आदमी हैं, उन्हें सीने में दर्द है। उनके माथे पर पसीना आ रहा है। वे होश में हैं और मुझसे बात कर रहे हैं। "
      "वे सांस ले रहे हैं। वे फर्श पर बैठे हुए हैं। मुझे उनकी मेडिकल हिस्ट्री नहीं पता। मुझे कोई चोट नहीं दिख रही है। कोई एक्सीडेंट नहीं हुआ है।")
HG = ("Yahan ek bujurg aadmi hain, unhe seene mein dard hai. Unke maathe par pasina aa raha hai. Woh hosh mein hain aur mujhse baat kar rahe hain. "
      "Woh saans le rahe hain. Woh zameen par baithe hain. Mujhe unki medical history nahi pata. Mujhe koi chot nahi dikh rahi. "
      "Koi accident nahi hua hai.")

# what the extractor produced in the real run: no people, a bare "person", a prose claim the caller never made
MODEL = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance", "location": "Lakeview Mall",
         "affected_people": [{"description": "person", "evidence": "person", "conditions": []}], "people_involved": None,
         "injuries": None, "additional_information": "Patient collapsed with chest pain.",
         "required_services": [{"service": "ambulance", "reason": "patient collapsed with chest pain", "evidence": "chest pain"}]}
COLLAPSE_PROSE = "The patient collapsed and is experiencing chest pain, requiring an ambulance."


def turns_of(*texts, mode="typed"):
    return [{"turn": i + 1, "speaker": "caller", "text": t, "input_mode": mode} for i, t in enumerate(texts)]


def recon(text, model=None, mode="typed", prev=None):
    return IF.reconcile_incident(copy.deepcopy(model or MODEL), turns_of(text, mode=mode), prev=prev)


def patient(res):
    ps = [p for p in res["affected_people"] if p["role"] == "patient"]
    assert len(ps) == 1, res["affected_people"]
    return ps[0]


class _Svc(FakeService):
    def recommend(self, transcript, extraction):
        return dict(super().recommend(transcript, extraction), reasoning=COLLAPSE_PROSE, severity_adjustment="high")


def make_pipe(model=None):
    from aeci_pipeline import AECIPipeline
    pipe = AECIPipeline(asr_agent=FakeASR(default=""), extractor=FakeExtractor(copy.deepcopy(model or MODEL)),
                        service_agent=_Svc(service="ambulance"), enable_acoustic=False, verbose=False)
    pipe.load_all()
    return pipe


@pytest.fixture(scope="module")
def final_en():
    s = IS.IncidentSession(make_pipe(), save=False)
    s.add_typed_dialogue(EN)
    return s.result["final"]


@pytest.fixture(scope="module")
def protocols():
    return RAG.load_protocols()


def proto_ids(text, etype, protocols):
    return {m["protocol_id"] for m in RAG.match_protocols_audited(text, etype, protocols)[0]}


# ============================================================================ 1. patient identification
class TestPatientIdentification:
    @pytest.mark.parametrize("text", [EN, HI, HG], ids=["en", "hi", "hinglish"])
    def test_one_stable_patient_record_is_created(self, text):
        r = recon(text)
        p = patient(r)
        assert len(r["affected_people"]) == 1
        assert p["age_group"] == "elderly" and p["sex"] == "male" and p["description"] == "Elderly man"
        assert r["people_involved"] == "Elderly man"
        assert p["evidence_verified"] and p["source_turn"] == 1

    def test_the_bare_person_entry_is_the_patient_not_a_missing_claim(self):
        r = recon(EN)
        assert not any(u.get("claim") == "person" for u in r["unverified_claims"]), r["unverified_claims"]

    def test_no_second_record_when_the_model_also_proposes_the_man(self):
        m = copy.deepcopy(MODEL)
        m["affected_people"] = [{"description": "elderly man", "evidence": "elderly man", "conditions": [{"condition": "chest pain", "evidence": "chest pain"}]},
                                {"description": "one person", "evidence": None, "conditions": []}]
        r = recon(EN, m)
        assert len(r["affected_people"]) == 1 and patient(r)["symptoms"][0]["symptom"] == "chest pain"

    def test_id_is_stable_across_turns(self):
        prev, ids = None, set()
        t1 = "There is an elderly man here with chest pain. He is sweating on his forehead."
        t2 = "He is conscious and responding to me. He is sitting on the floor."
        for k, texts in enumerate([(t1,), (t1, t2)], 1):
            prev, _ = IS.merge_extractions(prev, copy.deepcopy(MODEL), turns=turns_of(*texts))
            ids.add(patient(prev)["id"])
        assert len(ids) == 1
        p = patient(prev)
        assert p["symptoms"] and p["signs"] and p["consciousness"]["status"] == "conscious" and p["position"]["value"] == "sitting on floor"

    def test_a_bare_man_or_person_is_not_invented_as_a_patient(self):
        r = recon("There was a man at the shop. A person called me.", model={"emergency_type": "unknown", "affected_people": []})
        assert not [p for p in r["affected_people"] if p["role"] == "patient"]

    def test_patient_word_alone_creates_an_unspecified_patient_that_merges_with_the_sexed_one(self):
        r = recon("The patient has chest pain. He is an elderly man.", model={"emergency_type": "medical_emergency", "affected_people": []})
        assert len([p for p in r["affected_people"] if p["role"] == "patient"]) == 1
        assert patient(r)["description"] == "Elderly man"

    def test_age_of_a_vehicle_role_stays_on_that_role(self):
        r = recon("The elderly driver has chest pain. Car accident.", model={"emergency_type": "accident", "affected_people": []})
        assert [p["role"] for p in r["affected_people"]] == ["driver"] and r["affected_people"][0]["age_group"] == "elderly"


# ============================================================================ 2. structured medical facts
class TestStructuredMedicalFacts:
    @pytest.mark.parametrize("text", [EN, HI, HG], ids=["en", "hi", "hinglish"])
    def test_every_supported_finding_is_its_own_field(self, text):
        p = patient(recon(text))
        assert p["age_group"] == "elderly"
        assert [s["symptom"] for s in p["symptoms"]] == ["chest pain"]
        assert [(s["sign"], s.get("location")) for s in p["signs"]] == [("sweating", "forehead")]
        assert p["consciousness"]["status"] == "conscious"
        assert p["responsiveness"]["status"] in ("responding", "talking")
        assert p["breathing"]["status"] == "breathing"
        assert p["position"]["value"] == "sitting on floor" if text == EN else p["position"]["value"].startswith("sitting on ")
        assert p["medical_history"]["status"] == "unknown"
        assert p["visible_injury"]["status"] == "none_reported"

    def test_symptoms_signs_consciousness_and_breathing_are_not_mixed(self):
        p = patient(recon(EN))
        assert all("sweat" not in s["symptom"] for s in p["symptoms"])
        assert all("chest" not in s["sign"] for s in p["signs"])
        assert "conscious" not in str(p["breathing"]) and "breath" not in str(p["consciousness"])

    def test_chest_pain_is_not_a_generic_injury(self):
        r = recon(EN)
        p = patient(r)
        concepts = {c for cd in p["conditions"] for c in IF.concepts_in(cd["condition"])}
        assert "chest_pain" in concepts and not concepts & {"injured", "bleeding", "pain"}
        assert "chest_pain" not in IF.INJURY_CONCEPTS and "chest_pain" in IF.CLAIM_CONCEPTS
        assert r["injuries"] is None, "a symptom must not be reported as an injury"
        assert r["symptoms"] == "Elderly man: chest pain; sweating (forehead)"

    def test_no_visible_injury_is_stated_not_inferred_to_be_an_injury(self):
        p = patient(recon(EN))
        assert not any(set(IF.concepts_in(c["condition"])) & {"injured", "bleeding", "burn", "fracture"} for c in p["conditions"])

    def test_medical_history_unknown_is_not_condition_unknown(self):
        p = patient(recon(EN))
        assert p["medical_history"]["status"] == "unknown" and "medical_status_unknown" not in p

    def test_not_breathing_is_kept_distinct_and_serious(self):
        p = patient(recon("An elderly man is on the floor. He is not breathing.", model={"emergency_type": "medical_emergency", "affected_people": []}))
        assert p["breathing"]["status"] == "not_breathing"
        assert any(c["condition"] == "not breathing" for c in p["conditions"])

    def test_negated_and_unknown_symptoms_are_not_recorded_as_present(self):
        p = patient(recon("An elderly man is sitting here. He does not have chest pain. I don't know if he is sweating.",
                          model={"emergency_type": "medical_emergency", "affected_people": []}))
        assert not p.get("symptoms") and not p.get("signs")
        assert p["denied_symptoms"][0]["symptom"] == "chest pain" and p["symptoms_unknown"][0]["symptom"] == "sweating"

    def test_the_caller_own_symptom_is_not_the_patients(self):
        p = patient(recon("There is an elderly man with chest pain. I am sweating too and I am scared.",
                          model={"emergency_type": "medical_emergency", "affected_people": []}))
        assert not p.get("signs")

    def test_later_turn_updates_consciousness(self):
        prev, _ = IS.merge_extractions(None, copy.deepcopy(MODEL), turns=turns_of("An elderly man has chest pain. He is conscious."))
        prev, _ = IS.merge_extractions(prev, copy.deepcopy(MODEL),
                                       turns=turns_of("An elderly man has chest pain. He is conscious.", "Now he is unconscious. He is not responding."))
        p = patient(prev)
        assert p["consciousness"]["status"] == "unconscious" and p["responsiveness"]["status"] == "not_responding"
        assert p["symptoms"], "earlier facts are preserved by the merge"

    def test_every_structured_fact_carries_caller_evidence(self):
        p = patient(recon(EN))
        for f in (p["symptoms"][0], p["signs"][0], p["consciousness"], p["responsiveness"], p["breathing"], p["position"],
                  p["medical_history"], p["visible_injury"]):
            assert f["evidence_verified"] and f["source_turn"] == 1 and f["evidence"] in EN


# ============================================================================ 3. incident summary
class TestIncidentSummary:
    @pytest.mark.parametrize("text", [EN, HI, HG], ids=["en", "hi", "hinglish"])
    def test_summary_is_medical_and_not_a_road_incident(self, text):
        info = recon(text)["additional_information"]
        assert "Road/vehicle" not in info and info.startswith("Medical emergency")
        assert "chest pain" in info and "sweating" in info and "medical history unknown" in info

    def test_summary_restates_only_stored_facts(self):
        info = recon(EN)["additional_information"]
        assert "collapsed" not in info and "injur" not in info.replace("no visible injuries reported", "")
        assert "conscious" in info and "breathing" in info and "sitting on floor" in info

    def test_model_prose_is_never_the_summary(self):
        r = recon(EN)
        assert r["model_additional_information"] == "Patient collapsed with chest pain."
        assert r["additional_information"] != r["model_additional_information"]

    def test_a_real_road_accident_still_says_road_vehicle(self):
        r = IF.reconcile_incident({"emergency_type": "accident", "affected_people": []}, turns_of("Car accident on the highway. The driver is bleeding."))
        assert r["additional_information"].startswith("Road/vehicle incident")


# ============================================================================ 4. service-agent validation
class TestServiceAgentValidation:
    def test_unsupported_collapse_is_flagged_but_chest_pain_is_not(self):
        v = IF.validate_narrative(COLLAPSE_PROSE, recon(EN))
        assert not v["consistent"]
        assert any("collapsed" in p for p in v["problems"]) and not any("chest" in p or "pain" in p for p in v["problems"]), v

    def test_supported_prose_passes(self):
        assert IF.validate_narrative("The patient has chest pain and is sweating; an ambulance is needed.", recon(EN))["consistent"]

    def test_sitting_falling_and_collapsing_are_distinct(self):
        sitting, fell, collapsed = recon(EN), recon("An elderly man fell down in the shop. He has chest pain."), \
            recon("An elderly man collapsed. He has chest pain.")
        for res, said, ok in ((sitting, "fell", False), (sitting, "collapsed", False), (fell, "fell", True), (fell, "collapsed", False),
                              (collapsed, "collapsed", True), (collapsed, "fell", False)):
            v = IF.validate_narrative(f"The patient {said} and has chest pain.", res)
            assert v["consistent"] is ok, (said, v)

    def test_unsupported_chest_pain_is_rejected_when_the_caller_never_said_it(self):
        r = recon("An elderly man is sitting on the floor. He is conscious.", model={"emergency_type": "medical_emergency", "affected_people": []})
        v = IF.validate_narrative("The patient has chest pain.", r)
        assert not v["consistent"] and any("chest_pain" in p for p in v["problems"])

    def test_pipeline_marks_the_opinion_inconsistent_and_does_not_use_it(self, final_en):
        op = final_en["service_agent_opinion"]
        assert op["consistent_with_caller_evidence"] is False and "INCONSISTENT" in op["status"]
        assert final_en["agent_agreement"] is False and not final_en["agent_agreement_detail"]["service_agent_reasoning_consistent"]
        assert "collapsed" not in (final_en["additional_information"] or "")
        assert [s["service"] for s in final_en["required_services"]] == ["ambulance"]

    def test_model_reason_with_unsupported_claim_is_recorded_not_copied(self):
        r = recon(EN)
        svc = r["required_services"][0]
        assert svc["service"] == "ambulance" and svc["reason"] == "Reported chest pain" and "collapsed" not in svc["reason"]
        assert any(u.get("service") == "ambulance" and "collaps" in str(u.get("claim")) for u in r["unverified_claims"]) or \
            any("collapsed" in str(u.get("claim")) for u in r["unverified_claims"])


# ============================================================================ 5. negated incident protocol retrieval
class TestNegatedProtocolRetrieval:
    @pytest.mark.parametrize("text", [EN, HI, HG], ids=["en", "hi", "hinglish"])
    def test_no_accident_does_not_retrieve_the_accident_protocol(self, text, protocols):
        ids = proto_ids(text, "medical_emergency", protocols)
        assert "ACC-GEN-01" not in ids and "MED-GEN-01" in ids

    def test_pipeline_retrieves_med_not_acc(self, final_en):
        ids = {m["protocol_id"] for m in final_en["protocol_matches"]}
        assert "MED-GEN-01" in ids and "ACC-GEN-01" not in ids and "FIRE-01" not in ids

    @pytest.mark.parametrize("text,etype,absent", [
        ("The old man has chest pain. There was no fire.", "medical_emergency", "FIRE-01"),
        ("बुजुर्ग को सीने में दर्द है। कोई आग नहीं लगी है।", "medical_emergency", "FIRE-01"),
        ("Bujurg ko seene mein dard hai. Koi aag nahi lagi hai.", "medical_emergency", "FIRE-01"),
        ("He has chest pain. There was no fire and no accident.", "medical_emergency", "ACC-GEN-01"),
        ("He has chest pain. I don't know if there was an accident.", "medical_emergency", "ACC-GEN-01"),
    ])
    def test_negated_or_unknown_incident_never_triggers_its_protocol(self, text, etype, absent, protocols):
        ids = proto_ids(text, etype, protocols)
        assert absent not in ids and "MED-GEN-01" in ids

    def test_actual_road_accident_still_retrieves_acc(self, protocols):
        assert "ACC-GEN-01" in proto_ids("A car and a bike collided on the highway. There was an accident.", "accident", protocols)
        assert "ACC-GEN-01" in proto_ids("Ek accident hua hai, driver ko chot lagi hai.", "accident", protocols)

    def test_actual_fire_still_retrieves_fire(self, protocols):
        assert "FIRE-01" in proto_ids("There is a fire in the building, flames are visible.", "fire", protocols)

    def test_actual_medical_emergency_retrieves_med(self, protocols):
        assert "MED-GEN-01" in proto_ids("He has chest pain and cannot speak.", "medical_emergency", protocols)

    def test_a_negator_after_the_sentence_does_not_cancel_the_next_sentence(self, protocols):
        assert "ACC-GEN-01" in proto_ids("Please hurry. There was an accident. No one is hurt.", "accident", protocols)

    def test_negated_setting_does_not_make_the_incident_a_road_incident(self):
        assert IF.incident_setting("There was no accident.") == "unknown"
        assert IF.incident_setting("Koi accident nahi hua. He is sitting on the floor.") == "structure"
        assert IF.incident_setting("There was an accident on the highway.") == "vehicle"


# ============================================================================ 6. ASR and location preservation
class TestAsrAndLocationPreservation:
    def test_unheard_model_location_is_not_used(self):
        r = recon("There is an elderly man with chest pain.", mode="asr")
        assert r["location"] is None
        assert r["location_details"]["model_location_unverified"]["value"] == "Lakeview Mall"

    def test_descriptive_model_location_is_still_used(self):
        """Not a proper noun -> may be the model's paraphrase of the caller's words (previous behaviour is kept)."""
        m = copy.deepcopy(MODEL)
        m["location"] = "basement of a building"
        r = recon("एक आदमी बेहोश पड़ा है", m, mode="asr")
        assert r["location"] == "basement of a building" and "model_location_unverified" not in r["location_details"]

    def test_mis_heard_place_is_kept_as_heard_and_flagged(self):
        r = recon("There is an elderly man with chest pain. We are at लेकिन उमाल.", mode="asr")
        comp = r["location_details"]["incident_location"]["components"][0]
        assert comp["label"] == "लेकिन उमाल" and comp["asr_uncertain"] and comp["confidence"] == "low" and comp["verify"]
        assert "Lakeview" not in (r["location"] or "") and "unverified" in r["location"]
        assert r["location_details"]["model_location_unverified"]["value"] == "Lakeview Mall"

    def test_typed_place_is_not_flagged(self):
        c = recon(EN)["location_details"]["incident_location"]["components"][0]
        assert c["label"] == "Lakeview Mall" and not c["asr_uncertain"] and c["confidence"] == "high"

    def test_missing_caller_position_is_not_fabricated(self):
        cp = recon(EN)["location_details"]["caller_position"]
        assert cp["relation"] == "unknown", "'There was no accident' must not make the caller 'at the incident'"
        assert not cp.get("distance_from_incident")
        assert "Gate" not in str(cp) and "desk" not in str(cp)

    @pytest.mark.parametrize("text", [
        "An elderly man has chest pain at Lakeview Mall. I am standing near Gate 2 information desk. The patient is about 15 metres from me.",
        "Ek bujurg aadmi ko seene mein dard hai. Main Gate 2 ke paas information desk par khada hoon. Woh mujhse 15 meter door hai.",
    ], ids=["en", "hinglish"])
    def test_caller_position_and_distance_are_kept_when_stated(self, text):
        cp = recon(text)["location_details"]["caller_position"]
        labels = [c["label"] for c in cp["components"]]
        assert "Gate 2" in labels and "information desk" in labels
        assert cp["distance_from_incident"]["value"] == 15 and cp["distance_from_incident"]["unit"] == "metres"
        assert "15" in cp["distance_from_incident"]["evidence"]

    def test_completeness_hints_tell_capture_truncation_and_decoding_apart(self):
        sil = {"num_speech_segments": 2, "speech_segments": [{"start_time": 0.5, "end_time": 6.0}, {"start_time": 6.5, "end_time": 19.9}],
               "total_duration_s": 20.0, "speech_duration_s": 18.9}
        asr = {"text": "We are at लेकिन उमाल", "decoding": {"hit_token_limit": True, "max_new_tokens": 512, "generated_tokens": 512},
               "token_confidence": {"status": "ok", "data": {"low_conf_fraction": 0.3}}}
        got = AA.assess_transcript_completeness(asr, sil)
        assert got["status"] == "possibly_incomplete"
        assert {h["where"] for h in got["hints"]} == {"asr_truncation", "audio_capture", "asr_decoding"}
        assert "never edited" in got["note"]

    def test_completeness_is_ok_for_a_clean_recording(self):
        sil = {"num_speech_segments": 1, "speech_segments": [{"start_time": 1.0, "end_time": 6.0}], "total_duration_s": 8.0, "speech_duration_s": 5.0}
        asr = {"text": " ".join(["word"] * 14), "token_confidence": {"status": "ok", "data": {"low_conf_fraction": 0.02}}}
        assert AA.assess_transcript_completeness(asr, sil)["status"] == "ok"

    def test_pipeline_attaches_completeness_without_touching_the_text(self):
        from aeci_pipeline import attach_completeness
        stage = {"status": "ok", "data": {"text": "hello there", "token_confidence": {"status": "unavailable"}}}
        out = attach_completeness(stage, {"silence": {"status": "ok", "data": {"num_speech_segments": 0}}})
        assert out["data"]["text"] == "hello there" and out["data"]["completeness"]["status"] == "ok"


# ============================================================================ 7. CRCS after extraction
def noisy_or(ledger):
    p = 1.0
    for e in ledger:
        p *= 1 - e["strength"]
    return round(100 * (1 - p), 1)


class TestCrcsAfterExtraction:
    def test_ledger_holds_only_supported_facts(self, final_en):
        rc = final_en["risk_confidence"]
        assert {e["concept"] for e in rc["ledger"]} == {"chest_pain", "incident_report"}
        assert rc["score"] == noisy_or(rc["ledger"])

    def test_chest_pain_uses_the_same_prior_as_generic_pain_and_scores_are_not_inflated(self, final_en):
        assert C.EVIDENCE_STRENGTH["chest_pain"] == C.EVIDENCE_STRENGTH["pain"]
        # the old (broken) run counted the ambulance recommendation as separate evidence; it is the same quote as the symptom now
        assert any(d for d in final_en["risk_confidence"]["duplicates_removed"]) or \
            "service_need" not in {e["concept"] for e in final_en["risk_confidence"]["ledger"]}

    def test_unsupported_collapse_does_not_enter_ies_and_lowers_ec(self, final_en):
        rc = final_en["risk_confidence"]
        assert not any("collaps" in str(e.get("fact", "")) + str(e.get("evidence", "")) for e in rc["ledger"])
        ca = next(c for c in rc["measurements"]["extraction_confidence"]["components"] if c["component"] == "claim_agreement")["score"]
        assert ca < 100

    def test_unsupported_condition_from_the_model_is_rejected_and_counted(self):
        m = copy.deepcopy(MODEL)
        m["affected_people"] = [{"description": "elderly man", "evidence": "elderly man",
                                 "conditions": [{"condition": "unconscious", "evidence": "He is conscious and responding to me"},
                                                {"condition": "bleeding", "evidence": "elderly man"}]}]
        s = IS.IncidentSession(make_pipe(m), save=False)
        s.add_typed_dialogue(EN)
        f = s.result["final"]
        p = patient(f) if False else [q for q in f["affected_people"] if q["role"] == "patient"][0]
        labels = {c["condition"] for c in p["conditions"]}
        assert "unconscious" not in labels and "bleeding" not in labels
        assert {"unconscious", "bleeding"} <= {u["claim"] for u in f["unverified_claims"] if u.get("claim") in ("unconscious", "bleeding")}
        assert not {e["concept"] for e in f["risk_confidence"]["ledger"]} & {"unconscious", "bleeding", "injured"}

    def test_dispatcher_questions_never_count(self):
        s = IS.IncidentSession(make_pipe(), save=False)
        s.add_typed_dialogue("Dispatcher: Does he have chest pain? Is he unconscious or bleeding?\nCaller: He is an elderly man. He is sitting on the floor. I don't know.")
        ledger = s.result["final"]["risk_confidence"]["ledger"]
        assert not {e["concept"] for e in ledger} & {"chest_pain", "unconscious", "bleeding", "injured"}

    def test_i_dont_know_is_not_evidence(self, final_en):
        assert not {e["concept"] for e in final_en["risk_confidence"]["ledger"]} & {"non_answer", "qa_non_answer"}

    def test_severity_rules_untouched(self, final_en):
        assert final_en["severity"] == "high" and final_en["severity_source"]
        import hashlib
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aeci_config.py"), encoding="utf-8").read()
        assert 'SEVERITY_POINTS = {"critical": 100, "high": 75, "medium": 50, "low": 20}' in src
        assert hashlib.sha256(b"x").hexdigest()      # (keeps hashlib import honest: severity constants are asserted textually above)

    def test_acoustic_stays_not_applicable_for_typed_text(self, final_en):
        rows = {r["component"]: r["status"] for r in final_en["risk_confidence"]["rows"]}
        assert rows["acoustic"] == "not_applicable"


# ============================================================================ 8. other languages end to end, existing behaviour
class TestLanguages:
    @pytest.mark.parametrize("text", [HI, HG], ids=["hi", "hinglish"])
    def test_pipeline_level_invariants(self, text):
        s = IS.IncidentSession(make_pipe(), save=False)
        s.add_typed_dialogue(text)
        f = s.result["final"]
        p = [q for q in f["affected_people"] if q["role"] == "patient"][0]
        assert len(f["affected_people"]) == 1 and p["symptoms"][0]["symptom"] == "chest pain"
        assert f["people_involved"] == "Elderly man" and f["injuries"] is None
        ids = {m["protocol_id"] for m in f["protocol_matches"]}
        assert "MED-GEN-01" in ids and "ACC-GEN-01" not in ids
        assert {e["concept"] for e in f["risk_confidence"]["ledger"]} == {"chest_pain", "incident_report"}
        assert "Road/vehicle" not in f["additional_information"]


class TestExistingBehaviourUnchanged:
    def test_chest_pain_of_a_vehicle_occupant_attaches_to_that_role(self):
        r = IF.reconcile_incident({"emergency_type": "accident", "affected_people": []}, turns_of("Car accident. The driver has chest pain and is conscious."))
        d = [p for p in r["affected_people"] if p["role"] == "driver"][0]
        assert d["symptoms"][0]["symptom"] == "chest pain" and not [p for p in r["affected_people"] if p["role"] == "patient"]

    def test_injured_driver_and_confirmed_fire_still_work(self):
        r = IF.reconcile_incident({"emergency_type": "accident", "affected_people": []},
                                  turns_of("Car accident. The driver is bleeding from the forehead. There is fire and flames at the front."))
        d = [p for p in r["affected_people"] if p["role"] == "driver"][0]
        assert any("bleeding" in c["condition"] for c in d["conditions"])
        assert r["hazard_status"]["fire_status"] == "confirmed"

    def test_trapped_person_still_gets_rescue(self, protocols):
        assert "RES-01" in proto_ids("The passenger is trapped, the door is jammed.", "accident", protocols)

    def test_unknown_injury_still_not_an_injury(self):
        r = IF.reconcile_incident({"emergency_type": "accident", "affected_people": []},
                                  turns_of("The driver is conscious. Front passenger: mujhe nahi pata ki usko chot lagi hai ya nahi."))
        assert not any("injured" in c["condition"] for p in r["affected_people"] for c in p["conditions"])


# ============================================================================ GUI (stubbed backend)
def test_gui_shows_patient_fields_and_no_road_incident(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fakes
    import test_workflow as TW
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    TW._redirect_recordings(monkeypatch, tmp_path)
    monkeypatch.setattr(fakes.FakeASR, "transcribe", lambda self, wav_path=None, wav16=None: {
        "status": "ok", "data": {"text": EN, "language": "en", "api": "scripted", "model": "SCRIPTED",
                                 "token_confidence": {"status": "unavailable", "message": "scripted"}}})
    monkeypatch.setattr(fakes.FakeExtractor, "extract", lambda self, t: copy.deepcopy(MODEL))
    monkeypatch.setattr(fakes.FakeService, "recommend", lambda self, t, e: {
        "recommended_service": "ambulance", "severity_adjustment": "high", "reasoning": COLLAPSE_PROSE, "source_category": "medical_emergency",
        "used_fallback_kb_search": False, "adapter_used": False})
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(TW.HERE, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    TW._analyse_sample(at)
    page = TW._plain(TW._page(at))
    assert "Elderly man" in page and "Symptoms / observed signs" in page and "chest pain" in page and "sweating (forehead)" in page
    assert "consciousness: conscious" in page and "position: sitting on floor" in page and "medical history: unknown" in page
    assert "Road/vehicle" not in page
    assert "INCONSISTENT" in page
    final = at.session_state["history"][0]["final"]
    assert final["people_involved"] == "Elderly man" and final["injuries"] is None

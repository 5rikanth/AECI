"""
Regression suite for the multi-turn road-accident scenario and its neighbours (spec Part 13, sections A-H).

SCOPE (be explicit): these are MOCKED / UNIT tests. They run the pure AECI logic (incident_facts, merge_extractions,
implicit_help_agent, rag_retriever, service_merge, risk_scoring, conversation_agent's deterministic cues) on
scripted *model outputs*. They do NOT load Qwen, the V2 LoRA, PANNs or Streamlit, so they say nothing about real-model
quality. The model output used here (BAD_MODEL) is the fabricated output seen in the failing GUI run.

Inputs are Hindi (Devanagari), Hinglish and English on purpose.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import conversation_agent as CA                  # noqa: E402
import implicit_help_agent as IH                 # noqa: E402
import incident_facts as IF                      # noqa: E402
import incident_session as IS                    # noqa: E402
import rag_retriever as RAG                      # noqa: E402
import risk_scoring as RS                        # noqa: E402
import service_merge as SM                       # noqa: E402


# ----------------------------------------------------------------------------- scenario + helpers
def T(*lines):
    """'C:' / 'D:' prefixed strings -> session turn dicts."""
    return [{"speaker": "dispatcher" if x.startswith("D:") else "caller", "text": x[2:].strip()} for x in lines]


SCENARIO = T(
    "C:मैं Silk Road राज़ों के पास हूँ और यहाँ पे एक delivery वाना और एक car का accident हुआ है",
    "D:Kya kisi ko chot lagi hai?",
    "C:मुझे कार में दो लोग दिख रहे हैं और driver conscious है लेकिन उससे forehead छिप ब्लीडिंग आ रहा है पर वो बात करके आ रहा है",
    "D:Kya koi vehicle ke andar phasa hua hai?",
    "C:और front passenger का door jam हुआ है और वह बाहर नहीं निकल पा रहा है",
    "C:एक minute मुझे backseat में एक छोटा बच्चा भी दिख रहा है पहले मैंने नोटिस नहीं किया total car में तीन लोग है",
    "D:Kya gaadi mein aag lagi hai ya smoke aa raha hai?",
    "C:barnett से white smoke का रहा है लेकिन मुझे कोई flame नहीं दिख रही है fire गाड़ी यह है या नहीं मुझे नहीं पता है",
    "D:Aapki exact location kya hai?",
    "C:मैं सिर्फ बुधवार रात 10:00 metro pillar number 45 के ऑफोस से service road पर करखड़ा हूँ",
)


def _person(desc, ev, conds=(), trapped=None, group=False):
    return {"description": desc, "evidence": ev, "is_caller": False, "caller_evidence": None,
            "conditions": [{"condition": c, "evidence": e, "attribution": "stated"} for c, e in conds],
            "possibly_trapped": trapped}


# what the model produced in the failing GUI run: groups/vehicles as people, injuries from nowhere,
# evidence copied from the dispatcher, services without evidence, a model "explanation" in free text
BAD_MODEL = {
    "emergency_type": "accident", "severity": "high", "required_service": "multiple", "location": "Silk Road",
    "injuries": None, "people_involved": None,
    "additional_information": "A car accident occurred. Two passengers and a small child were injured.",
    "affected_people": [
        _person("two passengers in the car", "एक बच्चा और दो लोग", [("injured", "मैं दो लोग दिख रहे हैं")]),
        _person("small child", "एक छोटा बच्चा", [("injured", "एक बच्चा दिख रहा है")]),
        _person("delivery van", "delivery वाना"),
        _person("one driver", "one driver conscious", [("one driver conscious", "driver conscious")]),
        _person("one passenger", "front passenger", [("unconscious", "Kya kisi ko chot lagi hai")]),
    ],
    "required_services": [
        {"service": "ambulance", "reason": "injured", "evidence": "बेहोश पड़ा है"},
        {"service": "fire_brigade", "reason": "smoke", "evidence": "white smoke का रहा है"},
        {"service": "rescue", "reason": "trapped", "evidence": "बाहर नहीं निकल पा रहा है"},
    ],
}


def run_session(turns, extraction=None):
    """What IncidentSession does per refresh: merge the (re-)extraction of the conversation SO FAR into the assessment."""
    prev = None
    for k in range(1, len(turns) + 1):
        ext = dict(extraction or BAD_MODEL)
        prev, _ = IS.merge_extractions(prev, ext, turns=turns[:k])
    return prev


@pytest.fixture(scope="module")
def merged():
    return run_session(SCENARIO)


def by_role(res, role):
    return [p for p in res["affected_people"] if p["role"] == role]


def all_condition_words(p):
    return [c["condition"] for c in p["conditions"]]


# ============================================================================ A. victim tracking
class TestAVictimTracking:
    def test_exactly_three_unique_occupants(self, merged):
        assert len(merged["affected_people"]) == 3
        assert {p["role"] for p in merged["affected_people"]} == {"driver", "front_passenger", "rear_passenger"}
        assert merged["occupant_count"]["count"] == 3

    def test_no_duplicate_records_and_stable_ids(self, merged):
        ids = [p["id"] for p in merged["affected_people"]]
        assert len(ids) == len(set(ids))
        keys = [p["identity_key"] for p in merged["affected_people"]]
        assert len(keys) == len(set(keys))

    def test_ids_are_stable_across_turns(self):
        first = run_session(SCENARIO[:3])
        last = run_session(SCENARIO)
        drv = lambda r: by_role(r, "driver")[0]["id"]
        assert drv(first) == drv(last)

    def test_no_vehicle_in_human_list(self, merged):
        for p in merged["affected_people"]:
            assert "van" not in p["description"].lower() and "वाना" not in p["description"]
            assert IF.classify_entry(p["description"])[0] == "person"
        assert {v["category"] for v in merged["vehicle_details"]} >= {"car", "van"}

    def test_driver_conscious_with_forehead_bleeding(self, merged):
        drv = by_role(merged, "driver")[0]
        words = " ".join(all_condition_words(drv))
        assert "conscious" in words and "bleeding forehead" in words
        assert all(c["evidence_verified"] and c["source_turn"] == 3 for c in drv["conditions"])

    def test_front_passenger_trapped_by_jammed_door_medical_unknown(self, merged):
        fp = by_role(merged, "front_passenger")[0]
        assert fp["possibly_trapped"]["evidence_verified"] is True
        assert fp["entrapment_reason"] == "Door jammed"
        assert fp["conditions"] == [] and fp["medical_condition"] == "unknown"

    def test_child_seen_in_back_seat_medical_unknown(self, merged):
        ch = by_role(merged, "rear_passenger")[0]
        assert ch["age_group"] == "child" and ch["conditions"] == [] and ch["medical_condition"] == "unknown"
        assert ch["source_turn"] == 6

    def test_caller_is_not_a_victim(self, merged):
        assert not any(p.get("is_caller") for p in merged["affected_people"])
        assert not any(p["role"] in ("caller", "witness") for p in merged["affected_people"])

    def test_english_equivalent(self):
        t = T("C:There was a crash. The driver is conscious but bleeding from the head and talking.",
              "C:The front passenger can't get out, the door is jammed. Also a baby in the back seat. Three people in total.")
        r = run_session(t, {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                            "affected_people": [], "required_services": []})
        assert sorted(p["role"] for p in r["affected_people"]) == ["driver", "front_passenger", "rear_passenger"]
        assert by_role(r, "front_passenger")[0]["possibly_trapped"]


# ============================================================================ B. evidence verification
class TestBEvidence:
    def test_every_verified_condition_has_real_caller_evidence(self, merged):
        caller = [t for t in SCENARIO if t["speaker"] == "caller"]
        for p in merged["affected_people"]:
            for c in p["conditions"]:
                assert c["evidence_verified"] is True
                g = IF.ground_quote(c["evidence"], caller)
                assert g["verified"], (p["id"], c)

    def test_no_fabricated_unconsciousness_or_injury(self, merged):
        text = " ".join(all_condition_words(p).__repr__() for p in merged["affected_people"]).lower()
        assert "unconscious" not in text and "injured" not in text
        assert "unconscious" not in (merged["injuries"] or "").lower()
        assert "injured" not in (merged["additional_information"] or "").lower()

    def test_unsupported_claims_are_audited_not_shown(self, merged):
        claims = " | ".join(f'{u.get("claim")}' for u in merged["unverified_claims"])
        assert "injured" in claims and "unconscious" in claims

    def test_dispatcher_question_never_becomes_caller_evidence(self):
        turns = T("D:Kya koi behosh hai? Is anyone bleeding?", "C:ek car ka accident hua hai")
        assert IF.ground_quote("Kya koi behosh hai", turns)["verified"] is False
        assert IF.ground_quote("Is anyone bleeding", turns)["verified"] is False
        assert IF.ground_quote("car ka accident", turns)["verified"] is True

    def test_dispatcher_text_cannot_ground_a_condition(self):
        turns = T("D:Kya driver behosh hai?", "C:driver ka accident hua hai")
        ext = {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
               "affected_people": [_person("driver", "driver", [("unconscious", "driver behosh hai")])], "required_services": []}
        r = IF.reconcile_incident(ext, turns)
        assert all(p["conditions"] == [] for p in r["affected_people"])
        assert any(u["claim"] == "unconscious" for u in r["unverified_claims"])

    def test_model_explanation_does_not_become_evidence(self):
        # the adapter/extractor free text ("Service agent: ... unconscious passengers") is not transcript
        turns = T("C:car accident hua hai, driver bleeding hai")
        ext = {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
               "additional_information": "Service agent: unconscious passengers and a trapped driver. Driver is bleeding.",
               "affected_people": [], "required_services": []}
        r = IF.reconcile_incident(ext, turns)
        assert "unconscious" not in (r["additional_information"] or "")
        assert any("unconscious" in u["claim"] for u in r["unverified_claims"])

    def test_meaning_must_match_the_label(self):
        # evidence exists in the transcript but does not mean "unconscious" -> rejected
        turns = T("C:driver बात कर रहा है")
        ok, _, why = IF.condition_supported("unconscious", "driver बात कर रहा है")
        assert ok is False and "unconscious" in why
        assert IF.condition_supported("conscious", "driver conscious है")[0] is True
        assert IF.condition_supported("unconscious", "driver बेहोश नहीं है")[0] is False      # negated

    def test_no_evidence_is_marked_verified_without_a_source_turn(self, merged):
        for p in merged["affected_people"]:
            if p.get("evidence_verified"):
                assert p["source_turn"] is not None
        for s in merged["required_services"]:
            assert s["evidence_verified"] and s["source_turn"] is not None


# ============================================================================ C. multi-turn corrections
class TestCMultiTurn:
    def test_additional_passenger_updates_the_count(self):
        t = T("C:car में दो लोग हैं", "D:ok", "C:एक और passenger पीछे बैठा है")
        assert IF.occupant_count(t[:1])["count"] == 2
        assert IF.occupant_count(t)["count"] == 3
        r = run_session(t, {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                            "affected_people": [], "required_services": []})
        assert r["occupant_count"]["count"] == 3 and len(r["affected_people"]) == 3

    def test_total_overrides_partial_counts(self):
        t = T("C:car mein do log dikh rahe hain", "C:wait, total teen log hain")
        assert IF.occupant_count(t)["count"] == 3

    def test_correction_updates_only_the_relevant_person(self):
        t = T("C:car accident hua hai driver बेहोश है और front passenger बात कर रहा है",
              "C:नहीं sorry driver बेहोश नहीं है वो बात कर रहा है")
        r = run_session(t, {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                            "affected_people": [], "required_services": []})
        drv, fp = by_role(r, "driver")[0], by_role(r, "front_passenger")[0]
        assert "unconscious" not in " ".join(all_condition_words(drv))
        assert any(c["condition"] == "unconscious" for c in drv["superseded_conditions"])
        assert "talking" in " ".join(all_condition_words(drv))
        assert "talking" in " ".join(all_condition_words(fp))        # untouched

    def test_earlier_unrelated_facts_are_retained(self):
        t = T("C:front passenger का door jam हुआ है", "C:driver bleeding hai forehead se")
        r = run_session(t, {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                            "affected_people": [], "required_services": []})
        assert by_role(r, "front_passenger")[0]["possibly_trapped"]
        assert "bleeding forehead" in " ".join(all_condition_words(by_role(r, "driver")[0]))

    def test_severity_is_not_lowered_by_a_later_quieter_extraction(self):
        t = T("C:accident hua hai", "C:ok")
        prev, _ = IS.merge_extractions(None, {"emergency_type": "accident", "severity": "high", "affected_people": [],
                                              "required_services": []}, turns=t[:1])
        new, _ = IS.merge_extractions(prev, {"emergency_type": "unknown", "severity": "unknown", "affected_people": [],
                                             "required_services": []}, turns=t)
        assert new["severity"] == "high" and new["emergency_type"] == "accident"

    def test_new_location_landmarks_supplement_old(self):
        t = T("C:accident metro pillar number 45 ke paas hua hai", "D:aur kuch?", "C:service road par, flyover ke neeche")
        labels = [c["label"] for c in IF.aggregate_location(t)["details"]["incident_location"]["components"]]
        assert {"Metro pillar 45", "service road", "flyover"} <= set(labels)

    def test_medical_facts_stay_unknown_until_reported(self):
        r = run_session(SCENARIO[:6])
        for role in ("front_passenger", "rear_passenger"):
            assert by_role(r, role)[0]["medical_condition"] == "unknown"

    def test_rear_ended_is_not_a_rear_passenger(self):
        t = T("C:peeche se takkar hui hai car ko")
        r = run_session(t, {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                            "affected_people": [], "required_services": []})
        assert r["affected_people"] == []


# ============================================================================ D. false implicit-help detection
def conv(*lines):
    return IH.analyze_conversation(T(*lines))


class TestDFalseImplicitHelp:
    def test_delivery_van_is_not_a_pretext(self):
        for text in ("एक delivery वाना और एक car का accident हुआ है", "delivery van ne car ko takkar maar di",
                     "a delivery van and a car collided", "courier truck aur bike ki takkar hui hai"):
            assert IH.pretext_hits(text) == [], text

    def test_a_genuine_pretext_is_still_a_pretext(self):
        assert IH.pretext_hits("please send a pizza delivery to my house")
        assert IH.pretext_hits("मुझे पिज़्ज़ा ऑर्डर करना है")

    def test_meaningful_answers_are_not_avoidance(self):
        for q, a in (("Kya kisi ko chot lagi hai?", "driver ko forehead se खून आ रहा है और वो बात कर रहा है"),
                     ("Is anyone hurt?", "yes, the driver is bleeding from the head and a child is in the back seat"),
                     ("Kya kisi ko chot lagi hai?", "मुझे कार में दो लोग दिख रहे हैं और driver conscious है लेकिन ब्लीडिंग आ रहा है")):
            r = conv("D:" + q, "C:" + a)
            assert "safety_question_avoided" not in r["signals"], (q, a)
            assert r["level"] == "none"

    def test_real_avoidance_is_still_avoidance(self):
        r = conv("C:hello", "D:Are you safe? Is anyone with you?", "C:Hey Rohan! long time no see, how are you?")
        assert r["level"] != "none"

    def test_scenario_conversation_has_no_covert_help(self):
        r = IH.analyze_conversation(SCENARIO)
        assert r["implicit_help_score"] == 0 and r["level"] == "none" and r["signals"] == []
        assert r["ordinary_incident_report"] is True

    def test_judge_cannot_turn_an_accident_into_covert_help(self):
        calls = []
        r = IH.analyze_conversation(SCENARIO, llm=lambda turns: calls.append(1) or {"covert_help": "strong", "reason": "x"})
        assert calls == [] and r["level"] == "none" and r["stage2"]["status"] == "skipped"

    @pytest.mark.parametrize("line", [
        "C:गाड़ी में चार लोग हैं, एक्सीडेंट हुआ है",                      # multiple passengers
        "C:car accident hua hai, ek chhota bachcha back seat par hai",    # child present
        "C:there was a crash and a passenger is trapped, the door is jammed",     # trapped passenger
    ])
    def test_victim_features_alone_do_not_trigger(self, line):
        r = conv(line, "D:Kya kisi ko chot lagi hai?", "C:ek aadmi ko chot lagi hai, khoon aa raha hai")
        assert r["level"] == "none", r["signals"]

    def test_genuine_cannot_speak_freely_still_triggers(self):
        for text in ("I can't talk freely right now", "मैं खुलकर बात नहीं कर सकता", "mai khul ke baat nahi kar sakti"):
            assert "cannot_speak_freely" in conv("C:" + text)["signals"], text

    def test_genuine_contextual_covert_cases_still_work(self):
        # same genuine cases the established detector tests use (pretext + inability to speak / "don't ask more")
        r = IH.analyze_text("I want a pizza. I can't talk freely.", dispatcher_question="Are you safe?")
        assert r["level"] == "strong" and r["contextual"] is True
        r = IH.analyze_text("Just send the pizza. Don't ask anything else.", dispatcher_question="Is someone there with you?")
        assert r["level"] in ("moderate", "strong")
        r = conv("D:Are you safe? Is anyone with you?", "C:Hey Rohan! long time no see, how are you? come home soon")
        assert r["level"] != "none" and "apparent_other_person_conversation" in r["signals"]

    def test_conversation_agent_projects_no_cue_for_the_scenario(self):
        dlg = "\n".join(("D: " if t["speaker"] == "dispatcher" else "C: ") + t["text"] for t in SCENARIO)
        impl = CA.deterministic_cues(dlg)["data"]["implicit_cues"]
        assert impl == []

    def test_llm_implicit_flag_on_an_accident_is_recorded_not_scored(self):
        class L(CA.ConversationAgent):
            def llm_cues(self, transcript, max_retries=1):
                return CA.ok({"implicit_help_seeking": {"flagged": True, "supported": True, "quotes": ["accident"], "unverified_quotes": []},
                              "contradiction": {"flagged": False, "supported": False, "quotes": [], "unverified_quotes": []},
                              "context_change": {"flagged": False, "supported": False, "quotes": [], "unverified_quotes": []},
                              "implicit_reason": "x"})
        dlg = "\n".join(("D: " if t["speaker"] == "dispatcher" else "C: ") + t["text"] for t in SCENARIO)
        out = L().analyze(dlg, use_llm=True)["data"]
        assert out["implicit_cues"] == [] and out["suppressed_cues"][0]["cue"] == "llm_implicit_help"

    def test_ordinary_accident_retrieves_no_dv_or_silent_caller_protocol(self):
        cues = []                                              # what an ordinary accident now projects
        cats, _ = RAG.signal_categories(cues)
        ids = [m["protocol_id"] for m in RAG.match_protocols("car accident hua hai driver bleeding hai", "accident",
                                                             RAG.load_protocols(), extra_categories=cats)]
        assert "SIL-01" not in ids and "VIO-DV-01" not in ids and "ACC-GEN-01" in ids

    def test_one_weak_cue_alone_does_not_add_sil_or_vio(self):
        weak = [{"cue": "safety_question_avoided", "strength": 30}]
        assert RAG.signal_categories(weak)[0] == []
        weak2 = [{"cue": "llm_implicit_help_unsupported", "strength": 30}]
        assert RAG.signal_categories(weak2)[0] == []

    def test_strong_cue_still_adds_the_protocols(self):
        cats, _ = RAG.signal_categories([{"cue": "cannot_speak_freely", "strength": 80}])
        assert cats == ["silent_caller", "violence"]


# ============================================================================ E. fire / rescue protocol classification
@pytest.fixture(scope="module")
def protocols():
    return RAG.load_protocols()


def ids_of(protocols, text, etype):
    matches, audit = RAG.match_protocols_audited(text, etype, protocols)
    return [m["protocol_id"] for m in matches], audit


class TestEFireRescue:
    def test_vehicle_accident_without_smoke(self, protocols):
        ids, _ = ids_of(protocols, "car का accident हुआ है, driver को चोट लगी है", "accident")
        assert "ACC-GEN-01" in ids and "FIRE-01" not in ids and "RES-01" not in ids

    def test_vehicle_accident_with_white_smoke_no_flame(self, protocols):
        text = "car accident hua hai, bonnet se white smoke aa raha hai, koi flame nahi dikh rahi, pata nahi fire hai ya nahi"
        ids, audit = ids_of(protocols, text, "accident")
        assert "FIRE-01" not in ids and any(a["protocol_id"] == "FIRE-01" and a["action"] == "suppressed" for a in audit)
        hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": text}])
        assert hz["fire_status"] == "unconfirmed" and hz["fire_status_detail"] in ("uncertain", "smoke_only") and hz["flame_observed"] is False
        assert "not confirmed" in hz["summary"]

    def test_white_smoke_without_flame_stays_an_uncertain_hazard_not_a_fire_service(self):
        r = IF.reconcile_incident(
            {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
             "affected_people": [], "required_services": [
                 {"service": "fire_brigade", "reason": "smoke", "evidence": "white smoke आ रहा है"}]},
            T("C:car accident है, white smoke आ रहा है लेकिन कोई flame नहीं दिख रही, fire है या नहीं पता नहीं"))
        assert r["required_services"] == []
        assert any(p["type"] == "hazard_assessment" for p in r["assessment_prompts"])
        assert any(u.get("service") == "fire_brigade" for u in r["unverified_claims"])

    def test_confirmed_vehicle_fire(self, protocols):
        text = "गाड़ी में आग लगी है, flames दिख रही हैं, car accident हुआ"
        ids, _ = ids_of(protocols, text, "accident")
        assert "FIRE-01" in ids
        hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": text}])
        assert hz["fire_status"] == "confirmed"

    def test_vehicle_entrapment_without_fire_goes_to_rescue(self, protocols):
        for text in ("front passenger का door jam हुआ है और वह बाहर नहीं निकल पा रहा है, car accident",
                     "car accident, the passenger is trapped and cannot get out",
                     "gaadi mein ek aadmi phasa hua hai, door nahi khul raha"):
            ids, _ = ids_of(protocols, text, "accident")
            assert "RES-01" in ids and "FIRE-01" not in ids, text

    def test_structure_fire(self, protocols):
        for text in ("building में आग लगी है", "ghar mein aag lag gayi hai bahut dhuan hai", "fire in the apartment, heavy smoke"):
            ids, _ = ids_of(protocols, text, "fire")
            assert "FIRE-01" in ids, text

    def test_structure_fire_with_trapped_victim(self, protocols):
        ids, _ = ids_of(protocols, "building mein aag lagi hai aur hum teesri floor par phase hue hain", "fire")
        assert "FIRE-01" in ids

    def test_fire_with_injuries(self, protocols):
        text = "factory में आग लगी है और दो मजदूर जल गए हैं, एक बेहोश है"
        ids, _ = ids_of(protocols, text, "fire")
        assert "FIRE-01" in ids
        r = IF.reconcile_incident(
            {"emergency_type": "fire", "severity": "critical", "required_service": "unknown", "location": None,
             "affected_people": [], "required_services": [
                 {"service": "fire_brigade", "reason": "fire", "evidence": "आग लगी है"},
                 {"service": "ambulance", "reason": "burns", "evidence": "जल गए हैं"}]}, T("C:" + text))
        assert [s["service"] for s in r["required_services"]] == ["fire_brigade", "ambulance"]

    def test_smoke_with_uncertain_source(self, protocols):
        text = "kahin se dhuan aa raha hai, pata nahi kahan se, aag hai ya nahi pata nahi"
        ids, _ = ids_of(protocols, text, "unknown")
        assert "FIRE-01" not in ids
        hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": text}])
        assert hz["fire_status"] == "unconfirmed" and hz["fire_status_detail"] == "uncertain"

    def test_trapped_alone_does_not_match_fire(self, protocols):
        ids, _ = ids_of(protocols, "hum lift mein phas gaye hain", "trapped_person")
        assert "FIRE-01" not in ids and "RES-01" in ids

    def test_dispatcher_wording_cannot_trigger_fire_in_the_session(self, protocols):
        # the session matches protocols on CALLER words only
        turns = SCENARIO
        ids, _ = ids_of(protocols, IS.caller_text(turns), "accident")
        assert "FIRE-01" not in ids and "RES-01" in ids and "ACC-GEN-01" in ids

    def test_scenario_assessment_prompts(self, merged):
        types = {p["type"] for p in merged["assessment_prompts"]}
        assert types == {"rescue_assessment", "hazard_assessment"}
        assert merged["hazard_status"]["fire_status"] == "unconfirmed"
        assert merged["hazard_status"]["fire_status_detail"] in ("uncertain", "smoke_only")


# ============================================================================ F. service recommendations
def services(extraction_services, text, etype="accident", people=()):
    r = IF.reconcile_incident({"emergency_type": etype, "severity": "high", "required_service": "unknown", "location": None,
                               "affected_people": list(people), "required_services": extraction_services}, T("C:" + text))
    return [s["service"] for s in r["required_services"]], r


class TestFServices:
    def test_ambulance_only_medical_incident(self):
        got, _ = services([{"service": "ambulance", "reason": "unconscious", "evidence": "बेहोश हो गए हैं"}],
                          "मेरे पिताजी अचानक बेहोश हो गए हैं", "medical_emergency")
        assert got == ["ambulance"]

    def test_road_accident_with_bleeding(self):
        got, r = services([{"service": "ambulance", "reason": "bleeding", "evidence": "sar se khoon aa raha hai"}],
                          "bike ka accident hua hai, uske sar se khoon aa raha hai")
        assert got == ["ambulance"] and r["required_service"] == "ambulance"

    def test_road_accident_with_vehicle_entrapment(self):
        got, r = services([{"service": "rescue", "reason": "trapped", "evidence": "door jam hai bahar nahi nikal paa raha"}],
                          "car accident hua hai, door jam hai bahar nahi nikal paa raha")
        assert got == ["rescue"]

    def test_vehicle_smoke_with_uncertain_fire(self):
        got, r = services([{"service": "fire_brigade", "reason": "smoke", "evidence": "white smoke aa raha hai"}],
                          "car accident hai, white smoke aa raha hai, flame nahi dikh rahi, pata nahi fire hai ya nahi")
        assert got == [] and r["required_service"] == "unknown"

    def test_confirmed_vehicle_fire_with_injured_occupant(self):
        got, r = services([{"service": "fire_brigade", "reason": "fire", "evidence": "गाड़ी में आग लगी है"},
                           {"service": "ambulance", "reason": "bleeding", "evidence": "ड्राइवर को खून आ रहा है"}],
                          "गाड़ी में आग लगी है और ड्राइवर को खून आ रहा है")
        assert got == ["fire_brigade", "ambulance"] and r["required_service"] == "multiple"

    def test_multi_service_emergency(self):
        got, r = services([{"service": "police", "reason": "attack", "evidence": "उसने चाकू से हमला किया"},
                           {"service": "ambulance", "reason": "bleeding", "evidence": "बहुत खून बह रहा है"}],
                          "उसने चाकू से हमला किया है और बहुत खून बह रहा है", "personal_safety")
        assert set(got) == {"police", "ambulance"} and r["required_service"] == "multiple"

    def test_a_service_without_matching_evidence_is_not_recommended(self):
        got, r = services([{"service": "police", "reason": "x", "evidence": "car accident हुआ है"},
                           {"service": "ambulance", "reason": "x", "evidence": "car accident हुआ है"}],
                          "car accident हुआ है")
        assert got == []                                     # an accident statement alone is neither a crime nor an injury
        assert len(r["unverified_claims"]) == 2

    def test_scenario_services_are_only_those_the_caller_supports(self, merged):
        got = {s["service"] for s in merged["required_services"]}
        # ambulance: driver bleeding (turn 3); rescue: passenger cannot get out, door jammed (turn 5);
        # NOT fire_brigade (smoke, no flame, caller unsure) and NOT police
        assert got == {"ambulance", "rescue"}
        assert all(s["evidence_verified"] and s["source_turn"] for s in merged["required_services"])
        assert any(u.get("service") == "fire_brigade" for u in merged["unverified_claims"])

    def test_scenario_with_only_the_real_run_proposals_is_ambulance_only(self):
        r = run_session(SCENARIO, dict(BAD_MODEL, required_services=[
            {"service": "ambulance", "reason": "bleeding", "evidence": "forehead छिप ब्लीडिंग आ रहा है"}]))
        assert [s["service"] for s in r["required_services"]] == ["ambulance"] and r["required_service"] == "ambulance"

    def test_adapter_multiple_label_contradicting_scores_is_reported_not_forced(self):
        ex = {"required_services": [{"service": "ambulance", "evidence": "x", "evidence_verified": True}]}
        scores = {"ambulance": 0.9435, "police": 0.0002, "fire_brigade": 0.0024, "rescue": 0.0014, "multiple": 0.0524, "unknown": 0.0001}
        out = SM.merge_services(ex, "multiple", scores)
        assert out["recommended_services"] == ["ambulance"] and out["recommended_service"] == "ambulance"
        assert out["multiple_unresolved"] is False
        ag = out["adapter_agreement"]
        assert ag["consistent"] is False and ag["top_by_score"] == "ambulance"
        assert any("disagrees" in n for n in out["service_notes"])

    def test_adapter_multiple_supported_by_scores_stays_flagged_when_evidence_is_short(self):
        ex = {"required_services": [{"service": "ambulance", "evidence": "x", "evidence_verified": True}]}
        out = SM.merge_services(ex, "multiple", {"ambulance": 0.5, "multiple": 0.4, "police": 0.05, "fire_brigade": 0.03,
                                                 "rescue": 0.01, "unknown": 0.01})
        assert out["adapter_agreement"]["consistent"] is True
        assert out["multiple_unresolved"] is True and out["recommended_services"] == ["ambulance"]

    def test_inferred_only_services_are_flagged(self):
        out = SM.merge_services({"required_services": [{"service": "ambulance", "evidence": "x"}]}, "multiple",
                                {"fire_brigade": .6, "ambulance": .3, "multiple": .05, "police": .01})
        det = {d["service"]: d for d in out["service_details"]}
        assert det["fire_brigade"]["inferred_from_scores_only"] is True
        assert det["ambulance"]["inferred_from_scores_only"] is False

    def test_label_that_agrees_with_scores_is_consistent(self):
        assert SM.adapter_agreement("ambulance", {"ambulance": .8, "police": .1, "multiple": .1})["consistent"] is True
        assert SM.adapter_agreement("ambulance", {})["status"] == "no_scores"


# ============================================================================ G. location aggregation
class TestGLocation:
    def test_multiple_landmarks_across_turns(self):
        loc = IF.aggregate_location(SCENARIO)
        # live-test fix: "main ... khada hoon" names where the CALLER stands. Those landmarks are kept (never dropped) but in
        # caller_position, and the accident's own place (turn 1) stays in the incident location.
        inc = [c["label"] for c in loc["details"]["incident_location"]["components"]]
        cp = loc["details"]["caller_position"]
        own = {c["label"]: c["source_turn"] for c in cp["components"]}
        assert any("Silk Road" in l for l in inc)
        assert "Metro pillar 45" in own and "service road" in own and own["Metro pillar 45"] == 10
        assert "Metro pillar 45" not in inc and "Metro pillar 45" not in (loc["summary"] or "")

    def test_flyover_service_road_pillar_are_all_kept(self):
        t = T("C:accident metro pillar number 45 ke paas hua hai", "D:aur?", "C:flyover ke neeche service road par")
        s = IF.aggregate_location(t)["summary"]
        assert "Metro pillar 45" in s and "flyover" in s and "service road" in s

    def test_uncertain_asr_proper_noun_is_preserved_and_flagged(self):
        loc = IF.aggregate_location(SCENARIO)
        comps = loc["details"]["incident_location"]["components"]
        named = [c for c in comps if c["type"] == "named_place"]
        assert named and named[0]["asr_uncertain"] is True
        assert "Silk Road" in named[0]["raw_text"] and "राज़ों" in named[0]["raw_text"]      # not "corrected"
        assert "unverified" in loc["summary"]
        assert "Silk Road" in loc["details"]["incident_location"]["uncertain_components"][0]

    def test_location_correction_supersedes_but_keeps_history(self):
        t = T("C:Sector 12 mein accident hua hai", "C:nahi sorry Sector 14 mein hua hai")
        loc = IF.aggregate_location(t)
        st = {c["label"]: c["status"] for c in loc["details"]["incident_location"]["components"]}
        assert st == {"Sector 12": "superseded", "Sector 14": "current"}
        assert loc["summary"] == "Sector 14"

    def test_conflicting_value_without_correction_is_flagged_not_silently_replaced(self):
        t = T("C:Sector 12 mein accident hua hai", "C:Sector 14 ke paas")
        comps = IF.aggregate_location(t)["details"]["incident_location"]["components"]
        assert any(c.get("conflict_with_earlier") for c in comps)

    def test_caller_position_versus_accident_location(self):
        t = T("C:main ghar par hoon, wahan highway par accident hua hai Gate 3 ke paas")
        d = IF.aggregate_location(t)["details"]
        assert d["caller_position"]["relation"] == "different_from_incident"
        assert d["incident_location"]["summary"] == "Gate 3"
        t2 = T("C:main yahan hoon, yahan accident hua hai Sector 5 mein")
        assert IF.aggregate_location(t2)["details"]["caller_position"]["relation"] == "at_incident"

    def test_dispatcher_text_is_never_a_location(self):
        t = T("D:Kya aap Sector 9 ke paas hain?", "C:haan")
        assert IF.aggregate_location(t)["summary"] is None

    def test_merged_assessment_carries_location_details(self, merged):
        assert "Metro pillar 45" not in merged["location"]                  # that is where the caller stands
        cp = merged["location_details"]["caller_position"]
        assert cp["relation"] in ("at_incident", "near_landmark") and "Metro pillar 45" in [c["label"] for c in cp["components"]]


# ============================================================================ H. CRCS
def _stage(data):
    return {"status": "ok", "data": data}


CONV_STAGE = lambda impl=(), conv=(): _stage({"llm": {"status": "unavailable"}, "conversation_cues": list(conv), "implicit_cues": list(impl)})
ASR_OK = _stage({"mean_token_prob": 0.9, "text": "car accident", "token_probs": [0.9] * 5})


def compute(conv_stage, acoustic=None):
    ext = _stage({"emergency_type": "accident", "severity": "high", "required_service": "ambulance", "injuries": "x"})
    svc = _stage({"recommended_service": "ambulance"})
    proto = _stage({"matches": [{"protocol_id": "ACC-GEN-01", "title": "General Accident", "priority": "high", "match_strength": 1.0,
                                  "match_type": "category+keyword", "matched_keywords": ["accident"]}]})
    return RS.compute("car accident hua hai", ext, svc, acoustic or {}, conv_stage, ASR_OK, proto)


class TestHCRCS:
    def test_composite_matches_displayed_components(self):
        res = compute(CONV_STAGE())
        comp = res["composite"]
        for row in comp["rows"]:
            c = res["components"][row["component"]]
            assert row["score"] == c["score"] and row["status"] == c["status"]
        assert comp["rows"] and {r["component"] for r in comp["rows"]} == set(res["components"])

    def test_total_is_the_weighted_sum_of_rows(self):
        comp = compute(CONV_STAGE())["composite"]
        avail = sum(r["effective_weight"] for r in comp["rows"] if r["score"] is not None)
        total = sum(r["contribution"] for r in comp["rows"] if r["contribution"] is not None)
        assert comp["score"] == pytest.approx(total, abs=0.6)
        assert avail == pytest.approx(1.0, abs=1e-6) or comp.get("renormalized")

    def test_no_false_implicit_help_contribution_for_the_scenario(self):
        dlg = "\n".join(("D: " if t["speaker"] == "dispatcher" else "C: ") + t["text"] for t in SCENARIO)
        det = CA.deterministic_cues(dlg)["data"]
        res = compute(_stage({"llm": {"status": "unavailable"}, "conversation_cues": det["conversation_cues"],
                              "implicit_cues": det["implicit_cues"]}))
        imp = res["components"]["implicit_help"]
        assert imp["score"] == 0.0 and imp["subscores"] == []

    def test_genuine_implicit_cue_is_scored_once(self):
        dlg = "D: Are you safe?\nC: I can't talk freely right now"
        det = CA.deterministic_cues(dlg)["data"]
        res = compute(_stage({"llm": {"status": "unavailable"}, "conversation_cues": det["conversation_cues"],
                              "implicit_cues": det["implicit_cues"]}))
        names = [s["name"] for s in res["components"]["implicit_help"]["subscores"]]
        assert "cannot_speak_freely" in names and len(names) == len(set(names))
        assert res["components"]["implicit_help"]["score"] >= 80

    def test_no_duplicate_cue_between_conversation_and_implicit_components(self):
        dlg = "D: Are you safe?\nC: I can't talk freely right now"
        det = CA.deterministic_cues(dlg)["data"]
        conv_names = {c["cue"] for c in det["conversation_cues"]}
        impl_names = {c["cue"] for c in det["implicit_cues"]}
        assert conv_names.isdisjoint(impl_names)

    def test_missing_components_are_renormalised_and_disclosed(self):
        comps = {k: RS._comp("ok", 60, 1.0, "x") for k in RS.C.RISK_WEIGHTS}
        comps["acoustic"] = RS._comp("unavailable", message="no audio")
        comp = RS.composite(comps)
        assert comp["renormalized"] is True and comp["score_if_missing_counted_as_zero"] < comp["score"]
        assert comp["available_weight"] == pytest.approx(0.75)
        assert next(r for r in comp["rows"] if r["component"] == "acoustic")["contribution"] is None

    def test_crcs_is_never_described_as_a_probability(self):
        comp = compute(CONV_STAGE())["composite"]
        assert "not a probability" in comp["disclaimer"].lower()
        assert "dispatcher makes the decision" in comp["disclaimer"].lower()
        assert "not a probability" in RS.format_table(compute(CONV_STAGE())).lower()

    def test_68_vs_30_difference_is_explained_from_the_same_objects(self):
        # the failing run: detector 68 (3 signals incl. LLM judge) vs CRCS component 30 (one projected cue)
        res = compute(CONV_STAGE(impl=[{"cue": "safety_question_avoided", "component": "implicit_help", "strength": 30,
                                        "evidence": "x", "detail": None}]))
        rec = RS.implicit_reconciliation(res["components"], {"implicit_help_score": 68, "level": "strong",
                                                             "signals": ["safety_question_avoided", "benign_pretext_request",
                                                                         "llm_contextual_judgement"],
                                                             "stage2": {"status": "ok", "judgement": "strong"}})
        assert rec["crcs_component_score"] == 30.0 and rec["detector_score"] == 68
        assert rec["crcs_component_basis"] == [{"cue": "safety_question_avoided", "strength": 30.0}]
        assert "never enters CRCS" in rec["explanation"] and rec["not_a_probability"] is True

    def test_both_scores_agree_at_zero_for_the_scenario(self):
        det = IH.analyze_conversation(SCENARIO)
        res = compute(CONV_STAGE())
        rec = RS.implicit_reconciliation(res["components"], det)
        assert rec["crcs_component_score"] == 0.0 and rec["detector_score"] == 0
        assert rec["explanation"].startswith("No implicit-help evidence")


# ============================================================================ cross-cutting: API/shape preservation
class TestAPIPreserved:
    def test_legacy_merge_without_turns_is_unchanged(self):
        prev = {"emergency_type": "fire", "severity": "high", "location": "basement", "affected_people": [], "required_services": []}
        new = {"emergency_type": "unknown", "severity": "unknown", "location": None, "affected_people": [], "required_services": []}
        out, notes = IS.merge_extractions(prev, new)
        assert out["severity"] == "high" and out["location"] == "basement" and notes

    def test_old_json_fields_still_present(self, merged):
        for k in ("emergency_type", "severity", "location", "people_involved", "injuries", "additional_information",
                  "affected_people", "required_services", "required_service"):
            assert k in merged
        for p in merged["affected_people"]:
            for k in ("description", "evidence", "evidence_verified", "is_caller", "conditions", "possibly_trapped"):
                assert k in p

    def test_summaries_are_built_from_grounded_facts_only(self, merged):
        assert "bleeding forehead" in merged["injuries"]
        assert "unconscious" not in merged["injuries"]
        assert "Possible entrapment" in merged["additional_information"]


# ============================================================================ incident isolation
class TestIsolation:
    def test_no_leakage_between_incidents(self):
        run_session(SCENARIO)                                        # incident 1 (three occupants, a trapped passenger)
        fire = T("C:building की दूसरी floor पर आग लगी है और एक आदमी बेहोश है")
        r = run_session(fire, {"emergency_type": "fire", "severity": "high", "required_service": "unknown", "location": None,
                               "affected_people": [_person("one man", "एक आदमी", [("unconscious", "बेहोश है")])],
                               "required_services": [{"service": "fire_brigade", "reason": "fire", "evidence": "आग लगी है"}]})
        assert r["vehicle_details"] == [] and r["occupant_count"] is None
        assert not any(p["role"] in ("driver", "front_passenger", "rear_passenger") for p in r["affected_people"])
        assert not any(p.get("possibly_trapped") for p in r["affected_people"])
        assert r["location_details"]["incident_location"]["components"] == []
        assert [s["service"] for s in r["required_services"]] == ["fire_brigade", "ambulance"]

    def test_pure_functions_are_stateless(self):
        a = IF.reconcile_incident(copy_of(BAD_MODEL), SCENARIO)
        b = IF.reconcile_incident(copy_of(BAD_MODEL), SCENARIO)
        assert a == b
        assert BAD_MODEL["affected_people"][0]["conditions"][0]["condition"] == "injured"      # input not mutated


def copy_of(x):
    import copy
    return copy.deepcopy(x)

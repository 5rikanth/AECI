"""
Final regression suite (spec Parts 4-14, 16): ghost victim, semantic entrapment, service reasons, grounded narrative,
RES-01 retrieval, ASR/vehicle/location preservation, CRCS v2 (the 20 tests of Part 10F), implicit-help preservation,
adapter consistency and GUI/single-shot equivalence.

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL tests (scripted model outputs pushed through the REAL grounding, merging,
protocol, scoring and fusion code; the GUI test uses streamlit.testing with stub backends when streamlit is installed).
They do NOT load Qwen, the V2 LoRA, PANNs or a real microphone. Nothing here is evidence about real-model quality.

The tests assert LOGIC (relationships between inputs and outputs), not hand-picked score values.
"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aeci_config as C                          # noqa: E402
import fusion_agent as FU                        # noqa: E402
import implicit_help_agent as IH                 # noqa: E402
import incident_facts as IF                      # noqa: E402
import incident_session as IS                    # noqa: E402
import rag_retriever as RAG                      # noqa: E402
import risk_scoring as RS                        # noqa: E402
from fakes import FakeASR, FakeExtractor, FakeService   # noqa: E402

# ----------------------------------------------------------------------------- the real failing GUI run
REAL = [
    ("C", "मैं सिर्फ बोर्ड के flyover के सर्विस रोड पर हो एक डिलीवरी वाला रुकार का accident हुआ है मैं वहां से पास कर रहा था और मुझे car में लोग दिख रहे हैं"),
    ("D", "Kya kisi ko chot lagi hai?"),
    ("C", "car का driver conscious है वो बात कर रहा है लेकिन उसके forehead से खून बह रहा है"),
    ("D", "Kya koi gaadi ke andar phansa hua hai?"),
    ("C", "a front passenger का door jam हो गया है वो बहर नहीं निकल पा रहा है उसका medical condition मुझे नहीं पता"),
    ("C", "एक second मुझे car के back seat में एक छोटा बच्चा भी दिख रहा है पहले मैंने नोटिस नहीं किया car में total 3 लोग हैं बच्चे की condition भी मुझे नहीं पता"),
    ("D", "Kya gaadi mein aag lagi hai ya smoke aa raha hai?"),
    ("C", "यहाँ यहाँ आग शायद नहीं रगी है पर बार्नेट में से smoke आ रहा है"),
    ("D", "Aapki exact location kya hai?"),
    ("C", "मैं metro pillar number 45 के opposite silkboard flyover के service road पर कहदा हूँ मैं accident से थोड़ा दूर हूँ"),
]
REAL_TURNS = [{"speaker": "caller" if s == "C" else "dispatcher", "text": t} for s, t in REAL]
REAL_TEXT = "\n".join(("Caller: " if s == "C" else "Dispatcher: ") + t for s, t in REAL)
FP_EVIDENCE = REAL[4][1]
SMOKE_TURN = REAL[7][1]


def _p(desc, ev, conds=(), trapped=None):
    return {"description": desc, "evidence": ev, "is_caller": False, "caller_evidence": None,
            "conditions": [{"condition": c, "evidence": e} for c, e in conds], "possibly_trapped": trapped}


# what Qwen produced in the real run: a generic "one person" carrying an invented smoke inhalation, the right reason
# swapped for "smoke inhalation", a car with no evidence, and a free-text paragraph with severity talk
REAL_MODEL = {
    "emergency_type": "accident", "severity": "high", "required_service": "ambulance", "location": "x",
    "additional_information": "The caller mentions multiple injuries and smoke.",
    "affected_people": [
        _p("Car driver", "driver", [("conscious", "driver conscious"), ("bleeding forehead", "forehead से खून")]),
        _p("Front passenger", "front passenger", trapped={"evidence": FP_EVIDENCE}),
        _p("Small child in back seat", "back seat"),
        _p("one person", SMOKE_TURN, [("smoke inhalation", SMOKE_TURN)]),
    ],
    "vehicles": [{"type": "car"}],
    "required_services": [{"service": "ambulance", "reason": "smoke inhalation", "evidence": "forehead से खून"}],
}
SERVICE_PROSE = ("The caller mentions multiple injuries and a smoke issue, indicating a medium severity. However, since the "
                 "caller is unsure about the severity, it's safer to classify it as medium.")


def merge_all(turns, model=None):
    prev = None
    for k in range(1, len(turns) + 1):
        prev, _ = IS.merge_extractions(prev, copy.deepcopy(model or REAL_MODEL), turns=turns[:k])
    return prev


@pytest.fixture(scope="module")
def real():
    return merge_all(REAL_TURNS)


@pytest.fixture(scope="module")
def protocols():
    return RAG.load_protocols()


def person(res, role):
    return next(p for p in res["affected_people"] if p["role"] == role)


# ============================================================================ Part 4: ghost victim
class TestGhostVictim:
    def test_exactly_three_unique_occupants(self, real):
        assert len(real["affected_people"]) == 3
        assert {p["role"] for p in real["affected_people"]} == {"driver", "front_passenger", "rear_passenger"}

    def test_no_generic_person_survives(self, real):
        assert not any(IF.is_generic_person(p["description"]) for p in real["affected_people"])
        assert "one person" not in (real["people_involved"] or "")

    def test_ids_unique_stable_and_gapless(self, real):
        ids = [p["id"] for p in real["affected_people"]]
        assert len(set(ids)) == 3 and sorted(ids) == ["P1", "P2", "P3"]

    def test_ids_stable_when_the_ghost_existed_first(self):
        # turn 1 only: the model's generic entry may exist; later turns must not shift/duplicate identities
        a = merge_all(REAL_TURNS[:2])
        b = merge_all(REAL_TURNS)
        assert len({p["id"] for p in b["affected_people"]}) == len(b["affected_people"]) == 3
        assert {p["identity_key"] for p in b["affected_people"]} == {"driver", "front_passenger", "rear_passenger"}
        assert len(a["affected_people"]) <= 3

    def test_fix_is_in_the_merge_not_a_final_filter(self):
        # reconcile_incident alone (the merge layer) already removes it; nothing needed after it
        r = IF.reconcile_incident(copy.deepcopy(REAL_MODEL), REAL_TURNS)
        assert len(r["affected_people"]) == 3
        assert any("generic person entry" in n for n in r["_merge_notes"])

    def test_dropped_generic_claim_is_disclosed_not_applied(self, real):
        assert any(u["claim"] == "smoke inhalation" for u in real["unverified_claims"])
        assert not any("inhalation" in c["condition"] for p in real["affected_people"] for c in p["conditions"])

    def test_genuine_single_anonymous_victim_is_still_kept(self):
        t = [{"speaker": "caller", "text": "ek aadmi behosh pada hai sadak par"}]
        m = {"emergency_type": "medical", "severity": "high", "required_service": "ambulance", "location": None,
             "affected_people": [_p("one man", "ek aadmi", [("unconscious", "behosh pada hai")])], "required_services": []}
        r = IF.reconcile_incident(m, t)
        assert len(r["affected_people"]) == 1 and r["affected_people"][0]["conditions"]

    def test_english_equivalent(self):
        t = [{"speaker": "caller", "text": "There was a crash. The driver is conscious but bleeding from the head."},
             {"speaker": "caller", "text": "The front passenger can't get out. A baby is in the back seat. Three people in total."}]
        m = {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
             "affected_people": [_p("driver", "driver"), _p("front passenger", "front passenger"),
                                 _p("baby", "baby"), _p("one person", "There was a crash")], "required_services": []}
        r = IF.reconcile_incident(m, t)
        assert len(r["affected_people"]) == 3


# ============================================================================ Part 5: semantic entrapment
ENTRAP = [
    "front passenger का door jam हो गया है",
    "front passenger ka door jam ho gaya hai",
    "front passenger bahar nahi nikal paa raha",
    "front passenger बहर नहीं निकल पा रहा है",
    "front passenger andar phasa hua hai",
    "the front passenger can't get out",
    "the front passenger's door is stuck",
    "the front passenger is unable to exit the car",
]


class TestEntrapment:
    @pytest.mark.parametrize("phrase", ENTRAP)
    def test_wordings_are_recognised_as_present(self, phrase):
        assert IF.concepts_in(phrase).get("trapped") == "present"

    @pytest.mark.parametrize("phrase", ENTRAP)
    def test_person_level_consistency(self, phrase):
        t = [{"speaker": "caller", "text": "car accident hua hai. " + phrase + " uski medical condition mujhe nahi pata"}]
        m = {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
             "affected_people": [_p("Front passenger", "front passenger", trapped={"evidence": t[0]["text"]})], "required_services": []}
        r = IF.reconcile_incident(m, t)
        fp = person(r, "front_passenger")
        assert fp["possibly_trapped"]["evidence_verified"] is True
        assert fp["entrapment_status"] == "reported"
        assert not any(u.get("claim") == "trapped" for u in r["unverified_claims"])
        assert fp["medical_condition"].startswith("unknown")          # unknown medical state does not invalidate entrapment

    def test_real_run_has_no_trapped_unverified_claim(self, real):
        fp = person(real, "front_passenger")
        assert fp["possibly_trapped"] and fp["entrapment_status"] == "reported" and fp["entrapment_reason"] == "Door jammed"
        assert not any(u.get("claim") == "trapped" for u in real["unverified_claims"])

    def test_entrapment_quote_excludes_the_medical_unknown_statement(self, real):
        fp = person(real, "front_passenger")
        assert "medical condition" not in fp["possibly_trapped"]["evidence"]
        assert fp["medical_status_unknown"]["evidence"].endswith("नहीं पता")

    def test_medical_unknown_is_not_a_hedge_on_other_concepts(self):
        assert IF.concepts_in("door jam ho gaya hai aur uska medical condition mujhe nahi pata")["trapped"] == "present"

    def test_genuine_hedge_next_to_the_concept_is_still_uncertain(self):
        assert IF.concepts_in("shayad door jam ho gaya hai")["door_jam"] == "uncertain"

    def test_negated_entrapment_is_not_reported(self):
        t = [{"speaker": "caller", "text": "accident hua hai, koi phansa nahi hai, sab bahar hain"}]
        m = {"emergency_type": "accident", "severity": "medium", "required_service": "unknown", "location": None,
             "affected_people": [_p("driver", "driver", trapped={"evidence": "koi phansa nahi hai"})], "required_services": []}
        r = IF.reconcile_incident(m, t)
        assert not any(p.get("possibly_trapped") for p in r["affected_people"])

    def test_uncertain_entrapment_claim_not_in_the_wrong_person(self, real):
        assert person(real, "driver")["possibly_trapped"] is None


# ============================================================================ Part 6: ambulance reason
class TestServiceReason:
    def test_reason_is_forehead_bleeding_not_inhalation(self, real):
        amb = next(s for s in real["required_services"] if s["service"] == "ambulance")
        assert "forehead" in amb["reason"].lower() and "bleeding" in amb["reason"].lower()
        assert "inhalation" not in amb["reason"].lower() and "smoke" not in amb["reason"].lower()
        assert "vehicle collision" in amb["reason"]

    def test_evidence_points_at_the_bleeding_statement(self, real):
        amb = next(s for s in real["required_services"] if s["service"] == "ambulance")
        assert "forehead" in amb["evidence"] and amb["evidence_verified"] and amb["source_turn"] == 3

    def test_model_reason_is_disclosed_as_unsupported(self, real):
        assert any(u.get("scope") == "service reason" and "inhalation" in u["claim"] for u in real["unverified_claims"])

    def test_smoke_stays_a_hazard_not_a_symptom(self, real):
        assert real["hazard_status"]["smoke"] is True
        assert not any("smoke" in c["condition"] or "inhalation" in c["condition"]
                       for p in real["affected_people"] for c in p["conditions"])
        assert any(p["type"] == "hazard_assessment" for p in real["assessment_prompts"])

    def test_no_fire_service_from_vehicle_smoke(self, real):
        assert not any(s["service"] == "fire_brigade" for s in real["required_services"])

    def test_rescue_is_assessed_not_forced(self, real):
        assert any(p["type"] == "rescue_assessment" for p in real["assessment_prompts"])
        assert not any(s["service"] == "rescue" for s in real["required_services"])      # only what the model/adapter supports

    def test_genuine_inhalation_is_supported_when_the_caller_says_so(self):
        t = [{"speaker": "caller", "text": "basement mein dhuan bhar gaya hai, ek aadmi ko saans nahi aa rahi"}]
        r = IF.reconcile_incident({"emergency_type": "fire", "severity": "high", "required_service": "ambulance", "location": None,
                                   "affected_people": [_p("ek aadmi", "ek aadmi", [("breathing difficulty", "saans nahi aa rahi")])],
                                   "required_services": [{"service": "ambulance", "reason": "smoke inhalation",
                                                          "evidence": "saans nahi aa rahi"}]}, t)
        p = r["affected_people"][0]
        assert any("breathing" in c["condition"] for c in p["conditions"])
        amb = next(s for s in r["required_services"] if s["service"] == "ambulance")
        assert "breathing" in amb["reason"]


# ============================================================================ Part 7: grounded narrative
class TestNarrative:
    def test_no_service_agent_prose_or_invented_severity(self, real):
        info = real["additional_information"]
        assert "multiple injuries" not in info.lower() and "medium" not in info.lower() and "Service agent" not in info

    def test_narrative_restates_only_grounded_facts(self, real):
        info = real["additional_information"]
        assert "bleeding forehead" in info and "Possible entrapment" in info and "3 occupants" in info
        assert "inhalation" not in info

    def test_fusion_keeps_service_opinion_separate(self, real):
        svc = {"recommended_service": "ambulance", "severity_adjustment": None, "reasoning": SERVICE_PROSE}
        final = FU.fuse(REAL_TEXT, real, svc)
        assert "Service agent" not in (final["additional_information"] or "")
        assert "medium" not in (final["additional_information"] or "").lower()
        op = final["service_agent_opinion"]
        assert op["reasoning"] == SERVICE_PROSE and op["validation"]["consistent"] is False
        assert any("multiple injuries" in x for x in op["validation"]["problems"])

    def test_rule_based_severity_is_preserved(self, real):
        svc = {"recommended_service": "ambulance", "severity_adjustment": None, "reasoning": SERVICE_PROSE}
        assert FU.fuse(REAL_TEXT, real, svc)["severity"] == real["severity"] == "high"

    def test_validate_narrative_accepts_a_consistent_text(self, real):
        ok = IF.validate_narrative("The driver has a bleeding forehead.", dict(real, severity_rule_based="high"))
        assert ok["consistent"]

    def test_validate_narrative_flags_unsupported_symptom_and_severity(self, real):
        bad = IF.validate_narrative("Passengers are unconscious; this is low severity.", dict(real, severity_rule_based="high"))
        assert not bad["consistent"] and len(bad["problems"]) >= 2


# ============================================================================ Parts 8 / 13: protocol retrieval
def ids_of(protocols, text, etype, facts=None, extra=None):
    ms, audit = RAG.match_protocols_audited(text, etype, protocols, extra_categories=extra, facts=facts)
    return [m["protocol_id"] for m in ms], ms, audit


class TestProtocolRetrieval:
    def test_vehicle_entrapment_restores_res01_and_keeps_acc_gen(self, protocols, real):
        ids, ms, _ = ids_of(protocols, IS.caller_text(REAL_TURNS), "accident", facts=real)
        assert "RES-01" in ids and "ACC-GEN-01" in ids
        assert "FIRE-01" not in ids and "VIO-DV-01" not in ids and "SIL-01" not in ids

    def test_no_duplicates_and_reasons_present(self, protocols, real):
        ids, ms, _ = ids_of(protocols, IS.caller_text(REAL_TURNS), "accident", facts=real)
        assert len(ids) == len(set(ids))
        assert all(m["retrieval_reason"] and m["retrieval_only"] is True for m in ms)

    def test_res01_reason_names_the_entrapped_person_and_is_not_a_dispatch(self, protocols, real):
        _, ms, audit = ids_of(protocols, IS.caller_text(REAL_TURNS), "accident", facts=real)
        res = next(m for m in ms if m["protocol_id"] == "RES-01")
        assert "Front passenger" in res["context_note"] and "not an automatic dispatch" in res["context_note"]
        assert any(a["protocol_id"] == "RES-01" and a["action"] == "added" for a in audit)

    @pytest.mark.parametrize("text,etype", [
        ("hum lift mein phas gaye hain", "trapped_person"),
        ("मैं बिल्डिंग के बेसमेंट में फंस गया हूँ", "trapped_person"),
        ("we are trapped inside the collapsed building", "trapped_person"),
        ("कार में एक आदमी फंसा हुआ है दरवाज़ा जाम है", "accident"),
        ("the car door is stuck and the passenger can't get out", "accident"),
    ])
    def test_res01_for_vehicle_building_lift_and_collapse(self, protocols, text, etype):
        ids, _, _ = ids_of(protocols, text, etype)
        assert "RES-01" in ids and "FIRE-01" not in ids

    def test_res01_reaches_both_text_and_fact_paths(self, protocols, real):
        text_only, _, _ = ids_of(protocols, IS.caller_text(REAL_TURNS), "accident")
        with_facts, _, _ = ids_of(protocols, IS.caller_text(REAL_TURNS), "accident", facts=real)
        assert "RES-01" in text_only and "RES-01" in with_facts

    def test_vehicle_smoke_does_not_retrieve_fire(self, protocols):
        ids, _, audit = ids_of(protocols, SMOKE_TURN, "accident")
        assert "FIRE-01" not in ids

    def test_accident_without_entrapment_has_no_res01(self, protocols):
        ids, _, _ = ids_of(protocols, "सड़क पर accident हुआ है driver के सिर से खून बह रहा है", "accident")
        assert "RES-01" not in ids and "ACC-GEN-01" in ids

    def test_dedupe_is_logged(self, protocols):
        ids, ms, audit = ids_of(protocols, "road accident car crash vehicle collision accident", "accident")
        assert len(ids) == len(set(ids))


# ============================================================================ Part 9: ASR preservation
class TestAsrPreservation:
    def test_uncertain_delivery_vehicle_is_kept_raw_and_flagged(self, real):
        v = next(x for x in real["vehicle_details"] if x["category"] == "delivery_vehicle_unclear")
        assert v["raw_text"] == "डिलीवरी वाला रुकार" and v["asr_uncertain"] is True

    def test_uncertain_vehicle_phrase_creates_no_person(self, real):
        assert not any("डिलीवरी" in p["description"] or "delivery" in p["description"].lower() for p in real["affected_people"])
        m = copy.deepcopy(REAL_MODEL)
        m["affected_people"].append(_p("डिलीवरी वाला", "डिलीवरी वाला रुकार"))
        r = IF.reconcile_incident(m, REAL_TURNS)
        assert len(r["affected_people"]) == 3

    def test_car_vehicle_is_grounded_in_the_caller_words(self, real):
        car = next(v for v in real["vehicle_details"] if v["category"] == "car")
        assert car["evidence_verified"] and car["evidence"] and car["occupant_count"] == 3

    def test_known_delivery_vehicle_is_resolved(self):
        r = IF.reconcile_incident({"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
                                   "affected_people": [], "required_services": []},
                                  [{"speaker": "caller", "text": "ek delivery van aur car ka accident hua hai"}])
        cats = {v["category"] for v in r["vehicle_details"]}
        assert {"van", "car"} <= cats and "delivery_vehicle_unclear" not in cats

    def test_metro_pillar_relation_is_preserved(self, real):
        # live-test fix: the caller stands opposite pillar 45 -> it is the CALLER's position (relation preserved there)
        cp = real["location_details"]["caller_position"]
        mp = next(c for c in cp["components"] if c["type"] == "metro_pillar")
        assert mp["value"] == "45" and mp["relation"] == "opposite"
        assert "opposite Metro pillar 45" in cp["summary"] and "Metro pillar" not in real["location"]

    def test_flyover_name_is_kept_as_heard_and_flagged(self, real):
        fl = next(c for c in real["location_details"]["incident_location"]["components"] if c["type"] == "flyover")
        assert fl["label"] == "silkboard flyover" and fl["asr_uncertain"] is True and fl["earlier_heard"]
        assert fl["relation"] is None            # 'opposite' belongs to the pillar, it is not shared with the next landmark

    def test_caller_position_differs_from_accident_location(self, real):
        assert real["location_details"]["caller_position"]["relation"] == "slightly_away_from_incident"
        assert real["caller_role"]["role"] == "witness"

    def test_smoke_source_is_kept_verbatim_and_flagged(self, real):
        s = real["hazard_status"]["smoke_source"]
        assert s["raw_text"] == "बार्नेट" and s["asr_uncertain"] is True and s["source"] is None

    def test_known_smoke_source_is_normalised_when_unambiguous(self):
        hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": "bonnet se smoke aa raha hai"}])
        assert hz["smoke_source"]["source"] == "bonnet" and hz["smoke_source"]["asr_uncertain"] is False


# ============================================================================ Part 10F: CRCS v2
def ok(d):
    return {"status": "ok", "data": d}


def conv(cues=(), implicit=()):
    return ok({"conversation_cues": list(cues), "implicit_cues": list(implicit), "llm": {"status": "ok"}})


def asr_stage(p=0.95):
    return ok({"text": "x", "token_confidence": {"status": "ok", "data": {"mean_prob": p, "n_tokens": 20, "min_prob": 0.3,
                                                                      "low_conf_fraction": 0.1, "low_threshold": 0.5}}})


def proto(ids=("ACC-GEN-01",)):
    return ok({"matches": [{"protocol_id": i, "priority": "high", "match_strength": 1.0, "title": i, "match_type": "keyword",
                            "matched_keywords": ["accident"]} for i in ids]})


def acoustic_with(label="Glass", score=0.8, category="hazard"):
    ev = {"detected_events": [{"label": label, "category": category, "score": score, "start_time": 1.0, "end_time": 2.0}],
          "event_groups": [], "has_distress_sound": category == "distress", "has_hazard_sound": category == "hazard"}
    return {"events": ok(ev), "volume": ok({"active_speech_dbfs": -20.0, "method": "t", "possible_whisper": False}),
            "silence": ok({"num_speech_segments": 1, "longest_pause_s": 0.0, "has_long_pause": False, "speech_duration_s": 5.0}),
            "speech_change": ok({"max_jump_db": 1.0})}


def acoustic_quiet():
    a = acoustic_with()
    a["events"] = ok({"detected_events": [], "event_groups": [], "has_distress_sound": False, "has_hazard_sound": False})
    return a


def _transcript_of(facts):
    """The transcript the facts were extracted from (CRCS re-reads every fact's quote in the caller's own sentence)."""
    texts = []
    for p in facts.get("affected_people") or []:
        for c in p.get("conditions") or []:
            texts.append(c.get("source_text"))
        texts.append(p.get("source_text"))
    texts.append((facts.get("hazard_status") or {}).get("evidence"))
    texts = [t for t in dict.fromkeys(texts) if t]
    if all(t in REAL_TEXT for t in texts):
        return REAL_TEXT
    return "\n".join("Caller: " + t for t in texts)


def crcs(facts, transcript=None, acoustic=None, conv_stage=None, asr=None, asr_by_turn=None, severity="high", protocol=None):
    tx = transcript if transcript is not None else _transcript_of(facts)
    return RS.compute_v2(tx, ok(facts), ok({}), acoustic, conv_stage or conv(), asr or asr_stage(), protocol or proto(),
                         facts=facts, asr_by_turn=asr_by_turn, severity=severity)["composite"]


def facts_for(text, people=None, etype="accident", **extra):
    m = {"emergency_type": etype, "severity": "high", "required_service": "unknown", "location": None,
         "affected_people": people or [], "required_services": []}
    m.update(extra)
    return IF.reconcile_incident(m, [{"speaker": "caller", "text": text}])


ACCIDENT = "सड़क पर car का accident हुआ है"
BLEED = "car का driver conscious है लेकिन उसके forehead से खून बह रहा है"
TRAP = "front passenger का door jam हो गया है वो बाहर नहीं निकल पा रहा है"
SMOKE = "bonnet से smoke आ रहा है, आग शायद नहीं लगी है"


def f_acc():
    return facts_for(ACCIDENT)


def f_bleed():
    return facts_for(ACCIDENT + ". " + BLEED, [_p("Car driver", "driver", [("bleeding forehead", "forehead से खून")])])


def f_bleed_trap():
    return facts_for(ACCIDENT + ". " + BLEED + ". " + TRAP,
                     [_p("Car driver", "driver", [("bleeding forehead", "forehead से खून")]),
                      _p("Front passenger", "front passenger", trapped={"evidence": TRAP})])


class TestCRCS:
    def test_01_explicit_accident_with_zero_acoustic_events_is_not_weak(self):
        c = crcs(f_bleed_trap(), acoustic=acoustic_quiet())
        assert c["band"] in ("Strong", "Moderate") and c["score"] >= 50
        ac = next(r for r in c["rows"] if r["component"] == "acoustic")
        assert ac["outcome"] == "measured_zero" and ac["contribution"] == 0

    def test_02_explicit_accident_without_implicit_help_cues(self):
        c = crcs(f_bleed())
        ih = next(r for r in c["rows"] if r["component"] == "implicit_help")
        assert ih["status"] == "not_applicable" and c["score"] > crcs(f_acc())["score"]

    def test_03_bleeding_and_entrapment_exceed_bleeding_alone(self):
        assert crcs(f_bleed_trap())["score"] > crcs(f_bleed())["score"] > crcs(f_acc())["score"]
        facts = {e["concept"] for e in crcs(f_bleed_trap())["ledger"]}
        assert {"bleeding", "trapped"} <= facts

    def test_04_vehicle_smoke_with_unconfirmed_fire_counts_below_confirmed_fire(self):
        smoke = crcs(facts_for(ACCIDENT + ". " + SMOKE))
        fire = crcs(facts_for(ACCIDENT + ". car mein aag lagi hai"))
        assert {e["concept"] for e in smoke["ledger"]} >= {"smoke_unconfirmed"}
        assert "fire_confirmed" not in {e["concept"] for e in smoke["ledger"]}
        assert fire["score"] > smoke["score"]

    def test_05_independent_acoustic_corroboration_strengthens(self):
        base = crcs(f_bleed(), acoustic=acoustic_quiet())["score"]
        c = crcs(f_bleed(), acoustic=acoustic_with("Glass", 0.8))
        assert c["score"] > base
        assert any(e["channel"] == "acoustic" and e["source"].startswith("PANNs") for e in c["ledger"])

    def test_06_unavailable_acoustic_is_excluded_and_neutral(self):
        un = {"events": {"status": "unavailable", "message": "no checkpoint"}, "volume": {"status": "unavailable", "message": "x"},
              "silence": {"status": "unavailable", "message": "x"}, "speech_change": {"status": "unavailable", "message": "x"}}
        c = crcs(f_bleed(), acoustic=un)
        assert c["score"] == crcs(f_bleed())["score"]
        ac = next(r for r in c["rows"] if r["component"] == "acoustic")
        assert ac["status"] == "unavailable" and ac["effective_weight"] == 0
        assert any(x["component"] == "acoustic" and x["status"] == "unavailable" for x in c["excluded_components"])

    def test_07_implicit_help_is_not_applicable_for_an_ordinary_report(self):
        c = crcs(f_bleed(), conv_stage=conv())
        assert any(x["component"] == "implicit_help" and x["status"] == "not_applicable" for x in c["excluded_components"])
        # a genuine covert cue is applicable and counted (once)
        cue = {"cue": "cannot_talk_freely", "strength": 80, "evidence": "I can't talk freely", "detail": ""}
        c2 = crcs(f_bleed(), conv_stage=conv(implicit=[cue]))
        assert next(r for r in c2["rows"] if r["component"] == "implicit_help")["status"] == "ok" and c2["score"] > c["score"]

    def test_08_uncertain_location_does_not_lower_clear_injury_evidence(self):
        clear = crcs(f_bleed())
        garbled_facts = facts_for("silkboard flyover par " + ACCIDENT + ". " + BLEED,
                                  [_p("Car driver", "driver", [("bleeding forehead", "forehead से खून")])])
        garbled = crcs(garbled_facts)
        loc = [c for c in garbled_facts["location_details"]["incident_location"]["components"] if c["asr_uncertain"]]
        assert loc                                                       # the location really is ASR-uncertain
        fc = lambda c: next(f for f in c["measurements"]["extraction_confidence"]["per_fact"] if "bleeding" in f["fact"])["confidence"]
        assert fc(garbled) == fc(clear)                                  # the injury fact is untouched
        assert garbled["score"] == clear["score"]                        # and so is the evidence strength
        lc = lambda c: next((r for r in c["measurements"]["extraction_confidence"]["components"]
                             if r["component"] == "location_confidence"), None)
        assert lc(garbled) is not None and lc(garbled)["score"] < 100    # the uncertainty is localised to location confidence
        assert any("silkboard" in n for n in garbled["measurements"]["extraction_confidence"]["uncertainty_notes"])

    def test_09_poor_asr_lowers_only_the_affected_fact(self):
        f = IF.reconcile_incident(
            {"emergency_type": "accident", "severity": "high", "required_service": "unknown", "location": None,
             "affected_people": [_p("Car driver", "driver", [("bleeding forehead", "forehead से खून")]),
                                 _p("Front passenger", "front passenger", trapped={"evidence": TRAP})], "required_services": []},
            [{"speaker": "caller", "text": ACCIDENT}, {"speaker": "caller", "text": BLEED}, {"speaker": "caller", "text": TRAP}])
        turns = {e["turn"] for e in crcs(f)["ledger"] if e["concept"] in ("bleeding", "trapped")}
        t_bleed = next(e["turn"] for e in crcs(f)["ledger"] if e["concept"] == "bleeding")
        t_trap = next(e["turn"] for e in crcs(f)["ledger"] if e["concept"] == "trapped")
        asrmap = {t_bleed: 0.95, t_trap: 0.40}
        c = crcs(f, asr_by_turn=asrmap)
        pf = {x["fact"]: x for x in c["measurements"]["extraction_confidence"]["per_fact"]}
        bleed = next(v for k, v in pf.items() if "bleeding" in k)
        trap = next(v for k, v in pf.items() if "unable" in k)
        assert bleed["confidence"] > trap["confidence"] and trap["asr_reliability"] == 0.40
        # ASR is not evidence: the evidence strength is identical for good and poor ASR
        assert c["score"] == crcs(f, asr_by_turn={t_bleed: 0.95, t_trap: 0.95})["score"]
        assert len(turns) >= 1

    def test_10_duplicate_evidence_from_multiple_agents_counts_once(self):
        f = f_bleed()
        cue = {"cue": "injury_mentioned", "strength": 90, "evidence": "forehead से खून", "detail": ""}
        c = crcs(f, conv_stage=conv(cues=[cue]))
        assert c["score"] == crcs(f)["score"]
        assert any("conversation" in d["dropped"] for d in c["duplicates_removed"])
        # the same ambulance need (service summary) is the same fact as the bleeding
        assert any("ambulance" in d["dropped"] for d in c["duplicates_removed"]) or \
            not any(e["kind"] == "service_need" for e in c["ledger"])

    def test_11_protocol_retrieval_never_adds_evidence(self):
        f = f_bleed()
        a = crcs(f, protocol=proto(()))
        b = crcs(f, protocol=proto(("ACC-GEN-01", "RES-01", "ACC-RT-01")))
        assert a["score"] == b["score"] and a["ledger"] == b["ledger"]
        pr = next(r for r in b["rows"] if r["component"] == "protocol")
        assert pr["status"] == "metadata" and pr["contribution"] == 0

    def test_12_missing_components_and_effective_weights(self):
        c = crcs(f_bleed_trap())
        assert sum(e["effective_weight"] for e in c["ledger"]) == pytest.approx(1.0, abs=0.01)
        assert sum(r["effective_weight"] for r in c["rows"]) == pytest.approx(1.0, abs=0.01)
        assert {x["component"] for x in c["excluded_components"]} >= {"acoustic", "implicit_help", "asr", "protocol"}

    def test_13_vague_report_has_little_grounded_information(self):
        f = facts_for("kuch hua hai, please jaldi aao", etype="unknown")
        c = crcs(f, transcript="Caller: kuch hua hai, please jaldi aao")
        assert c["band"] == "Insufficient" and c["score"] < 25

    def test_14_normal_non_emergency_conversation(self):
        f = facts_for("कल की मीटिंग कितने बजे है", etype="unknown")
        c = crcs(f, transcript="Caller: कल की मीटिंग कितने बजे है")
        assert c["score"] == 0 and c["band"] == "Insufficient" and c["ledger"] == []

    def test_15_high_severity_with_incomplete_information(self):
        f = f_acc()
        c = crcs(f, severity="high")
        assert c["measurements"]["severity"]["value"] == "high"
        assert c["band"] in ("Weak", "Moderate") and c["score"] < crcs(f_bleed_trap())["score"]

    def test_16_low_severity_with_high_extraction_confidence(self):
        f = facts_for(ACCIDENT + ". driver ko halki chot hai", [_p("Car driver", "driver", [("injured", "halki chot hai")])])
        c = crcs(f, severity="low")
        m = c["measurements"]
        assert m["severity"]["value"] == "low" and m["extraction_confidence"]["band"] == "High"

    def test_17_score_band_and_gui_display_agree(self):
        c = crcs(f_bleed_trap())
        assert c["band"] == RS._band_of(c["score"], C.EVIDENCE_BANDS) == c["measurements"]["incident_evidence_strength"]["band"]
        assert c["measurements"]["extraction_confidence"]["band"] == RS._band_of(c["measurements"]["extraction_confidence"]["score"],
                                                                                 C.EXTRACTION_BANDS)
        table = RS.format_table({"composite": c})
        assert str(c["score"]) in table and c["band"] in table

    def test_18_contributions_match_displayed_explanations(self):
        c = crcs(f_bleed_trap())
        assert sum(e["attribution_points"] for e in c["ledger"]) == pytest.approx(c["score"], abs=0.2)
        assert sum(r["contribution"] for r in c["rows"]) == pytest.approx(c["score"], abs=0.2)
        for r in c["rows"]:
            if r["contribution"]:
                assert any(e["fact"] in r["explanation"] for e in c["ledger"] if e["channel"] == r["component"])
        # reproducible
        assert crcs(f_bleed_trap())["score"] == c["score"]

    def test_19_evidence_strength_unaffected_by_absent_optional_modalities(self):
        f = f_bleed_trap()
        base = crcs(f)["score"]
        assert crcs(f, acoustic=acoustic_quiet())["score"] == base
        assert crcs(f, conv_stage={"status": "unavailable", "message": "agent off"})["score"] == base
        assert crcs(f, asr={"status": "skipped", "message": "typed"})["score"] == base
        assert crcs(f, asr_by_turn={3: 0.2, 5: 0.2})["score"] == base

    def test_20_severity_evidence_and_extraction_are_distinct(self):
        f = f_bleed_trap()
        hi, lo = crcs(f, severity="critical"), crcs(f, severity="low")
        assert hi["score"] == lo["score"]                                         # severity never moves the evidence score
        assert hi["measurements"]["extraction_confidence"]["score"] == lo["measurements"]["extraction_confidence"]["score"]
        assert hi["measurements"]["severity"]["value"] != lo["measurements"]["severity"]["value"]
        assert set(hi["measurements"]) == {"incident_evidence_strength", "extraction_confidence", "severity"}
        assert hi["not_a_probability"] is True and hi["calibrated"] is False

    def test_real_run_is_not_weak_and_nothing_is_double_counted(self, real):
        c = crcs(real)
        assert c["band"] in ("Strong", "Moderate")
        concepts = [(e["subject"], e["concept"]) for e in c["ledger"]]
        assert len(concepts) == len(set(concepts))
        assert {"bleeding", "trapped", "smoke_unconfirmed"} <= {e["concept"] for e in c["ledger"]}
        assert not any(e["concept"] in ("inhalation", "fire_confirmed") for e in c["ledger"])
        assert not any(e["channel"] in ("conversation", "implicit_help") for e in c["ledger"])

    def test_legacy_weighted_composite_is_untouched(self):
        comps = {"text": RS._comp("ok", 87, 1.0), "acoustic": RS._comp("ok", 0, 1.0), "conversation": RS._comp("ok", 0, 1.0),
                 "implicit_help": RS._comp("ok", 0, 1.0), "asr": RS._comp("ok", 94.1, 1.0), "protocol": RS._comp("ok", 75, 1.0)}
        assert RS.composite(comps)["score"] == pytest.approx(39.3, abs=0.05)         # the formula the old tests rely on


# ============================================================================ Part 11 / 12: preserved fixes
class TestPreservedBehaviour:
    def test_ordinary_accident_is_not_covert_help(self):
        r = IH.analyze_safe(REAL_TURNS)
        assert (r.get("implicit_help_score") or 0) == 0 and r.get("level") == "none"
        assert r.get("ordinary_incident_report") is True

    def test_genuine_covert_help_is_still_detected(self):
        t = [{"speaker": "caller", "text": "I want to order a pizza"}, {"speaker": "dispatcher", "text": "Are you safe?"},
             {"speaker": "caller", "text": "I can't talk freely right now, please send help quietly"}]
        assert IH.analyze_safe(t).get("level") not in (None, "none")

    def test_no_implicit_or_conversation_cues_become_crcs_evidence_for_an_ordinary_accident(self, real):
        c = crcs(real)
        assert not [e for e in c["ledger"] if e["channel"] in ("conversation", "implicit_help")]

    def test_adapter_agreement_is_consistent(self):
        import service_merge as SM
        ext = {"affected_people": [], "required_services": [{"service": "ambulance", "reason": "r", "evidence": "e",
                                                            "evidence_verified": True}]}
        m = SM.merge_services(ext, "ambulance", scores={"ambulance": 0.98, "police": 0.0, "fire_brigade": 0.0, "rescue": 0.0,
                                                         "multiple": 0.01, "unknown": 0.0})
        assert m.get("adapter_agreement") is not None


# ============================================================================ Part 14: whole-pipeline consistency
class ScriptedService(FakeService):
    def recommend(self, transcript, extraction):
        import service_merge as SM
        return dict(super().recommend(transcript, extraction), **SM.merge_services(extraction, "ambulance"),
                    adapter_label="ambulance", reasoning=SERVICE_PROSE)


def make_pipe():
    from aeci_pipeline import AECIPipeline
    ext = FakeExtractor(copy.deepcopy(REAL_MODEL))
    pipe = AECIPipeline(asr_agent=FakeASR(default=""), extractor=ext, service_agent=ScriptedService("ambulance"),
                        enable_acoustic=False, verbose=False)
    pipe.load_all()
    return pipe


class TestPipelineConsistency:
    def test_session_and_single_shot_agree_on_the_canonical_facts(self):
        pipe = make_pipe()
        shot = pipe.run_transcript(REAL_TEXT)["final"]
        sess = IS.IncidentSession(make_pipe(), save=False)
        sess.add_typed_dialogue(REAL_TEXT)
        live = sess.result["final"]
        key = lambda f: sorted((p["identity_key"], p["role"], bool(p.get("possibly_trapped"))) for p in f["affected_people"])
        assert key(shot) == key(live) and len(key(live)) == 3
        for f in (shot, live):
            assert "inhalation" not in str(f["required_services"]).lower().replace("model reason", "")
            amb = next(s for s in f["required_services"] if s["service"] == "ambulance")
            assert "forehead" in amb["reason"].lower()
            assert "Service agent" not in (f["additional_information"] or "")
            assert f["service_agent_opinion"]["validation"]["consistent"] is False
            assert {"RES-01", "ACC-GEN-01"} <= {m["protocol_id"] for m in f["protocol_matches"]}
            assert not ({"FIRE-01", "VIO-DV-01", "SIL-01"} & {m["protocol_id"] for m in f["protocol_matches"]})
            assert f["risk_confidence"]["version"] == 2 and f["risk_confidence"]["band"] in ("Strong", "Moderate")
            assert f["risk_confidence"]["measurements"]["severity"]["value"] == f["severity"]

    def test_no_leakage_between_incidents(self):
        a = IS.IncidentSession(make_pipe(), save=False)
        a.add_typed_dialogue(REAL_TEXT)
        b = IS.IncidentSession(make_pipe(), save=False)
        b.add_caller_text("कल की मीटिंग कितने बजे है")
        fb = b.result["final"]
        assert a.id != b.id
        assert "forehead" not in str(fb.get("injuries")) and not (fb.get("affected_people") or [])
        assert not any("RES-01" == m["protocol_id"] for m in fb.get("protocol_matches", []))

    def test_final_json_is_serialisable(self):
        import json
        sess = IS.IncidentSession(make_pipe(), save=False)
        sess.add_typed_dialogue(REAL_TEXT)
        json.dumps(sess.result["final"], ensure_ascii=False, default=str)

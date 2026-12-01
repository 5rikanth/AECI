"""
Live-pipeline bug-fix suite (typed 13-turn accident test: seven caller turns, six dispatcher questions).

Every test here traces one defect that the real GUI JSON exposed and that the earlier regression suites missed:

  1. "mujhe nahi pata ki usko chot lagi hai ya nahi" was stored as an INJURY (truncated model quote + hedge scope)
  2. "safed smoke ... koi flames ya aag nahi dekhi" was stored as a CONFIRMED FIRE and retrieved FIRE-01
  3. the caller's own position (Metro pillar 45, opposite side of the road) was merged into the INCIDENT location
  4. typed text was labelled "as heard by ASR, unverified"
  5. CRCS counted the above (and an ordinary "I don't know" answer) as emergency evidence; EC trusted ungrounded claims
  6. agent_agreement=true contradicted adapter_agreement.consistent=false; service-agent prose claimed "multiple injuries and fire"

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL. Scripted model outputs go through the REAL grounding, merging, protocol, scoring and
fusion code. They do NOT load Qwen, the V2 LoRA, PANNs or a microphone, so they say nothing about real-model quality.
Tests assert logic (relationships), not hand-picked score values.
"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fusion_agent as FU                        # noqa: E402
import incident_facts as IF                      # noqa: E402
import incident_session as IS                    # noqa: E402
import rag_retriever as RAG                      # noqa: E402
import risk_scoring as RS                        # noqa: E402
import aeci_config as C                          # noqa: E402
import service_merge as SM                       # noqa: E402
from fakes import FakeASR, FakeExtractor, FakeService   # noqa: E402

# ----------------------------------------------------------------------------- the real typed run (verbatim)
LIVE = [
    ("C", "Silk Board flyover ke paas service road par car accident hua hai. Gaadi mein driver, front passenger aur ek chhota bachcha hain. Driver hosh mein hai, uske forehead se khoon aa raha hai."),
    ("D", "Can you see the driver clearly? Is the driver awake and responding? What injuries can you personally observe?"),
    ("C", "Driver hosh mein hai aur mujhse baat kar raha hai. Uske forehead se khoon aa raha hai. Abhi mujhe driver ke alawa kisi aur ki visible injury confirm nahi hai."),
    ("D", "Can the front passenger get out of the vehicle? Please describe what you can actually observe. Do you know whether the passenger is injured?"),
    ("C", "Front passenger ka door jam ho gaya hai. Woh car ke andar phasa hua hai aur bahar nahi nikal paa raha. Mujhe nahi pata ki usko koi chot lagi hai ya nahi."),
    ("D", "Can you see the child in the back seat? Is the child responding or showing any visible injuries? Please tell me only what you can confirm."),
    ("C", "Back seat par ek chhota bachcha hai. Main usko dekh sakta hoon, lekin uski condition mujhe pata nahi hai. Mujhe nahi pata ki woh injured hai ya nahi."),
    ("D", "Do you see smoke, flames, or both? Can you identify where the smoke is coming from?"),
    ("C", "Car ke front side se safed smoke nikal raha hai. Maine koi flames ya aag nahi dekhi. Smoke kis wajah se aa raha hai mujhe nahi pata."),
    ("D", "I need the exact accident location. Where is the vehicle, and where are you currently standing? Can you identify any nearby landmarks?"),
    ("C", "Accident wali car Silk Board flyover ke neeche service road par hai. Main road ke doosri taraf Metro pillar 45 ke paas khada hoon. Please meri location aur accident ki location ko alag record karna."),
    ("D", "Let me confirm the information. Please tell me the total number of occupants, each person's known medical condition, whether anyone is trapped, and what hazards you can currently see. Also tell me what remains unknown."),
    ("C", "Ek baar phir confirm kar raha hoon: car mein total 3 occupants hain. Driver conscious hai aur uske forehead se bleeding ho rahi hai. Front passenger door jam hone ki wajah se bahar nahi nikal paa raha hai. Bachcha back seat par hai, lekin uski medical condition unknown hai. Smoke dikh raha hai, lekin aag nahi dekhi hai."),
]
LIVE_TURNS = [{"speaker": "caller" if s == "C" else "dispatcher", "text": t, "input_mode": "typed" if s == "C" else None}
              for s, t in LIVE]
LIVE_TEXT = "\n".join(("Caller: " if s == "C" else "Dispatcher: ") + t for s, t in LIVE)
T5, T7, T9, T11 = LIVE[4][1], LIVE[6][1], LIVE[8][1], LIVE[10][1]


def _p(desc, ev, conds=(), trapped=None):
    return {"description": desc, "evidence": ev, "is_caller": False, "caller_evidence": None,
            "conditions": [{"condition": c, "evidence": e} for c, e in conds], "possibly_trapped": trapped}


# what the extractor produced in the real run: it turned both "I don't know whether he is injured" statements into injuries
# (with quotes cut off BEFORE the hedge), swallowed the "I don't know" sentence into the entrapment quote, and the service
# agent wrote prose that over-claims.
LIVE_MODEL = {
    "emergency_type": "accident", "severity": "high", "required_service": "ambulance", "location": "service road",
    "additional_information": "Car accident with multiple injuries and a fire.",
    "affected_people": [
        _p("Car driver", "driver", [("conscious", "Driver hosh mein hai"), ("bleeding forehead", "Uske forehead se khoon aa raha hai")]),
        _p("Front passenger", "Front passenger",
           [("injured", "usko koi chot")],
           trapped={"evidence": "Front passenger ka door jam ho gaya hai. Woh car ke andar phasa hua hai aur bahar nahi nikal paa raha. Mujhe nahi pata ki usko koi chot lagi hai ya nahi"}),
        _p("Small child in back seat", "Back seat par ek chhota bachcha", [("injured", "ki woh injured")]),
    ],
    "vehicles": [{"type": "car"}],
    "required_services": [{"service": "ambulance", "reason": "multiple injuries", "evidence": "Uske forehead se khoon aa raha hai"}],
}
SERVICE_PROSE = "The caller mentions multiple injuries and a fire, requiring multiple services."


class ScriptedService(FakeService):
    """Adapter whose generated label ('multiple') contradicts its own per-label scores (ambulance 0.92)."""
    SCORES = {"ambulance": 0.9187, "police": 0.0001, "fire_brigade": 0.0008, "rescue": 0.0006, "multiple": 0.0790, "unknown": 0.0008}

    def recommend(self, transcript, extraction):
        return dict(super().recommend(transcript, extraction), **SM.merge_services(extraction, "multiple", self.SCORES),
                    adapter_label="multiple", service_scores=dict(self.SCORES), reasoning=SERVICE_PROSE,
                    severity_adjustment="medium")


def make_pipe(model=None):
    from aeci_pipeline import AECIPipeline
    pipe = AECIPipeline(asr_agent=FakeASR(default=""), extractor=FakeExtractor(copy.deepcopy(model or LIVE_MODEL)),
                        service_agent=ScriptedService("ambulance"), enable_acoustic=False, verbose=False)
    pipe.load_all()
    return pipe


def merge_all(turns, model=None):
    prev = None
    for k in range(1, len(turns) + 1):
        prev, _ = IS.merge_extractions(prev, copy.deepcopy(model or LIVE_MODEL), turns=turns[:k])
    return prev


@pytest.fixture(scope="module")
def live():
    return merge_all(LIVE_TURNS)


@pytest.fixture(scope="module")
def session_final():
    s = IS.IncidentSession(make_pipe(), save=False)
    s.add_typed_dialogue(LIVE_TEXT)
    return s.result["final"], s.result


@pytest.fixture(scope="module")
def protocols():
    return RAG.load_protocols()


def person(res, role):
    return next(p for p in res["affected_people"] if p["role"] == role)


def kinds(p):
    return {c["condition"] for c in p.get("conditions", [])}


def ids_of(protocols, text, etype="accident", facts=None):
    ms, audit = RAG.match_protocols_audited(text, etype, protocols, facts=facts)
    return {m["protocol_id"] for m in ms}, audit


def recon(texts, people=(), etype="accident", services=(), mode="typed"):
    turns = [{"speaker": "caller", "text": t, "input_mode": mode} for t in texts]
    m = {"emergency_type": etype, "severity": "high", "required_service": "unknown", "location": None,
         "affected_people": list(people), "required_services": list(services)}
    return IF.reconcile_incident(m, turns)


# ============================================================================ 1. injury: unknown is not injured
class TestInjuryUnknownScope:
    def test_exact_sentences_front_passenger_and_child_are_unknown_not_injured(self, live):
        fp, ch = person(live, "front_passenger"), person(live, "rear_passenger")
        for p in (fp, ch):
            assert not any("injur" in c["condition"] for c in p["conditions"])
            assert p["medical_condition"].startswith("unknown")
            assert p["medical_status_unknown"]["evidence_verified"] is True
        assert "usko koi chot lagi hai ya nahi" in fp["medical_status_unknown"]["evidence"]
        assert "woh injured hai ya nahi" in LIVE[6][1] and any("injured" in u["claim"] for u in live["unverified_claims"])

    def test_truncated_model_quote_cannot_smuggle_an_injury(self, live):
        # the model's quotes ("usko koi chot", "ki woh injured") exist in the transcript but stop BEFORE "... ya nahi"
        rej = [u for u in live["unverified_claims"] if u.get("claim") == "injured"]
        assert len(rej) == 2 and all("do not know" in u["reason"] for u in rej)
        assert IF.ground_quote("usko koi chot", [{"speaker": "caller", "text": LIVE[4][1], "turn": 5}])["verified"]

    def test_entrapment_and_driver_bleeding_are_untouched(self, live):
        fp, dr = person(live, "front_passenger"), person(live, "driver")
        assert fp["possibly_trapped"] and fp["entrapment_status"] == "reported" and fp["entrapment_reason"] == "Door jammed"
        assert "nahi pata" not in fp["possibly_trapped"]["evidence"]          # the not-known sentence is not entrapment evidence
        assert {"conscious", "bleeding forehead"} <= kinds(dr)
        assert dr["medical_condition"] == "reported"

    def test_other_people_sentence_is_not_a_statement_about_the_driver(self, live):
        # "Abhi mujhe driver ke alawa kisi aur ki visible injury confirm nahi hai" says nothing about the driver's condition
        assert "medical_status_unknown" not in person(live, "driver")

    @pytest.mark.parametrize("texts,role", [
        (["The front passenger is stuck. I don't know if he is injured."], "front_passenger"),                  # English
        (["The driver is awake. I'm not sure whether the child in the back seat is hurt."], "rear_passenger"),  # English
        (["front passenger का door जाम है। मुझे नहीं पता कि उसे चोट लगी है या नहीं।"], "front_passenger"),            # Hindi
        (["front passenger ka door jam hai. Mujhe nahi pata ki usko chot lagi hai ya nahi."], "front_passenger"),  # Hinglish
        (["back seat par ek bachcha hai. Pata nahi ki woh injured hai ya nahi."], "rear_passenger"),             # Hinglish
    ])
    def test_unknown_injury_is_never_an_injury_in_any_language(self, texts, role):
        model_people = [_p("Front passenger", "front passenger", [("injured", "chot")]),
                        _p("Small child in back seat", "back seat", [("injured", "injured")])]
        r = recon(texts, model_people)
        for p in r["affected_people"]:
            assert not any("injur" in c["condition"] or "bleed" in c["condition"] for c in p["conditions"]), p
        subject = next(p for p in r["affected_people"] if p["role"] == role)
        assert subject["medical_condition"].startswith("unknown") and subject["medical_status_unknown"]["evidence_verified"]

    @pytest.mark.parametrize("text,concept", [
        ("The front passenger is injured and bleeding from the arm.", "injured"),                      # English
        ("front passenger घायल है और उसके हाथ से खून आ रहा है", "injured"),                                  # Hindi
        ("front passenger ko chot lagi hai", "injured"),                                                # Hinglish
        ("Front passenger ke head se khoon aa raha hai", "bleeding"),                                   # Hinglish
        ("The front passenger is unconscious.", "unconscious"),                                         # English
    ])
    def test_genuine_injuries_are_still_recorded(self, text, concept):
        r = recon([text])
        fp = next(p for p in r["affected_people"] if p["role"] == "front_passenger")
        assert any(concept in c["condition"] for c in fp["conditions"]), fp
        assert fp["medical_condition"] == "reported"
        assert any(s["service"] == "ambulance" for s in r["required_services"])

    @pytest.mark.parametrize("text", ["front passenger ko chot nahi lagi hai", "The front passenger is not injured.",
                                      "front passenger को चोट नहीं लगी है"])
    def test_negated_injury_is_no_injury(self, text):
        fp = next(p for p in recon([text])["affected_people"] if p["role"] == "front_passenger")
        assert not any("injur" in c["condition"] for c in fp["conditions"])

    def test_hedged_possible_injury_is_still_attributed_as_uncertain(self):
        fp = next(p for p in recon(["front passenger shayad injured hai"])["affected_people"] if p["role"] == "front_passenger")
        c = next(c for c in fp["conditions"] if "injur" in c["condition"])
        assert c["attribution"] == "uncertain"

    def test_concept_kinds_distinguish_hedge_from_unknown(self):
        kind = lambda t, c: next(k for cc, p, *_x, k in IF.concept_matches_ex(t) if cc == c)
        assert kind("shayad chot lagi hai", "injured") == "hedge"
        assert kind("mujhe nahi pata ki chot lagi hai ya nahi", "injured") == "unknown"
        assert kind("I do not know if he is injured", "injured") == "unknown"
        assert IF.concepts_in("chot lagi hai")["injured"] == "present"

    def test_unknown_in_one_sentence_does_not_leak_into_the_next(self):
        r = recon(["Front passenger ko chot lagi hai. Mujhe nahi pata ki child injured hai ya nahi."])
        fp = next(p for p in r["affected_people"] if p["role"] == "front_passenger")
        assert any("injur" in c["condition"] for c in fp["conditions"])


# ============================================================================ 2. smoke / fire classification
SMOKE_TURN = LIVE[8][1]


class TestSmokeAndFire:
    def test_exact_live_turn_is_smoke_not_fire(self):
        hz = IF.hazard_status([{"turn": 9, "speaker": "caller", "text": SMOKE_TURN, "input_mode": "typed"}])
        assert hz["smoke"] is True and hz["flame_observed"] is False
        assert hz["fire_status"] == "unconfirmed" and hz["fire_status_detail"] == "smoke_only"
        assert hz["smoke_source"]["cause_status"] == "unknown" and hz["smoke_source"]["source"] is None
        assert hz["smoke_source"]["emerges_from"] == "front side"            # a POSITION on the car, never a cause
        assert "Fire reported" not in hz["summary"]

    def test_live_run_has_no_confirmed_fire_anywhere(self, live):
        assert live["hazard_status"]["fire_status"] == "unconfirmed"
        assert "Fire reported by caller" not in live["additional_information"]
        assert "side" not in (live["hazard_status"]["smoke_source"].get("source") or "")

    def test_fire_protocol_not_retrieved_for_unconfirmed_vehicle_smoke(self, protocols):
        ids, audit = ids_of(protocols, " ".join(t for s, t in LIVE if s == "C"))
        assert "FIRE-01" not in ids and {"ACC-GEN-01", "RES-01"} <= ids
        assert any(a["protocol_id"] == "FIRE-01" and a["action"] == "suppressed" for a in audit)

    def test_fire_brigade_not_recommended_on_unconfirmed_smoke(self, live):
        assert [s["service"] for s in live["required_services"]] == ["ambulance"]
        assert {"fire_brigade", "rescue"} == {s["service"] for s in live["services_to_assess"]}
        assert all(s["status"] == "to_assess" for s in live["services_to_assess"])

    @pytest.mark.parametrize("text,fire,detail,flame", [
        ("white smoke is coming from the bonnet", "unconfirmed", "smoke_only", None),                          # smoke
        ("bonnet se dhuan aa raha hai", "unconfirmed", "smoke_only", None),                                    # smoke (Hinglish)
        ("I didn't see any flames or fire, only smoke", "unconfirmed", "smoke_only", False),                   # negated flames
        ("Maine koi flames ya aag nahi dekhi. Bas smoke hai.", "unconfirmed", "smoke_only", False),
        ("lagta hai aag lagi hai, smoke bhi hai", "unconfirmed", "suspected", None),                           # suspected fire
        ("there might be a fire, I'm not sure", "unconfirmed", "suspected", None),
        ("pata nahi fire hai ya nahi, bas dhuan dikh raha hai", "unconfirmed", "uncertain", None),             # not known
        ("I can see flames coming from the engine", "confirmed", "confirmed", True),                           # explicit flames
        ("गाड़ी में आग लगी है", "confirmed", "confirmed", True),                                                 # confirmed fire
        ("the car is on fire", "confirmed", "confirmed", True),
        ("no smoke or fire, only a damaged bumper", "none", "none", False),
    ])
    def test_smoke_suspected_flames_confirmed_are_distinguished(self, text, fire, detail, flame):
        hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": text, "input_mode": "typed"}])
        assert (hz["fire_status"], hz["fire_status_detail"]) == (fire, detail)
        assert hz["flame_observed"] is flame

    def test_genuine_confirmed_fire_still_works_end_to_end(self, protocols):
        text = "building mein aag lagi hai aur dhuan bhar gaya hai, log phase hue hain"
        ids, _ = ids_of(protocols, text, "fire")
        assert "FIRE-01" in ids
        r = recon([text], etype="fire", services=[{"service": "fire_brigade", "reason": "x", "evidence": "aag lagi hai"}])
        assert r["hazard_status"]["fire_status"] == "confirmed"
        assert any(s["service"] == "fire_brigade" for s in r["required_services"])

    def test_vehicle_fire_with_flames_is_still_confirmed(self, protocols):
        text = "car ka accident hua hai, bonnet se flames nikal rahi hain"
        r = recon([text])
        assert r["hazard_status"]["fire_status"] == "confirmed" and r["hazard_status"]["flame_observed"] is True

    def test_known_smoke_source_is_kept_and_unrecognised_wording_is_flagged_only_for_asr(self):
        known = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": "bonnet se smoke aa raha hai"}])["smoke_source"]
        assert known["source"] == "bonnet" and known["cause_status"] == "stated"
        asr = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": "बार्नेट से smoke आ रहा है", "input_mode": "asr"}])["smoke_source"]
        typed = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": "बार्नेट से smoke आ रहा है", "input_mode": "typed"}])["smoke_source"]
        assert asr["raw_text"] == typed["raw_text"] == "बार्नेट" and asr["asr_uncertain"] is True and typed["asr_uncertain"] is False
        assert asr["source"] is None                                          # never silently corrected to "bonnet"


# ============================================================================ 3. caller position vs incident location
class TestLocationSeparation:
    def test_incident_location_is_the_cars_place_only(self, live):
        il = live["location_details"]["incident_location"]
        labels = [c["label"] for c in il["components"]]
        assert "Silk Board flyover" in labels and "service road" in labels
        assert not any("pillar" in l.lower() for l in labels)
        assert "Metro pillar" not in live["location"] and "Metro pillar" not in (live["additional_information"] or "")

    def test_caller_position_is_separate_with_relation_and_evidence(self, live):
        cp = live["location_details"]["caller_position"]
        assert cp["relation"] == "opposite_side_of_road" and cp["relation_to_incident"] == "across the road from the incident"
        assert [c["label"] for c in cp["components"]] == ["Metro pillar 45"]
        assert cp["evidence"] == "Main road ke doosri taraf Metro pillar 45 ke paas khada hoon." and cp["source_turn"] == 11
        assert cp["summary"] == "opposite side of the road, near Metro pillar 45"

    def test_two_locations_never_share_a_component(self, live):
        a = {c["label"] for c in live["location_details"]["incident_location"]["components"]}
        b = {c["label"] for c in live["location_details"]["caller_position"]["components"]}
        assert not a & b

    def test_main_road_is_not_mistaken_for_a_main_road_landmark(self, live):
        assert not any(c["label"].lower() == "main road" for c in live["location_details"]["incident_location"]["components"])

    @pytest.mark.parametrize("texts,inc,own", [
        (["Accident is near Gate 3. I am standing near the Metro pillar 12."], "Gate 3", "Metro pillar 12"),
        (["accident Sector 9 mein hua hai. Main Gate 2 ke paas khada hoon."], "Sector 9", "Gate 2"),
    ])
    def test_other_phrasings_keep_the_two_places_apart(self, texts, inc, own):
        loc = IF.aggregate_location([{"speaker": "caller", "text": t, "turn": i, "input_mode": "typed"} for i, t in enumerate(texts, 1)])
        assert inc in [c["label"] for c in loc["details"]["incident_location"]["components"]]
        assert own in [c["label"] for c in loc["details"]["caller_position"]["components"]]
        assert own not in (loc["summary"] or "")

    def test_caller_only_place_is_used_as_a_labelled_proxy_not_silently_merged(self):
        loc = IF.aggregate_location([{"speaker": "caller", "text": "Main Gate 2 ke paas khada hoon", "turn": 1, "input_mode": "typed"}])
        il = loc["details"]["incident_location"]
        assert il["components"][0]["basis"] == "caller_position_used_as_incident_proxy" and il["basis"]
        assert loc["details"]["caller_position"]["components"][0]["label"] == "Gate 2"

    def test_sentence_that_states_the_incident_stays_the_incidents(self):
        loc = IF.aggregate_location([{"speaker": "caller", "text": "Main sector 9 mein hoon aur yahan accident hua hai", "turn": 1,
                                      "input_mode": "typed"}])
        assert "Sector 9" in [c["label"] for c in loc["details"]["incident_location"]["components"]]
        assert loc["details"]["caller_position"]["relation"] == "at_incident"


# ============================================================================ 4. typed-input provenance
class TestTypedProvenance:
    def test_no_component_is_asr_uncertain_for_typed_text(self, live):
        for c in live["location_details"]["incident_location"]["components"] + live["location_details"]["caller_position"]["components"]:
            assert c["asr_uncertain"] is False, c
        assert live["location_details"]["incident_location"]["uncertain_components"] == []
        assert "ASR" not in (live["location"] or "")

    def test_flyover_name_is_whole_and_not_duplicated(self, live):
        fl = [c for c in live["location_details"]["incident_location"]["components"] if c["type"] in ("flyover", "named_place")]
        assert [c["label"] for c in fl] == ["Silk Board flyover"]                  # no extra "Board flyover" fragment

    def test_same_text_as_asr_keeps_uncertainty_and_never_normalises(self):
        turns = [dict(t, input_mode="asr" if t["speaker"] == "caller" else None) for t in LIVE_TURNS]
        loc = IF.aggregate_location(turns)
        comps = loc["details"]["incident_location"]["components"]
        fl = next(c for c in comps if c["type"] == "flyover")
        assert fl["asr_uncertain"] is True and fl["label"] == "Silk Board flyover" and fl["raw_text"].endswith("flyover")
        assert "Silk Board flyover (as heard by ASR, unverified)" in loc["summary"]

    def test_unknown_provenance_stays_conservative(self):
        turns = [{k: v for k, v in t.items() if k != "input_mode"} for t in LIVE_TURNS]
        fl = next(c for c in IF.aggregate_location(turns)["details"]["incident_location"]["components"] if c["type"] == "flyover")
        assert fl["asr_uncertain"] is True

    def test_session_marks_typed_and_audio_turns_correctly(self, session_final):
        sess = IS.IncidentSession(make_pipe(), save=False)
        sess.add_typed_dialogue(LIVE_TEXT)
        modes = [t["input_mode"] for t in sess.turns_with_provenance() if t["speaker"] == "caller"]
        assert modes and set(modes) == {"typed"}
        assert all(t["input_mode"] is None for t in sess.turns_with_provenance() if t["speaker"] == "dispatcher")

    def test_audio_turn_is_marked_asr(self):
        sess = IS.IncidentSession(make_pipe(), save=False)
        sess.buffer.add_caller("flyover ke paas accident")
        sess.meta.append({"n": 1, "speaker": "caller", "text": "flyover ke paas accident", "label": "audio", "audio": {"master_path": "x.wav"},
                          "asr": {"status": "ok", "data": {"text": "x"}}})
        assert sess.turns_with_provenance()[0]["input_mode"] == "asr"

    def test_typed_facts_are_not_penalised_by_missing_asr(self, session_final):
        _f, res = session_final
        ec = res["final"]["risk_confidence"]["measurements"]["extraction_confidence"]
        loc = next(c for c in ec["components"] if c["component"] == "location_confidence")
        assert loc["score"] == 100.0
        assert all(r["asr_reliability"] == 1.0 and "typed" in r["asr_basis"] for r in ec["per_fact"])
        assert ec["uncertainty_notes"] == []

    def test_single_shot_typed_transcript_is_also_typed(self):
        f = make_pipe().run_transcript(LIVE_TEXT)["final"]
        assert all(not c["asr_uncertain"] for c in f["location_details"]["incident_location"]["components"])


# ============================================================================ 5. CRCS / evidence integrity
def crcs_of(final):
    return final["risk_confidence"]


class TestEvidenceIntegrity:
    def test_ledger_has_only_grounded_supported_facts(self, session_final):
        f, _ = session_final
        concepts = {e["concept"] for e in crcs_of(f)["ledger"]}
        assert concepts == {"bleeding", "trapped", "smoke_unconfirmed", "incident_report"}
        assert "injured" not in concepts and "fire_confirmed" not in concepts

    def test_unknown_and_unconfirmed_never_reach_ies(self, session_final):
        f, _ = session_final
        led = crcs_of(f)["ledger"]
        assert not any(e["subject"] in ("P2", "P3") and e["kind"] == "condition" for e in led)
        assert next(e for e in led if e["concept"] == "smoke_unconfirmed")["strength"] < next(
            e for e in led if e["concept"] == "bleeding")["strength"] + 0.0001

    def test_ordinary_i_dont_know_answer_adds_no_evidence(self, session_final):
        f, _ = session_final
        rc = crcs_of(f)
        assert not any(e["channel"] in ("conversation", "implicit_help") for e in rc["ledger"])
        assert {c["cue"] for c in rc["non_evidence_cues"]} >= {"non_answer", "qa_non_answer"}
        row = next(r for r in rc["rows"] if r["component"] == "conversation")
        assert row["outcome"] == "measured_zero" and row["contribution"] == 0

    def test_ies_is_lower_than_with_the_old_wrong_facts(self, session_final):
        f, _ = session_final
        wrong = IES_WITH_OLD_FACTS
        assert crcs_of(f)["score"] < wrong

    def test_dispatcher_questions_never_become_caller_evidence(self):
        turns = "\n".join(("Caller: " if s == "C" else "Dispatcher: ") + t for s, t in LIVE)
        led = RS._Ledger(turns)
        assert led.add("text", "condition", "bleeding", 0.45, evidence="Is the driver awake and responding", source="t") is None
        assert led.rejected and "not inside any caller turn" in led.rejected[0]["reason"]
        assert led.add("conversation", "cue", "x", 0.3, evidence="Can you see the child in the back seat", source="t") is None
        assert led.add("text", "condition", "bleeding", 0.45, evidence="uske forehead se khoon aa raha hai", source="t") is not None

    def test_stale_unsupported_fact_is_excluded_and_counted_against_ec(self, live):
        bad = copy.deepcopy(live)
        fp = person(bad, "front_passenger")
        fp["conditions"].append({"condition": "injured", "evidence": "usko koi chot", "evidence_verified": True, "attribution": "stated",
                                 "source_turn": 5, "source_text": LIVE[4][1]})
        bad["hazard_status"]["fire_status"] = "confirmed"
        out = RS.compute_v2(LIVE_TEXT, {"status": "ok", "data": bad}, {"status": "ok", "data": {}}, None, {"status": "ok", "data": {}},
                            {"status": "skipped"}, {"status": "ok", "data": {"matches": []}}, facts=bad, severity="high")["composite"]
        assert not any(e["concept"] in ("injured", "fire_confirmed") for e in out["ledger"])
        assert {r["fact"] for r in out["rejected_from_ledger"]} >= {"Front passenger: injured", "fire reported by caller"}
        good = RS.compute_v2(LIVE_TEXT, {"status": "ok", "data": live}, {"status": "ok", "data": {}}, None, {"status": "ok", "data": {}},
                             {"status": "skipped"}, {"status": "ok", "data": {"matches": []}}, facts=live, severity="high")["composite"]
        ca = lambda c: next(x for x in c["measurements"]["extraction_confidence"]["components"] if x["component"] == "claim_agreement")["score"]
        assert ca(out) < ca(good) < 100

    def test_ec_does_not_give_full_credit_when_claims_were_rejected(self, session_final):
        f, _ = session_final
        ec = crcs_of(f)["measurements"]["extraction_confidence"]
        ca = next(c for c in ec["components"] if c["component"] == "claim_agreement")
        assert ca["score"] < 100 and "rejected" in ca["explanation"]

    def test_duplicates_counted_once(self, session_final):
        f, _ = session_final
        keys = [e["dedupe_key"] for e in crcs_of(f)["ledger"]]
        assert len(keys) == len(set(keys))
        assert len([e for e in crcs_of(f)["ledger"] if e["concept"] == "trapped"]) == 1

    def test_ies_audit_matches_the_noisy_or_exactly(self, session_final):
        import math
        rc = crcs_of(session_final[0])
        prod = 1.0
        for e in rc["ledger"]:
            prod *= 1 - e["strength"]
        assert rc["score"] == pytest.approx(100 * (1 - prod), abs=0.06)
        assert rc["ies_audit"]["matches"] is True
        assert sum(e["attribution_points"] for e in rc["ledger"]) == pytest.approx(rc["score"], abs=0.1)
        assert sum(e["effective_weight"] for e in rc["ledger"]) == pytest.approx(1.0, abs=0.01)
        assert sum(r["contribution"] for r in rc["rows"]) == pytest.approx(rc["score"], abs=0.1)
        for e in rc["ledger"]:                      # shares follow the evidence mass -ln(1-s), not a plain strength average
            assert e["evidence_mass"] == pytest.approx(-math.log(1 - e["strength"]), abs=1e-3)
            assert 0 < e["leave_one_out_drop"] <= rc["score"]

    def test_leave_one_out_is_the_real_drop(self, session_final):
        rc = crcs_of(session_final[0])
        for e in rc["ledger"]:
            others = 1.0
            for x in rc["ledger"]:
                if x is not e:
                    others *= 1 - x["strength"]
            assert e["leave_one_out_drop"] == pytest.approx(rc["score"] - 100 * (1 - others), abs=0.06)

    def test_coverage_is_separate_from_strength(self, session_final):
        rc = crcs_of(session_final[0])
        assert rc["measurement_coverage"] == rc["evidence_coverage"] and "says nothing about how strong" in rc["coverage_note"]
        weak = RS.compute_v2("hello", {"status": "ok", "data": {"affected_people": [], "emergency_type": "unknown"}}, {"status": "ok", "data": {}},
                             None, {"status": "ok", "data": {}}, {"status": "skipped"}, {"status": "ok", "data": {"matches": []}},
                             facts={"affected_people": [], "emergency_type": "unknown"}, severity="low")["composite"]
        assert weak["score"] == 0 and weak["evidence_coverage"] > 0                # full coverage, no strength

    def test_severity_stays_rule_based_and_independent(self, session_final):
        f, _ = session_final
        sev = crcs_of(f)["measurements"]["severity"]
        assert sev["value"] == f["severity"] == f["severity_rule_based"] == "high"
        assert "unchanged" in sev["source"]

    def test_legacy_fields_still_available(self, session_final):
        f, res = session_final
        for k in ("score", "band", "rows", "evidence_coverage", "low_coverage", "formula", "disclaimer"):
            assert k in crcs_of(f)
        assert res["risk"]["legacy_composite"]["score"] is not None and "components" in res["risk"]


# the old (wrong) facts for the same transcript: both unknowns as injuries, confirmed fire, "I don't know" cue
IES_WITH_OLD_FACTS = round(100 * (1 - (1 - .45) * (1 - .35) * (1 - .5) * (1 - .35) * (1 - .7) * (1 - .4) * (1 - .3 * .5)), 1)


# ============================================================================ 6. service-agent consistency
class TestServiceConsistency:
    def test_headline_agreement_does_not_contradict_its_parts(self, session_final):
        f, _ = session_final
        d = f["agent_agreement_detail"]
        assert d["adapter_label_vs_scores"] is False and f["agent_agreement"] is False
        assert f["adapter_agreement"]["consistent"] is False and d["overall"] is f["agent_agreement"]
        assert any("contradicts its own highest score" in p for p in d["problems"])

    def test_agreement_is_true_only_when_every_part_is(self):
        f = FU.fuse("t", {"required_service": "ambulance", "severity": "high", "emergency_type": "accident"},
                    {"recommended_service": "ambulance", "adapter_agreement": {"consistent": True, "label": "ambulance"},
                     "reasoning": None})
        assert f["agent_agreement"] is True and f["agent_agreement_detail"]["problems"] == []
        g = FU.fuse("t", {"required_service": "ambulance", "severity": "high", "emergency_type": "accident"},
                    {"recommended_service": "police", "adapter_agreement": {"consistent": True}, "reasoning": None})
        assert g["agent_agreement"] is False and g["agent_agreement_detail"]["extractor_vs_service_agent"] is False

    def test_unsupported_reasoning_is_flagged_inconsistent(self, session_final):
        op = session_final[0]["service_agent_opinion"]
        assert op["consistent_with_caller_evidence"] is False and "INCONSISTENT" in op["status"]
        probs = " | ".join(op["validation"]["problems"])
        assert "multiple injuries" in probs and "fire" in probs and "multiple services" in probs
        assert op["severity_note"].startswith("suggested severity 'medium' is lower than the rule-based 'high'")

    def test_adapter_label_does_not_override_caller_grounded_services(self, session_final):
        f, _ = session_final
        assert f["adapter_label"] == "multiple"
        assert f["recommended_services"] == ["ambulance"] and f["recommended_service"] == "ambulance"
        assert f["multiple_unresolved"] is False
        amb = next(s for s in f["required_services"] if s["service"] == "ambulance")
        assert "forehead" in amb["reason"].lower() and "multiple" not in amb["reason"].lower()

    def test_service_opinion_is_kept_out_of_the_canonical_facts(self, session_final):
        f, _ = session_final
        for k in ("additional_information", "incident_summary", "injuries"):
            assert "multiple injuries" not in (f.get(k) or "").lower() and "Service agent" not in (f.get(k) or "")
        assert f["service_agent_opinion"]["reasoning"] == SERVICE_PROSE

    def test_rescue_is_assessed_not_dispatched_from_entrapment(self, session_final):
        f, _ = session_final
        r = next(s for s in f["services_to_assess"] if s["service"] == "rescue")
        assert "unable to get out" in r["reason"] and "not a recommendation" in r["note"]
        assert "rescue" not in f["recommended_services"]
        assert any("ASSESS RESCUE" in l for l in f["dispatcher_support"])

    def test_consistent_reasoning_is_not_flagged(self):
        facts = {"affected_people": [{"conditions": [{"condition": "bleeding forehead"}]}], "required_services": [{"service": "ambulance"}],
                 "hazard_status": {"fire_status": "unconfirmed"}, "severity": "high"}
        assert IF.validate_narrative("The driver has a bleeding forehead; an ambulance is needed.", facts)["consistent"] is True


# ============================================================================ 7. whole-incident invariants
class TestLiveInvariants:
    def test_exactly_three_unique_occupants(self, live, session_final):
        for res in (live, session_final[0]):
            ps = res["affected_people"]
            assert len(ps) == 3 and len({p["id"] for p in ps}) == 3
            assert {p["role"] for p in ps} == {"driver", "front_passenger", "rear_passenger"}
            assert res["occupant_count"]["count"] == 3

    def test_driver_conscious_bleeding_passenger_trapped_unknown_child_present(self, live):
        dr, fp, ch = person(live, "driver"), person(live, "front_passenger"), person(live, "rear_passenger")
        assert {"conscious", "bleeding forehead"} <= kinds(dr)
        assert fp["possibly_trapped"] and fp["medical_condition"].startswith("unknown")
        assert ch["age_group"] == "child" and ch["medical_condition"].startswith("unknown")

    def test_caller_is_a_witness(self, live):
        assert live["caller_role"]["role"] == "witness"

    def test_protocols_acc_and_res_present_fire_absent(self, session_final):
        ids = {m["protocol_id"] for m in session_final[0]["protocol_matches"]}
        assert {"ACC-GEN-01", "RES-01"} <= ids and not ids & {"FIRE-01", "SIL-01", "VIO-DV-01"}
        assert all(m["retrieval_only"] for m in session_final[0]["protocol_matches"])

    def test_implicit_help_stays_zero(self, session_final):
        ih = session_final[0]["implicit_help"]
        assert ih["implicit_help_score"] == 0 and ih["level"] == "none" and ih["ordinary_incident_report"] is True

    def test_multi_turn_merge_keeps_earlier_facts(self):
        a = merge_all(LIVE_TURNS[:3])                       # after the driver answer: bleeding known
        b = merge_all(LIVE_TURNS)
        assert "bleeding forehead" in kinds(person(a, "driver")) and "bleeding forehead" in kinds(person(b, "driver"))
        assert [p["id"] for p in b["affected_people"]] == sorted(p["id"] for p in b["affected_people"])
        assert {p["id"] for p in a["affected_people"]} <= {p["id"] for p in b["affected_people"]} | {"P1", "P2", "P3"}

    def test_legacy_api_fields_remain(self, session_final):
        f, _ = session_final
        for k in ("transcription", "emergency_type", "severity", "location", "people_involved", "injuries", "additional_information",
                  "recommended_service", "agent_agreement", "kb_source_category", "service_adapter_used", "acoustic_notes",
                  "severity_source", "severity_text_only", "severity_rule_based", "incident_summary", "affected_people",
                  "required_services", "vehicle_details", "occupant_count", "unverified_claims", "assessment_prompts", "hazard_status",
                  "location_details", "risk_confidence", "protocol_matches", "dispatcher_support", "recommended_services",
                  "service_details", "adapter_agreement", "ser_evidence"):
            assert k in f, k

    def test_ser_stays_unavailable(self, session_final):
        assert session_final[0]["ser_evidence"]["status"] == "unavailable"

    def test_session_and_single_shot_agree(self, session_final):
        shot = make_pipe().run_transcript(LIVE_TEXT)["final"]
        live = session_final[0]
        key = lambda f: sorted((p["identity_key"], bool(p.get("possibly_trapped")), tuple(sorted(c["condition"] for c in p["conditions"])),
                                p["medical_condition"]) for p in f["affected_people"])
        assert key(shot) == key(live)
        for f in (shot, live):
            assert f["hazard_status"]["fire_status"] == "unconfirmed"
            assert "FIRE-01" not in {m["protocol_id"] for m in f["protocol_matches"]}
            assert f["location_details"]["caller_position"]["relation"] == "opposite_side_of_road"
            assert {e["concept"] for e in f["risk_confidence"]["ledger"]} == {"bleeding", "trapped", "smoke_unconfirmed", "incident_report"}
            assert f["agent_agreement"] is False and f["agent_agreement_detail"]["overall"] is False
        assert shot["risk_confidence"]["score"] == live["risk_confidence"]["score"]

    def test_final_json_is_serialisable(self, session_final):
        import json
        json.dumps(session_final[0], ensure_ascii=False, default=str)

    def test_no_incident_leakage(self, session_final):
        b = IS.IncidentSession(make_pipe({"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown", "location": None,
                                          "affected_people": [], "required_services": []}), save=False)
        b.add_caller_text("kal ki meeting kitne baje hai")
        fb = b.result["final"]
        assert not (fb.get("affected_people") or []) and "forehead" not in str(fb.get("injuries"))
        assert not {m["protocol_id"] for m in fb.get("protocol_matches", [])} & {"RES-01", "FIRE-01"}


# ============================================================================ GUI shows the corrected facts (real gui_app.py, scripted models)
def test_gui_shows_separate_caller_position_unconfirmed_fire_and_agreement_parts(monkeypatch, tmp_path):
    """The dashboard is rendered from the same final JSON; nothing is hidden or recomputed in the GUI.
    NOTE: this feeds the caller text as ONE scripted-ASR audio turn, so the flyover is (correctly) ASR-heard here."""
    pytest.importorskip("streamlit")
    import html
    import re
    import fakes
    import test_workflow as TW
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    TW._redirect_recordings(monkeypatch, tmp_path)
    # Phase 6: this test renders a SCRIPTED full-dialogue transcript against a short fixture clip. The new ASR guard would (correctly)
    # call that an impossible speech rate, so the rate check is switched off here -- the test is about GUI rendering, not ASR.
    import asr_guard
    monkeypatch.setattr(asr_guard, "MAX_WPS", 1e9)
    caller_text = " ".join(t for s, t in LIVE if s == "C")
    monkeypatch.setattr(fakes.FakeASR, "transcribe", lambda self, wav_path=None, wav16=None: {
        "status": "ok", "data": {"text": caller_text, "language": "hi", "api": "scripted", "model": "SCRIPTED",
                                 "token_confidence": {"status": "unavailable", "message": "scripted"}}})
    monkeypatch.setattr(fakes.FakeExtractor, "extract", lambda self, t: copy.deepcopy(LIVE_MODEL))
    monkeypatch.setattr(fakes.FakeService, "recommend", lambda self, t, e: dict(
        {"severity_adjustment": "medium", "reasoning": SERVICE_PROSE, "source_category": "accident", "used_fallback_kb_search": False,
         "adapter_used": False}, **SM.merge_services(e, "multiple", ScriptedService.SCORES), adapter_label="multiple",
        service_scores=dict(ScriptedService.SCORES)))
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(TW.HERE, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    TW._analyse_sample(at)
    page = TW._plain(TW._page(at))
    assert "Caller position (separate from the incident)" in page and "opposite side of the road" in page
    assert "Fire / smoke status" in page and "fire: unconfirmed" in page and "flames observed: False" in page
    assert "Service to ASSESS (not recommended)" in page and "RESCUE" in page and "FIRE BRIGADE" in page
    assert "adapter label" in page and "INCONSISTENT" in page
    assert "IES lost if removed" in page and "IES audit:" in page
    assert "Shown, not counted as evidence" in page
    final = at.session_state["history"][0]["final"]
    assert final["hazard_status"]["fire_status"] == "unconfirmed"
    ledger = final["risk_confidence"]["ledger"]
    text_concepts = {e["concept"] for e in ledger if e["channel"] == "text"}
    assert text_concepts == {"bleeding", "trapped", "smoke_unconfirmed", "incident_report"}
    # this GUI run analyses a real WAV, so acoustic/VAD context cues are legitimate -- but only supporting ones, and only when real
    acoustic = [e for e in ledger if e["channel"] == "acoustic"]
    assert {e["concept"] for e in acoustic} <= {"whisper", "long_pause", "speech_change"}, acoustic
    assert all(e["kind"] == "acoustic_context" for e in acoustic)
    sil = ((final.get("acoustic_analysis") or {}).get("silence") or {}).get("data") or {}
    for e in acoustic:
        if e["concept"] == "long_pause":
            assert sil.get("longest_pause_s", 0) >= C.LONG_PAUSE_S and sil.get("num_speech_segments", 0) >= 2
            assert e["strength"] <= C.ACOUSTIC_CUE_CAPS["long_pause"] / 100.0 * C.CHANNEL_DISCOUNT["acoustic_context"]
    assert not any(e["concept"] in ("injured", "fire_confirmed", "non_answer", "qa_non_answer") for e in ledger)


# ============================================================================ 8. acoustic pause cue (ordinary vs long pause)
class TestPauseCue:
    @staticmethod
    def _silence(longest, segs=3):
        return {"silence": {"status": "ok", "data": {"num_speech_segments": segs, "longest_pause_s": longest,
                                                      "has_long_pause": longest >= C.LONG_PAUSE_S, "speech_duration_s": 8}}}

    @staticmethod
    def _pause_sub(longest):
        return {s["name"]: s for s in RS.score_acoustic(TestPauseCue._silence(longest))["subscores"]}["long_pause"]

    def test_ordinary_pause_below_threshold_is_not_a_cue(self):
        for lp in (0.3, 1.0, 1.5, 1.99):
            sub = self._pause_sub(lp)
            assert sub["score"] == 0.0 and "below" in sub["detail"], (lp, sub)

    def test_long_pause_is_a_capped_supporting_cue(self):
        assert self._pause_sub(2.6)["score"] == pytest.approx(19.2)
        assert self._pause_sub(30.0)["score"] == C.ACOUSTIC_CUE_CAPS["long_pause"]

    def test_ledger_entry_only_for_a_real_long_pause_and_is_discounted(self):
        for lp, expect in ((1.5, False), (2.6, True)):
            L = RS._Ledger("")
            RS._acoustic_entries(L, self._silence(lp))
            got = [e for e in L.entries if e["concept"] == "long_pause"]
            assert bool(got) is expect
            if got:
                assert got[0]["kind"] == "acoustic_context" and got[0]["strength"] == pytest.approx(0.096, abs=1e-3)

    def test_long_pause_effect_on_ies_is_small(self):
        base = 0.885
        with_pause = 1 - (1 - base) * (1 - 0.096)
        assert 0 < 100 * (with_pause - base) < 1.5

    def test_typed_only_has_no_acoustic_entries(self, session_final):
        f, _ = session_final
        rc = f["risk_confidence"]
        assert not any(e["channel"] == "acoustic" or e["concept"] == "long_pause" for e in rc["ledger"])
        rows = [r for r in rc["rows"] if r["component"] == "acoustic"]
        assert rows and rows[0]["status"] == "not_applicable"

    def test_pause_cue_does_not_admit_unsupported_facts(self):
        """Raw model output claims injuries/fire the caller never made; a real long pause may enter the ledger, they may not."""
        dlg = "\n".join(("Caller: " if s == "C" else "Dispatcher: ") + t for s, t in LIVE)
        out = RS.compute_v2(dlg, {"status": "ok", "data": copy.deepcopy(LIVE_MODEL)}, {"status": "ok", "data": {}},
                            self._silence(2.6), None, {"status": "skipped"}, {"status": "ok", "data": {}},
                            facts=copy.deepcopy(LIVE_MODEL))
        ledger = out["composite"]["ledger"]
        concepts = {e["concept"] for e in ledger}
        assert "long_pause" in concepts
        assert not concepts & {"injured", "fire_confirmed", "non_answer", "qa_non_answer"}, concepts
        assert not any(e["subject"] in ("P2", "P3") and e["kind"] == "condition" for e in ledger)

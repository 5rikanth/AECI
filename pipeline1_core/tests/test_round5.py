"""Round 5: restricted-communication cue, no raw probabilities for the dispatcher, malformed-input tolerance, the Round 5 data generator,
the data-quality checker, and the water-board regression (needs the real model; set AECI_IH_CLF_TEST=models/implicit_clf_v5)."""
import importlib.util
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import implicit_help_agent as IHA          # noqa: E402
import implicit_learned as IL              # noqa: E402


def C(t):
    return {"speaker": "caller", "text": t}


def D(t):
    return {"speaker": "dispatcher", "text": t}


def rules(turns):
    return IHA.analyze_conversation(turns, learned=False)


class TestRestrictedCommunication:
    @pytest.mark.parametrize("text", ["I can't talk, he's next to me.", "Hello, I can't talk, someone is standing behind me",
                                      "Hello, main baat nahi kar sakta, woh mere paas hai.", "मैं बात नहीं कर सकता, वो मेरे पास है।",
                                      "Main abhi baat nahi kar sakti, woh yahin hai", "She is right here so I can't explain."])
    def test_cannot_talk_plus_person_present_is_flagged_moderate_or_more(self, text):
        r = rules([C(text)])
        assert r["level"] in ("moderate", "strong") and r["signals"]

    @pytest.mark.parametrize("text", ["I'm driving, I can't talk.", "I can't talk right now, I'm in a meeting.", "He's next to me.",
                                      "We can't talk, my wife is here at the station with me waiting for the bus", "Main abhi baat nahi kar sakta, gaadi chala raha hoon"])
    def test_either_half_alone_is_not_a_flag(self, text):
        assert rules([C(text)])["level"] in ("none", "weak")

    def test_not_double_counted_with_the_older_cues(self):
        r = rules([C("I can't talk right now, he's here.")])
        assert "cannot_speak_freely" in r["signals"] and "restricted_communication" not in r["signals"]

    def test_it_never_creates_an_incident(self):
        import fusion_agent as FU
        a = IHA.adjudicate(rules([C("I can't talk, he's next to me.")]), False)
        assert a["confirmed_emergency_evidence"] is False and a["classification"] == "possible_ambiguous_request"


class TestNoRawProbabilitiesForTheDispatcher:
    def test_evidence_text_has_no_probability_numbers(self, monkeypatch):
        monkeypatch.setattr(IL, "score", lambda turns: {"probs": [0.01, 0.01, 0.974], "weight": 0.7, "label": "covert"})
        r = IHA.analyze_conversation([C("I'd like a pizza."), D("Are you in danger?"), C("Yes, extra cheese.")])
        text = " ".join(r["evidence"])
        assert "Learned detector classification: covert" in text and "calibrated" in text
        assert not re.search(r"\b0\.\d\d\b", text) and "P none" not in text
        assert r["learned"]["probs"] == [0.01, 0.01, 0.974]            # the numbers stay in the audit record

    def test_veto_text_has_no_probability_numbers(self, monkeypatch):
        monkeypatch.setattr(IL, "score", lambda turns: {"probs": [0.97, 0.02, 0.01], "weight": None, "label": "none"})
        r = IHA.analyze_conversation([C("I'd like a pizza."), D("Are you in danger?"), C("Pizza, extra cheese.")])
        assert not re.search(r"\b0\.\d\d\b", " ".join(r["evidence"]))


class TestMalformedInput:
    @pytest.mark.parametrize("turns", [[], None, [D("Are you safe?")], [C("pizza please")], [{"speaker": "caller"}], [{"speaker": "caller", "text": None}],
                                       [{"speaker": None, "text": "hi"}], [{"speaker": "caller", "text": 123}], ["hello"], [{"text": "hello"}], [42, None],
                                       [{"speaker": "caller", "text": "\x00\x01 ,, .. ??? ॐ \U0001F600"}], [C("pizza " * 3000)],
                                       [D("Purple monkey dishwasher?"), C("yes pizza")]])
    def test_never_raises(self, turns):
        r = IHA.analyze_conversation(turns, learned=False)
        assert r["status"] == "ok" and r["level"] in ("none", "weak", "moderate", "strong")
        assert IHA.analyze_safe(turns)["status"] in ("ok", "unavailable")

    def test_learned_detector_skips_instead_of_raising(self):
        for turns in ([], [C("only a caller")], [D("only a dispatcher")], ["not a dict"]):
            assert IL.score(turns) is None

    def test_missing_model_folder_is_a_quiet_fallback(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AECI_IH_CLF", str(tmp_path / "does_not_exist"))
        IL._state.update(model=None, tok=None, error=None, tried=False)
        try:
            assert IL.score([D("Are you safe?"), C("pizza please")]) is None
            r = IHA.analyze_conversation([C("pizza please"), D("Are you safe?"), C("pizza please")])
            assert r["status"] == "ok" and r["learned"] is None
        finally:
            IL._state.update(model=None, tok=None, error=None, tried=False)

    def test_classifier_defaults_to_cpu(self, monkeypatch):
        monkeypatch.delenv("AECI_IH_CLF_DEVICE", raising=False)
        assert os.environ.get("AECI_IH_CLF_DEVICE", "cpu") == "cpu"
        src = open(os.path.join(ROOT, "implicit_learned.py"), encoding="utf-8").read()
        assert 'os.environ.get("AECI_IH_CLF_DEVICE", "cpu")' in src


def _gen():
    spec = importlib.util.spec_from_file_location("gen_implicit_data", os.path.join(ROOT, "tools", "gen_implicit_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestRound5Generator:
    @pytest.fixture(scope="class")
    def rows(self):
        g = _gen()
        return g.make(4000, 11, g.TRAIN_SUBJECTS, False) + g.make(1500, 12, g.HELDOUT_SUBJECTS, True)

    def test_new_builders_are_used_with_the_intended_labels(self, rows):
        want = {"neg_info_lookup_denies_help": 0, "neg_info_lookup_safe_yes": 0, "neg_info_lookup_talk_yes": 0,
                "covert_cannot_talk_then_denies": 2, "covert_denies_but_asks_to_send_someone": 2, "possible_bare_denial_with_pretext": 1}
        for kind, label in want.items():
            got = {r["label"] for r in rows if r["kind"] == kind}
            assert got == {label}, (kind, got)

    def test_the_held_out_failure_is_never_in_the_data(self, rows):
        assert not any("water board" in r["text"].lower() or "water supply" in r["text"].lower() for r in rows)

    def test_denial_plus_information_request_is_never_covert(self, rows):
        for r in rows:
            if r["kind"].startswith("neg_info_lookup"):
                assert r["label"] == 0 and "send someone" not in r["text"].lower()

    def test_polarity_is_not_reintroduced(self, rows):
        # "Are you safe?" answered "Yes, I'm fine ..." must never be a covert example
        for r in rows:
            m = re.search(r"Dispatcher: [^\n]*(?:Are you safe|Are you okay|Are you all right)[^\n]*\nCaller: (Yes|Yeah)[, ]+(?:I'm fine|completely safe|all good)", r["text"])
            if m:
                assert r["label"] != 2, r["text"]

    def test_app_question_wording_appears(self, rows):
        assert sum("A yes or a no is" in r["text"] for r in rows) > 200


class TestDataChecker:
    def _write(self, d, rows):
        os.makedirs(d, exist_ok=True)
        for k in ("train", "val"):
            with open(os.path.join(d, k + ".jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    def test_banned_phrase_fails_the_check(self, tmp_path):
        import check_implicit_data as CK
        self._write(str(tmp_path), [{"text": "Dispatcher: x\nCaller: the water board number", "label": 0, "kind": "k"}])
        assert CK.main(str(tmp_path)) == 1

    def test_clean_data_passes(self, tmp_path):
        import check_implicit_data as CK
        g = _gen()
        self._write(str(tmp_path), g.make(200, 3, g.TRAIN_SUBJECTS, False))
        assert CK.main(str(tmp_path)) == 0


@pytest.mark.learned_model
def test_real_model_does_not_flag_the_water_board_information_request():
    """The 8 Nov failure. Round 4 fails this (covert 0.97). Run with AECI_IH_CLF_TEST=models/implicit_clf_v5 once v5 is trained."""
    path = os.environ.get("AECI_IH_CLF_TEST")
    if not path or not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip("set AECI_IH_CLF_TEST to a trained model folder")
    os.environ["AECI_IH_CLF"] = path
    IL._state.update(model=None, tok=None, error=None, tried=False)
    turns = [C("What is the phone number of the water board?"), D("Do you need help with an emergency right now? A yes or a no is fine."),
             C("No, I only need the water board number, please.")]
    r = IHA.analyze_conversation(turns)
    assert r["level"] in ("none", "weak"), (r["level"], r["learned"])


def test_score_reports_which_checkpoint_produced_it(monkeypatch, tmp_path):
    """Audit record: the learned result names its model folder, so a run can prove which checkpoint was live."""
    monkeypatch.setenv("AECI_IH_CLF", str(tmp_path / "implicit_clf_v5"))
    monkeypatch.setattr(IL, "probs", lambda turns: [0.01, 0.01, 0.98])
    r = IL.score([D("Are you safe?"), C("I would like a pizza please")])
    assert r["model"] == "implicit_clf_v5"


# ---- found in the 8 Nov pizza run on the laptop ----------------------------------------------------------------------------
COMPOUND_Q = "Is there an emergency, or are you in any danger right now? Do you need the police, an ambulance or the fire service?"


class TestCompoundServiceQuestion:
    def test_bare_yes_to_a_question_naming_three_services_picks_none_of_them(self):
        r = rules([C("Hi, I wanted to order a pizza."), D(COMPOUND_Q), C("Yes that's right.")])
        ev = r["direct_service_affirmation"]["evidence"]
        assert [e["service"] for e in ev] == ["unspecified"] and ev[0]["named"] == ["police", "ambulance", "fire_brigade"]
        sa = IHA.service_assessments({"direct_service_affirmation": r["direct_service_affirmation"]}, "strong")
        assert len(sa) == 1 and sa[0]["service"] == "unspecified" and "without saying which" in sa[0]["reason"]
        assert sa[0]["status"] == "to_assess" and "nothing is assumed" in sa[0]["reason"]

    def test_single_service_questions_still_attribute_the_yes(self):
        for q, svc in (("Do you need the police?", "police"), ("Do you need an ambulance?", "ambulance"), ("Do you need the fire brigade?", "fire_brigade")):
            r = rules([C("Hi, I wanted to order a pizza."), D(q), C("Yes")])
            assert [e["service"] for e in r["direct_service_affirmation"]["evidence"]] == [svc]

    def test_a_no_to_the_compound_question_records_nothing(self):
        r = rules([C("Hi"), D(COMPOUND_Q), C("No, thank you")])
        assert not r["direct_service_affirmation"]["present"]


class TestReadbackAndPanelWording:
    def test_closed_address_readback_uses_the_callers_own_words_not_the_annotated_summary(self):
        import call_flow
        final = {"location": "House/building number 28; third cross; Anjana pura (as heard by ASR, unverified)",
                 "location_details": {"incident_location": {"components": [
                     {"raw_text": "house number 28", "status": "current"}, {"raw_text": "third cross", "status": "current"},
                     {"raw_text": "Anjana pura", "status": "current"}]}},
                 "followup": {"level": "strong"}}
        out = call_flow.stages(final, [C("Yes my address is house number 28 third cross Anjana pura")])
        text = next(s["suggest"] for s in out["stages"] if s["key"] == "address")
        assert text == "Is this the right address: house number 28, third cross, Anjana pura? A yes or a no is fine."

    def test_implicit_help_row_does_not_claim_no_indicators_when_a_cue_was_set_aside(self):
        import risk_scoring as RS
        led = RS._Ledger()
        led.excluded_cues.append({"cue": "coded_request", "channel": "implicit_help"})
        st, msg = RS._cue_entries(led, {"status": "ok", "data": {"implicit_cues": []}}, "implicit_help", "implicit_cues")
        assert st == "not_applicable" and "No covert-help indicators" not in msg and "shown to the dispatcher" in msg


# ============================================================================================================================
# Final verification round (8 Nov): multi-service affirmation, independence, panel wording, unverified model text, read-back
# ============================================================================================================================
import copy as _copy                                           # noqa: E402

import fusion_agent as FU                                       # noqa: E402
from test_false_emergency import UNKNOWN as _UNKNOWN, run as _run   # noqa: E402

_PIZZA_POLICE = ("C: I'd like to order a small pizza.\nD: Can you talk freely right now? If someone is near you, a yes or a no is enough.\n"
                 "C: no no no olives.\nD: Are you in danger or do you need help right now? A yes or a no is enough.\nC: Yes I want extra cheese.\n"
                 "D: {Q}\nC: {A}")


class TestMultiServiceAffirmationEndToEnd:
    @pytest.mark.parametrize("q", ["Do you need police, ambulance, or fire service?", "Do you need the police, an ambulance or the fire brigade?",
                                   "Is there an emergency, or are you in any danger right now? Do you need the police, an ambulance or the fire service?",
                                   "Do you need the police or an ambulance?", "Aapko police ya ambulance chahiye?"])
    @pytest.mark.parametrize("a", ["Yes", "Yes that's right.", "yeah", "Haan", "ji haan"])
    def test_bare_yes_to_a_multi_service_question_is_never_one_service(self, q, a):
        ev = svc_ev = IHA.analyze_conversation([C("hello"), D(q), C(a)], learned=False)["direct_service_affirmation"]["evidence"]
        assert [e["service"] for e in ev] == ["unspecified"], (q, a, ev)
        assert len(ev[0]["named"]) >= 2

    @pytest.mark.parametrize("q,svc", [("Do you need the police?", "police"), ("Do you need an ambulance?", "ambulance"),
                                       ("Do you need the fire brigade?", "fire_brigade"), ("Kya aapko police chahiye?", "police")])
    def test_single_service_question_still_gives_that_service(self, q, svc):
        ev = IHA.analyze_conversation([C("hello"), D(q), C("Yes")], learned=False)["direct_service_affirmation"]["evidence"]
        assert [e["service"] for e in ev] == [svc]

    def test_full_session_unspecified_is_shown_to_assess_and_the_models_police_stays_a_separate_suggestion(self):
        f = _run(_PIZZA_POLICE.format(Q="Do you need police, ambulance, or fire service?", A="Yes"), model=_UNKNOWN, service="police")["final"]
        aff = [t for t in f["services_to_assess"] if t.get("origin") == "caller_service_affirmation"]
        assert [t["service"] for t in aff] == ["unspecified"]                       # caller-confirmed information: no particular service
        assert f["service_suggestion"]["service"] == "police"                       # the model's opinion is kept, separately
        assert f["service_suggestion"]["status"] == "suggestion_requires_clarification"
        assert not f.get("recommended_services") and f["recommended_service"] == "unknown"
        lines = " | ".join(f["dispatcher_support"])
        assert "Service SUGGESTION only (police)" in lines or "SUGGESTION" in lines   # not merged into the caller's yes
        assert "also leaned this way" not in lines
        assert "without saying which one" in lines

    def test_full_session_single_police_question_is_merged_as_before(self):
        f = _run(_PIZZA_POLICE.format(Q="Do you need the police?", A="Yes"), model=_UNKNOWN, service="police")["final"]
        assert [t["service"] for t in f["services_to_assess"] if t.get("origin") == "caller_service_affirmation"] == ["police"]
        assert not f.get("recommended_services")


class TestImplicitHelpDetectorIsIndependent:
    """The detector (help_assessment: rules + learned model + pretext) must not move incident type, severity, recommended services or
    Incident Evidence Strength. Run the SAME call with the detector neutralised and with it on, and with the learned label forced."""
    _CALLS = [("pizza", _PIZZA_POLICE.format(Q="Do you need the police?", A="Yes"), _UNKNOWN, "unknown"),
              ("incident+pretext", "C: My father collapsed, he is not breathing.\nD: Can you talk freely right now? A yes or a no is enough.\nC: no no I can't talk, he's next to me, just send someone, pizza please\nD: Do you need an ambulance?\nC: yes please hurry", None, "ambulance")]

    @staticmethod
    def _key(f):
        return {"ies": f["risk_confidence"]["score"], "sev": f["severity"], "sev_rb": f.get("severity_rule_based"), "type": f["emergency_type"],
                "svc": f["recommended_service"], "svcs": f.get("recommended_services"), "req": [x.get("service") for x in f.get("required_services") or []],
                "established": f.get("incident_established")}

    @pytest.mark.parametrize("name,text,model,service", _CALLS)
    def test_neutralised_vs_on(self, monkeypatch, name, text, model, service):
        on = _run(text, model=_copy.deepcopy(model), service=service)["final"]
        assert on["help_assessment"]["possible_indirect_help"]["level"] in ("moderate", "strong")      # the detector really fired
        neutral = IHA.analyze_conversation([], learned=False)
        monkeypatch.setattr(IHA, "analyze_conversation", lambda *a, **k: _copy.deepcopy(neutral))
        off = _run(text, model=_copy.deepcopy(model), service=service)["final"]
        assert off["help_assessment"]["possible_indirect_help"]["level"] == "none"
        assert self._key(on) == self._key(off)

    @pytest.mark.parametrize("label", ["covert", "possible", "none"])
    def test_forcing_the_learned_label_changes_nothing_but_the_flag(self, monkeypatch, label):
        w = {"covert": 0.7, "possible": 0.25, "none": None}[label]
        monkeypatch.setattr(IL, "score", lambda turns: {"probs": [0.0, 0.0, 1.0], "weight": w, "label": label, "model": "stub"})
        f = _run(self._CALLS[0][1], model=_copy.deepcopy(_UNKNOWN), service="unknown")["final"]
        monkeypatch.setattr(IL, "score", lambda turns: None)
        base = _run(self._CALLS[0][1], model=_copy.deepcopy(_UNKNOWN), service="unknown")["final"]
        assert self._key(f) == self._key(base)

    def test_known_exception_explicit_covert_statements_from_the_conversation_agent_reach_the_ledger(self):
        """CHARACTERISATION, not a safeguard: an explicit statement ("I can't talk freely, someone is listening") is a separate rule cue
        from conversation_agent (tier covert_statement) and IS counted in IES at the 0.5 channel discount. It does not come from the
        detector. Pinned so any change to it is deliberate; see the final report."""
        f = _run("C: hello I can't talk freely right now, someone is listening\nD: Do you need help?\nC: yes", model=_copy.deepcopy(_UNKNOWN),
                 service="unknown")["final"]
        led = f["risk_confidence"].get("ledger") or []
        assert any(e.get("channel") == "implicit_help" and e.get("fact") == "cannot_speak_freely" for e in led)
        assert f["severity"] == "unknown" and f["emergency_type"] == "unknown" and not f.get("recommended_services")


class TestUnverifiedModelTextIsNotShownAsFact:
    def test_withheld_when_no_incident_is_established(self):
        t = FU.display_service_reasoning({"incident_established": False}, "caller mentions being followed and stalked")
        assert "stalked" not in t and "withheld" in t

    def test_labelled_when_an_incident_is_established(self):
        t = FU.display_service_reasoning({"incident_established": True}, "patient has difficulty breathing")
        assert t.startswith("UNVERIFIED model-generated text") and "not from the caller" in t

    def test_empty(self):
        assert FU.display_service_reasoning({}, None) == "none"

    def test_audit_record_marks_the_text_as_unverified(self):
        f = _run(_PIZZA_POLICE.format(Q="Do you need the police?", A="Yes"), model=_copy.deepcopy(_UNKNOWN), service="police")["final"]
        op = f.get("service_agent_opinion")
        if op:                                              # present whenever the service model wrote reasoning
            assert op["unverified_model_text"] is True and "UNVERIFIED" in op["label"] and op["status"].startswith("AUDIT ONLY")

    def test_console_uses_the_guarded_text(self):
        src = open(os.path.join(ROOT, "gui_app.py"), encoding="utf-8").read()
        assert "display_service_reasoning(F, svc.get(\"reasoning\"))" in src and "reasoning: {svc.get(\"reasoning\")}" not in src


class TestEvidenceTableWording:
    def test_strong_flag_full_session_does_not_say_no_indicators(self):
        f = _run(_PIZZA_POLICE.format(Q="Do you need the police?", A="Yes"), model=_copy.deepcopy(_UNKNOWN), service="unknown")["final"]
        assert f["help_assessment"]["possible_indirect_help"]["level"] == "strong"
        row = next(r for r in f["risk_confidence"]["rows"] if r["component"] == "implicit_help")
        assert "No covert-help indicators" not in (row.get("message") or "") and "shown to the dispatcher" in (row.get("message") or "")
        assert row["contribution"] == 0 and f["risk_confidence"]["score"] == 0

    def test_genuinely_no_indicator_still_says_so(self):
        f = _run("C: There is a fire in my kitchen, please hurry\nD: Is anyone hurt?\nC: no", model=_copy.deepcopy(_UNKNOWN), service="unknown")["final"]
        row = next(r for r in f["risk_confidence"]["rows"] if r["component"] == "implicit_help")
        assert "No covert-help indicators" in (row.get("message") or "")


class TestReadbackKeepsUncertainStatus:
    """Uses the structure of the 8 Nov laptop run (ASR-heard names flagged uncertain). Typed text carries no ASR confidence, so the
    uncertain flags are supplied the way the real audio path produces them."""
    CALLER = "Yes my address is house number 28 bda second block third cross Anjana pura."

    def _final(self):
        comp = lambda raw, unc: {"type": "x", "raw_text": raw, "label": raw, "status": "current", "asr_uncertain": unc}
        return {"location": "House/building number 28; third cross; Anjana pura (as heard by ASR, unverified); bda second > block (as heard by ASR, unverified)",
                "location_details": {"incident_location": {"components": [comp("house number 28", False), comp("third cross", False),
                                                                           comp("Anjana pura", True), comp("bda second block", True)],
                                                           "uncertain_components": ["Anjana pura", "bda second > block"]}},
                "followup": {"level": "strong"}}

    def test_readback_text_is_the_callers_words_and_nothing_is_relaxed(self):
        import call_flow
        final = self._final()
        before = _copy.deepcopy(final)
        out = call_flow.stages(final, [C(self.CALLER)])
        txt = next(s["suggest"] for s in out["stages"] if s["key"] == "address")
        assert txt == "Is this the right address: house number 28, third cross, Anjana pura, bda second block? A yes or a no is fine."
        assert "(as heard by ASR" not in txt and ">" not in txt and "House/building" not in txt
        for part in txt.split(": ", 1)[1].rsplit("?", 1)[0].split(", "):
            assert part.lower() in self.CALLER.lower(), part                 # every word read back was said by the caller
        assert final == before                                                # the unverified markings are untouched by the panel
        assert "unverified" in final["location"] and final["location_details"]["incident_location"]["uncertain_components"]

    def test_planner_readback_still_flags_the_uncertain_parts(self):
        f = _run(_PIZZA_POLICE.format(Q="Do you need the police?", A=self.CALLER), model=_copy.deepcopy(_UNKNOWN), service="unknown")["final"]
        txt = next(s["suggest"] for s in f["call_flow"]["stages"] if s["key"] == "address")
        assert txt.startswith("Is this the right address: house number 28") and "Anjana pura" in txt and txt.endswith("A yes or a no is fine.")
        assert "(as heard by ASR" not in txt

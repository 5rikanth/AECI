"""
Phase 6 final - review of the Phase 6 ZIP.  Every group below first REPRODUCED the reported problem against the previous code
(see CHANGES_phase6_final.md for the before/after), then fixed it.

  1  dispatcher confirmation  A leading / compound / hypothetical questions rejected   B subject preserved   C negative confirmation
  2  ASR guard               A VAD reconciliation (5 rules)   B VAD unavailable fails safe   C fallback decoding path exposed
  3  session provenance      stable turn ids, no zip() misalignment
  4  location uncertainty    every level of an ASR-heard hierarchy is uncertain
  5  caller relationship     family / friend / known person / stranger / victim / unknown

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL.  Stub ASR / stub VAD / scripted extractor go through the REAL grounding, session, guard and
fusion code.  No Qwen, V2 LoRA, Qwen3-ASR, PANNs or real-GUI run is involved.
"""
import copy
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

import aeci_config as C                        # noqa: E402
import asr_guard as G                          # noqa: E402
import incident_facts as IF                    # noqa: E402
import incident_session as IS                  # noqa: E402
from aeci_pipeline import apply_asr_guard, reconcile_vad, classify_asr_stage   # noqa: E402
from aeci_status import ok                     # noqa: E402
from test_panel_fixes import StubVADAcoustic, RecordingASR, wav_file, mk   # noqa: E402


def T(*pairs, mode="typed"):
    return [{"turn": i + 1, "speaker": sp, "text": tx, "input_mode": mode} for i, (sp, tx) in enumerate(pairs)]


def conf(q, a="yes"):
    return IF.answer_confirmation(q, a)


# ============================================================================ 1A. leading / compound / hypothetical questions
class TestNeutralQuestionsOnly:
    @pytest.mark.parametrize("q", [
        "He is conscious, right?", "You agree he is conscious?", "He has chest pain, correct?", "Is he conscious, right?",
        "Is he conscious, isn't he?", "Is he conscious, no?", "Is he conscious, na?", "वो होश में है ना?", "He is conscious?",
        "So he is conscious?", "Just to confirm, is he conscious?", "You said he is conscious, is that so?", "Do you think he is conscious?",
        "Obviously he is breathing?", "Are you sure he is breathing?", "Aap ko lagta hai woh saans le raha hai?"])
    def test_leading_or_suggestive_questions_are_rejected(self, q):
        assert conf(q) is None, q

    @pytest.mark.parametrize("q", [
        "Is he conscious and breathing?", "Is he conscious or unconscious?", "Is he breathing, and is he bleeding?",
        "Is the driver conscious and the passenger breathing?", "क्या वो बेहोश है और सांस ले रहा है?", "Kya woh hosh mein hai ya behosh?",
        "Is he conscious? Is he breathing?", "Is the driver or the passenger conscious?"])
    def test_compound_questions_are_rejected(self, q):
        assert conf(q) is None, q

    @pytest.mark.parametrize("q", [
        "Would he be conscious if I called him?", "If he is conscious, can he talk?", "Could he be breathing?", "Suppose he is bleeding, is it a lot?",
        "What if he is not conscious?", "अगर वो बेहोश है तो क्या सांस ले रहा है?", "Agar woh behosh hai to kya khoon beh raha hai?"])
    def test_hypothetical_questions_are_rejected(self, q):
        assert conf(q) is None, q

    @pytest.mark.parametrize("q", ["Do you need help?", "Is anyone hurt?", "Is everything okay?", "Can you stay on the line?", "Is he not breathing?",
                                   "Is he hurt?", ""])
    def test_generic_or_negated_questions_are_rejected(self, q):
        assert conf(q) is None, q

    @pytest.mark.parametrize("q,concept", [
        ("Is he conscious?", "conscious"), ("Is the patient breathing?", "breathing"), ("Is there a fire?", "fire"),
        ("Does he have chest pain?", "chest_pain"), ("Is the driver bleeding?", "bleeding"), ("Are they trapped?", "trapped"),
        ("Kya woh saans le raha hai?", "breathing"), ("क्या वो बेहोश है?", "unconscious"), ("क्या उसे चेस्ट पेन है?", "chest_pain")])
    def test_neutral_specific_closed_questions_are_accepted(self, q, concept):
        c = conf(q)
        assert c and c["concept"] == concept and c["value"] is True, c

    def test_leading_question_plus_yes_confirms_nothing_downstream(self):
        t = T(("caller", "There was a crash"), ("dispatcher", "He is conscious, right?"), ("caller", "yes"))
        assert IF.confirmed_facts(t) == []
        assert "conscious" not in IF.caller_concepts(IF.caller_turns(t))
        r = IF.reconcile_incident({"emergency_type": "accident"}, t)
        assert r["confirmed_by_answer"] == []

    def test_neutral_question_plus_yes_confirms_exactly_that(self):
        t = T(("caller", "A man collapsed here"), ("dispatcher", "Is he conscious?"), ("caller", "Yes."))
        f = IF.confirmed_facts(t)
        assert len(f) == 1 and f[0]["concept"] == "conscious" and f[0]["value"] is True


# ============================================================================ 1B. patient identity preserved
CRASH = "A car crashed. The driver and the front passenger are inside."


def two_occupants(q, a):
    return T(("caller", CRASH), ("dispatcher", q), ("caller", a))


class TestSubjectPreserved:
    def test_front_passenger_fact_carries_every_field(self):
        t = two_occupants("Is the front passenger conscious?", "Yes.")
        f = IF.confirmed_facts(t)[0]
        assert f["subject"]["role"] == "front_passenger" and f["subject"]["slot"] == "front_passenger"
        assert f["concept"] == "conscious" and f["value"] is True and f["polarity"] == "yes"
        assert f["evidence"] == "Yes." and f["answer"] == "Yes."                       # the caller's exact affirmation
        assert f["context"] == "Is the front passenger conscious?" == f["question"]       # the exact dispatcher question
        assert f["source_turn"] == 3 and f["question_turn"] == 2                          # both turn indices
        assert f["provenance"] == "caller_affirmation_to_dispatcher_question"
        assert f["attribution"] == "named_subject"

    def test_the_fact_lands_on_the_front_passenger_not_the_driver(self):
        r = IF.reconcile_incident({"emergency_type": "accident"}, two_occupants("Is the front passenger conscious?", "Yes."))
        by = {p["role"]: p for p in r["affected_people"]}
        assert by["front_passenger"].get("consciousness") and by["front_passenger"]["consciousness"]["status"] == "conscious"
        assert not by["driver"].get("consciousness")

    def test_the_driver_fact_lands_on_the_driver_not_the_passenger(self):
        r = IF.reconcile_incident({"emergency_type": "accident"}, two_occupants("Is the driver bleeding?", "Yes."))
        by = {p["role"]: p for p in r["affected_people"]}
        assert not by["front_passenger"].get("injuries") and not by["front_passenger"].get("signs")
        assert "bleeding" in str(by["driver"]).lower()

    def test_pronoun_question_after_several_people_is_recorded_but_attached_to_nobody(self):
        t = two_occupants("Is he conscious?", "Yes.")
        f = IF.confirmed_facts(t)[0]
        assert f["subject"] is None and f["attribution"] == "ambiguous_multiple_people"
        r = IF.reconcile_incident({"emergency_type": "accident"}, t)
        assert not any(p.get("consciousness") for p in r["affected_people"]), r["affected_people"]
        assert r["confirmed_by_answer"][0]["attribution"] == "ambiguous_multiple_people"

    def test_pronoun_question_with_one_person_is_attached_normally(self):
        t = T(("caller", "An elderly man has fallen"), ("dispatcher", "Is he conscious?"), ("caller", "yes"))
        assert IF.confirmed_facts(t)[0]["attribution"] == "unspecified_single_context"

    def test_a_question_naming_two_people_is_rejected(self):
        assert conf("Is the driver conscious and is the front passenger conscious?") is None
        assert conf("Are the driver and the front passenger conscious?") is None

    def test_other_roles_are_resolved(self):
        for q, slot in [("Is the child breathing?", "child"), ("Is the rear passenger conscious?", "rear_passenger"),
                        ("Is the patient breathing?", None)]:
            c = conf(q)
            assert c and (c["subject"].get("slot") == slot or (slot is None and c["subject"]["role"] == "patient")), (q, c)

    def test_only_the_immediately_preceding_dispatcher_question_counts(self):
        t = T(("dispatcher", "Is the driver conscious?"), ("caller", "the passenger is hurt"), ("caller", "yes"))
        assert IF.confirmed_facts(t) == []


# ============================================================================ 1C. negative confirmation
class TestNegativeConfirmation:
    def test_driver_not_conscious_is_recorded_as_false(self):
        t = two_occupants("Is the driver conscious?", "No.")
        f = IF.confirmed_facts(t)[0]
        assert f["concept"] == "conscious" and f["value"] is False and f["polarity"] == "no" and f["subject"]["role"] == "driver"
        assert f["provenance"] == "caller_denial_to_dispatcher_question" and f["fact"] == "the driver is not conscious"

    def test_no_unsupported_injury_or_diagnosis_is_created(self):
        base = IF.reconcile_incident({"emergency_type": "accident"}, T(("caller", CRASH)))
        r = IF.reconcile_incident({"emergency_type": "accident"}, two_occupants("Is the driver conscious?", "No."))
        by = {p["role"]: p for p in r["affected_people"]}
        assert by["driver"]["consciousness"]["status"] == "not_conscious"
        assert not by["driver"].get("injuries") and not by["driver"].get("conditions") and not by["driver"].get("symptoms")
        assert not by["front_passenger"].get("consciousness")
        assert r["injuries"] == base["injuries"] and r["unverified_claims"] == base["unverified_claims"]
        assert "unconscious" not in r.get("additional_information", "").lower()

    def test_no_to_breathing_is_not_a_present_breathing_fact(self):
        t = T(("caller", "man fell"), ("dispatcher", "Is he breathing?"), ("caller", "No"))
        assert "breathing" not in IF.caller_concepts(IF.caller_turns(t))
        assert IF.confirmed_facts(t)[0]["value"] is False

    @pytest.mark.parametrize("a", ["nahi", "नहीं", "nope"])
    def test_denials_in_other_languages(self, a):
        assert conf("Is the driver bleeding?", a)["value"] is False


# ============================================================================ 2A. VAD reconciliation
def stage(text="there is a man with chest pain", pre=None, decoding=None):
    d = {"text": text, "language": "en", "token_confidence": {"status": "unavailable"}}
    if decoding:
        d["decoding"] = decoding
    s = ok(d)
    if pre is not None:
        s["pre_asr_vad"] = pre
    return s


def ac(found):
    return {"silence": ok({"no_speech_detected": not found, "speech_duration_s": 3.0 if found else 0.0})}


PRE_SPEECH = {"status": "ok", "speech_found": True, "speech_s": 3.0}
PRE_NONE = {"status": "ok", "speech_found": False, "speech_s": 0.0}


class TestVadReconciliation:
    def test_both_detect_speech(self):
        out = apply_asr_guard(stage(pre=PRE_SPEECH), ac(True))
        d = out["data"]
        assert d["speech_verification"]["rule"] == "both" and "asr_unverified" not in d and "warning" not in out

    def test_speech_detected_only_by_the_sensitive_vad_is_kept_and_flagged(self):          # the whisper
        out = apply_asr_guard(stage("help me", pre=PRE_SPEECH), ac(False))
        d = out["data"]
        assert d["speech_verification"]["rule"] == "sensitive_only" and d["speech_verification"]["verified"] is True
        assert "asr_unverified" not in d, "a later NEGATIVE normal-VAD result must not invalidate speech already detected and transcribed"
        assert "speech_detected_only_by_sensitive_vad" in d["reliability"]["soft_flags"] and "whisper" in out["warning"].lower()

    def test_speech_detected_only_by_the_normal_vad(self):
        out = apply_asr_guard(stage(pre=PRE_NONE), ac(True))
        d = out["data"]
        assert d["speech_verification"]["rule"] == "normal_only" and "asr_unverified" not in d
        assert "speech_detected_only_by_normal_vad" in d["reliability"]["soft_flags"]

    def test_no_speech_by_either_vad_is_unverified_but_visible(self):
        out = apply_asr_guard(stage("thank you for watching", pre=PRE_NONE), ac(False))
        d = out["data"]
        assert d["speech_verification"]["rule"] == "none" and d["asr_unverified"] is True and d["text"] == "thank you for watching"
        assert "no_vad_speech" in d["reliability"]["reasons"]

    def test_the_other_checks_still_apply_to_sensitive_only_speech(self):
        loop = "thank you " * 12
        out = apply_asr_guard(stage(loop.strip(), pre=PRE_SPEECH), ac(False))
        assert out["data"]["asr_unverified"] is True and "repetition_loop" in out["data"]["reliability"]["reasons"]

    def test_the_rule_table_is_total(self):
        cases = {("ok-speech", True): "both", ("ok-speech", False): "sensitive_only", ("ok-none", True): "normal_only",
                 ("ok-none", False): "none"}
        for (p, n), rule in cases.items():
            pre = PRE_SPEECH if p == "ok-speech" else PRE_NONE
            assert reconcile_vad(pre, {"no_speech_detected": not n, "speech_duration_s": 2.0})["rule"] == rule

    def test_no_second_check_available_keeps_sensitive_speech_with_a_flag(self):
        r = reconcile_vad(PRE_SPEECH, None)
        assert r["verified"] is True and "no_second_vad_check" in r["soft_flags"]

    def test_pipeline_whisper_detected_only_by_sensitive_vad(self, tmp_path):
        """PIPELINE-LEVEL: the stub VAD finds nothing at the normal threshold and the whisper on the sensitive retry; the acoustic stage's
        normal VAD (also stubbed) finds none.  The text must survive as VERIFIED evidence-eligible speech."""
        asr = RecordingASR("help me please")
        agent = StubVADAcoustic([(1.0, 2.0)], whisper_only=True)
        agent.analyze = lambda path, store=None: {"silence": ok({"no_speech_detected": True, "speech_duration_s": 0.0}), "volume": ok({}),
                                                  "speech_change": ok({}), "events": ok({"event_groups": [], "detected_events": []})}
        clip = mk(asr, agent).analyse_clip(wav_file(tmp_path, 4, amp=0.002))
        d = clip["asr"]["data"]
        assert d["speech_verification"]["rule"] == "sensitive_only" and "asr_unverified" not in d and d["text"] == "help me please"
        s = IS.IncidentSession(mk(RecordingASR("help me please"), agent), save=False)
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4, amp=0.002, name="w.wav")}, "whisper")
        assert s.meta[-1].get("asr_unverified") is not True and [t["text"] for t in s.turns] == ["help me please"]


# ============================================================================ 2B. VAD unavailable fails safe
class BrokenVAD(StubVADAcoustic):
    def speech_spans(self, wav16, threshold=None, sr=16000):
        raise RuntimeError("silero model could not be loaded")

    def analyze(self, path, store=None):
        e = {"status": "error", "message": "VAD failed", "error_type": "RuntimeError"}
        return {"silence": e, "volume": ok({}), "speech_change": ok({}), "events": ok({"event_groups": [], "detected_events": []})}


class TestVadUnavailable:
    def test_a_vad_exception_does_not_silently_verify_the_recording(self, tmp_path):
        clip = mk(RecordingASR("two people trapped in a burning car"), BrokenVAD()).analyse_clip(wav_file(tmp_path, 4))
        a = clip["asr"]
        assert a["status"] == "ok" and a["data"]["text"] == "two people trapped in a burning car"        # audio and text are preserved
        assert a["pre_asr_vad"]["status"] == "error" and "silero model" in a["pre_asr_vad"]["error"]       # the failure is exposed
        d = a["data"]
        assert d["asr_unverified"] is True and d["speech_verification"]["rule"] == "verification_failed"
        assert "speech_verification_failed" in d["reliability"]["reasons"] and "UNVERIFIED" in a["warning"]

    def test_unverified_text_does_not_reach_evidence_counts_or_services(self, tmp_path):
        res = mk(RecordingASR("two people trapped in a burning car"), BrokenVAD()).run_audio(wav_file(tmp_path, 4), save=False)
        assert res["asr_unverified_text"] == "two people trapped in a burning car"
        f = res["final"]
        assert not f.get("affected_people") and not f.get("people_involved") and f.get("recommended_service") in (None, "unknown")
        assert (f.get("occupant_count") or {}).get("count") in (None, 0) and not f.get("recommended_services")

    def test_session_keeps_it_visible_but_not_as_evidence(self, tmp_path):
        s = IS.IncidentSession(mk(RecordingASR("fire in the building"), BrokenVAD()), save=False)
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4)}, "speech")
        m = s.meta[-1]
        assert m["asr_unverified"] is True and m["text"] == "fire in the building" and s.turns == []
        assert "speech" in (m["asr_unverified_reason"] or "").lower()

    def test_pre_vad_not_supported_by_the_agent_but_acoustic_vad_ok_is_still_verified(self, tmp_path):
        class NoSpans:
            def availability(self): return {"vad": True}
            def analyze(self, path, store=None): return ac(True) | {"volume": ok({}), "speech_change": ok({}), "events": ok({"event_groups": [], "detected_events": []})}
        clip = mk(RecordingASR("help"), NoSpans()).analyse_clip(wav_file(tmp_path, 4))
        assert clip["asr"]["data"]["speech_verification"]["rule"] == "normal_only" and "asr_unverified" not in clip["asr"]["data"]

    def test_vad_switched_off_by_configuration_is_reported_not_rejected(self):
        out = apply_asr_guard(stage(pre={"status": "disabled", "reason": "x"}), None)
        d = out["data"]
        assert d["speech_verification"]["rule"] == "not_run_by_configuration" and "asr_unverified" not in d
        assert "speech_verification_not_run" in d["reliability"]["soft_flags"] and "switched off" in out["warning"]

    def test_both_checks_failing_is_unverified(self):
        out = apply_asr_guard(stage(pre={"status": "error", "error": "boom"}), {"silence": {"status": "error", "message": "x"}})
        assert out["data"]["asr_unverified"] is True and out["data"]["speech_verification"]["rule"] == "verification_failed"


# ============================================================================ 2C. fallback decoding path
class _Res:
    def __init__(self, text): self.text, self.language = text, "en"


class FakeQwenModel:
    def __init__(self): self.max_new_tokens, self.seen = 256, []

    def transcribe(self, audio=None, language=None):
        self.seen.append({"audio": audio, "budget": self.max_new_tokens})
        return [_Res("there is a fire")]


def agent_with_model(token_scores_fail=True, token_confidence=True):
    from asr_agent import ASRAgent
    a = ASRAgent(token_confidence=token_confidence)
    a.model = FakeQwenModel()
    if token_scores_fail:
        def boom(wav16, max_new_tokens=None): raise RuntimeError("generate() unsupported here")
        a._transcribe_with_scores = boom
    else:
        a._transcribe_with_scores = lambda wav16, max_new_tokens=None: {
            "text": "there is a fire", "language": "en", "token_probs": [0.9, 0.8],
            "decoding": {"generated_tokens": 5, "max_new_tokens": max_new_tokens or 256, "hit_token_limit": False}}
    return a


class TestFallbackDecoding:
    wav = np.zeros(16000 * 3, dtype=np.float32)

    def test_primary_path_reports_all_safeguards(self):
        d = agent_with_model(token_scores_fail=False).transcribe(wav16=self.wav, max_new_tokens=80)["data"]
        assert d["decoding_path"] == "generate_with_scores" and all(v for k, v in d["decoding_safeguards"].items())
        assert "decoding_warning" not in d and "decoding_fallback_reason" not in d

    def test_fallback_is_reported_and_names_the_missing_safeguard(self):
        a = agent_with_model()
        d = a.transcribe(wav16=self.wav, max_new_tokens=80)["data"]
        assert d["decoding_path"] == "public_transcribe_fallback" and "generate() unsupported here" in d["decoding_fallback_reason"]
        sg = d["decoding_safeguards"]
        assert sg["repetition_penalty"] is False and sg["greedy_decoding"] is False and sg["post_hoc_reliability_check"] is True
        assert "repetition-penalty" in d["decoding_warning"] and "graded after the fact" in d["decoding_warning"]

    def test_fallback_still_applies_the_token_budget_and_restores_it(self):
        a = agent_with_model()
        d = a.transcribe(wav16=self.wav, max_new_tokens=80)["data"]
        assert a.model.seen[0]["budget"] == 80 and d["decoding_safeguards"]["token_budget"] is True
        assert a.model.max_new_tokens == 256, "the model's own limit must be restored afterwards"

    def test_fallback_hears_the_same_trimmed_audio_as_the_primary_path(self):
        a = agent_with_model()
        a.transcribe(wav_path="/full/original.wav", wav16=self.wav, max_new_tokens=80)
        audio = a.model.seen[0]["audio"]
        assert isinstance(audio, tuple) and len(audio[0]) == len(self.wav)          # not the full file on disk

    def test_without_a_budget_the_report_says_so(self):
        d = agent_with_model().transcribe(wav16=self.wav)["data"]
        assert d["decoding_safeguards"]["token_budget"] is False and "without the speech-length token budget" in d["decoding_warning"]

    def test_fallback_text_is_still_graded(self):
        stg = ok({"text": "thank you " * 15, "language": "en", "token_confidence": {"status": "unavailable"}, "decoding_path": "public_transcribe_fallback"})
        stg["pre_asr_vad"] = PRE_SPEECH
        assert apply_asr_guard(stg, ac(True))["data"]["asr_unverified"] is True


# ============================================================================ 3. session provenance
def audio_session(tmp_path, acoustic):
    return IS.IncidentSession(mk(RecordingASR("there is a man with chest pain"), acoustic), save=False)


class TestSessionProvenance:
    def _bad(self, s, tmp_path, name):
        """add an ASR turn the guard marks unverified (pre-ASR VAD off, normal VAD sees nothing)"""
        good_ac, good_asr = s.pipe._acoustic, s.pipe._asr
        s.pipe._acoustic, s.pipe._asr = StubVADAcoustic([]), RecordingASR("thank you for watching")
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4, name=name)}, "bad")
        s.pipe._acoustic, s.pipe._asr = good_ac, good_asr

    def _good(self, s, tmp_path, name, text):
        s.pipe._asr = RecordingASR(text)
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4, name=name)}, "good")

    def _session(self, tmp_path):
        s = IS.IncidentSession(mk(RecordingASR("x"), StubVADAcoustic([(1.0, 4.0)])), save=False)
        return s

    def test_normal_speech_then_an_unverified_asr_turn(self, tmp_path, monkeypatch):
        monkeypatch.setattr(C, "ASR_PRE_VAD", False)
        s = self._session(tmp_path)
        s.pipe._acoustic = StubVADAcoustic([(1.0, 4.0)])
        self._good(s, tmp_path, "a.wav", "there is a man with chest pain")
        self._bad(s, tmp_path, "b.wav")
        ev = s.turns_with_provenance()
        assert [t["text"] for t in ev] == ["there is a man with chest pain"] and ev[0]["turn"] == 1
        assert ev[0]["input_mode"] == "asr" and ev[0]["asr_verified"] is True and ev[0]["evidence_status"] == "evidence"
        allt = s.all_turns_with_provenance()
        assert [(t["turn"], t["evidence_status"], t["asr_verified"]) for t in allt] == [(1, "evidence", True), (2, "excluded_unverified_asr", False)]
        assert allt[1]["text"] == "thank you for watching"                    # visible

    def test_an_unverified_turn_followed_by_a_verified_caller_turn(self, tmp_path, monkeypatch):
        monkeypatch.setattr(C, "ASR_PRE_VAD", False)
        s = self._session(tmp_path)
        self._bad(s, tmp_path, "a.wav")
        s.pipe._acoustic = StubVADAcoustic([(1.0, 4.0)])
        self._good(s, tmp_path, "b.wav", "there is a man with chest pain")
        ev = s.turns_with_provenance()
        assert len(ev) == 1 and ev[0]["text"] == "there is a man with chest pain"
        assert ev[0]["turn"] == 2, "evidence turn ids are the SESSION's turn numbers (#2), not the buffer position (1)"
        assert ev[0]["asr_verified"] is True and ev[0]["evidence_status"] == "evidence" and ev[0]["input_mode"] == "asr"
        assert s.meta[0]["asr_unverified"] is True and not s.meta[1].get("asr_unverified")

    def test_the_old_zip_would_have_mislabelled_the_typed_turn(self, tmp_path, monkeypatch):
        """verified, UNVERIFIED, dispatcher, typed caller - the exact sequence that misaligned buffer vs meta."""
        monkeypatch.setattr(C, "ASR_PRE_VAD", False)
        s = self._session(tmp_path)
        s.pipe._acoustic = StubVADAcoustic([(1.0, 4.0)])
        self._good(s, tmp_path, "a.wav", "an elderly man has chest pain")
        self._bad(s, tmp_path, "b.wav")
        s.add_dispatcher_turn("Is he conscious?")
        s.add_caller_text("yes")
        ev = s.turns_with_provenance()
        assert [(t["speaker"], t["turn"], t["text"]) for t in ev] == [
            ("caller", 1, "an elderly man has chest pain"), ("dispatcher", 3, "Is he conscious?"), ("caller", 4, "yes")]
        by = {t["turn"]: t for t in ev}
        assert by[1]["input_mode"] == "asr" and by[1]["asr_verified"] is True
        assert by[3]["input_mode"] is None and by[3]["evidence_status"] == "dispatcher_words_not_evidence"
        assert by[4]["input_mode"] == "typed" and by[4]["asr_verified"] is None and by[4]["evidence_status"] == "evidence"
        # and the typed "yes" still confirms the dispatcher's question, with the SESSION turn numbers
        f = s.assessment_facts() if hasattr(s, "assessment_facts") else IF.confirmed_facts(s.turns)
        assert f and f[0]["question_turn"] == 3 and f[0]["source_turn"] == 4

    def test_typed_dialogue_keeps_ids_and_modes(self):
        s = IS.IncidentSession(mk(RecordingASR("x"), StubVADAcoustic([(1, 4)])), save=False)
        s.add_typed_dialogue("C: a man fell\nD: Is he conscious?\nC: yes")
        ev = s.turns_with_provenance()
        assert [(t["speaker"], t["turn"], t["input_mode"]) for t in ev] == [("caller", 1, "typed"), ("dispatcher", 2, None), ("caller", 3, "typed")]

    def test_an_empty_asr_turn_does_not_shift_later_turns(self, tmp_path):
        s = IS.IncidentSession(mk(RecordingASR(""), StubVADAcoustic([(1.0, 4.0)])), save=False)
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4)}, "empty")
        s.add_caller_text("help")
        ev = s.turns_with_provenance()
        assert len(ev) == 1 and ev[0]["turn"] == 2 and ev[0]["input_mode"] == "typed"

    def test_unverified_text_is_excluded_from_the_merged_asr_and_scoring_inputs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(C, "ASR_PRE_VAD", False)
        s = self._session(tmp_path)
        self._bad(s, tmp_path, "a.wav")
        a = s.result["stages"]["asr"] if s.result and "stages" in s.result else None
        assert not s.turns and "thank you for watching" not in str(s.result["final"].get("incident_summary") or "")


# ============================================================================ 4. location uncertainty
class TestLocationUncertainty:
    def loc(self, text, mode):
        return IF.aggregate_location([{"turn": 1, "speaker": "caller", "text": text, "input_mode": mode}])["details"]["incident_location"]

    def test_every_level_of_an_asr_heard_hierarchy_is_uncertain_and_raw_wording_kept(self):
        d = self.loc("Umall ground floor footcourt entrance par hain", "asr")
        v = next(c for c in d["components"] if c["type"] == "venue")
        assert [h["level"] for h in v["hierarchy"]] == ["venue", "floor", "area"]
        assert all(h["asr_uncertain"] for h in v["hierarchy"]) and v["asr_uncertain"] and v["uncertain_levels"] == ["venue", "floor", "area"]
        assert [h["raw"] for h in v["hierarchy"]] == ["Umall", "ground floor", "footcourt entrance"]
        assert v["raw_text"] == "Umall ground floor footcourt entrance" and v["confidence"] == "medium"
        assert "unverified" in d["summary"] and d["uncertain_components"] == ["Umall > ground floor > footcourt entrance"]

    def test_the_floor_is_not_marked_verified_because_only_the_name_looked_odd(self):
        v = next(c for c in self.loc("Umall ground floor footcourt entrance par hain", "asr")["components"] if c["type"] == "venue")
        assert next(h for h in v["hierarchy"] if h["level"] == "floor")["asr_uncertain"] is True
        assert next(h for h in v["hierarchy"] if h["level"] == "area")["asr_uncertain"] is True

    def test_typed_text_has_no_asr_uncertainty(self):
        v = next(c for c in self.loc("Umall ground floor footcourt entrance par hain", "typed")["components"] if c["type"] == "venue")
        assert not v["asr_uncertain"] and v["uncertain_levels"] == [] and v["confidence"] == "high"

    def test_venue_without_a_name_is_still_asr_uncertain_when_heard(self):
        v = next(c for c in self.loc("basement parking mein hain", "asr")["components"] if c["type"] == "venue")
        assert v["asr_uncertain"] and all(h["asr_uncertain"] for h in v["hierarchy"])

    def test_devanagari_hierarchy(self):
        v = next(c for c in self.loc("हम Umall ग्राउंड फ्लोर फुटकोर्ट एंट्रेंस पर हैं", "asr")["components"] if c["type"] == "venue")
        assert [h["raw"] for h in v["hierarchy"]] == ["Umall", "ग्राउंड फ्लोर", "फुटकोर्ट एंट्रेंस"] and v["asr_uncertain"]


# ============================================================================ 5. caller relationship
def role(text):
    return IF.caller_role(T(("caller", text)))


class TestRelationshipClasses:
    @pytest.mark.parametrize("text,cls", [
        ("He is my father", "family_member"), ("she is my wife", "family_member"), ("mere pita ko chest pain hai", "family_member"),
        ("मेरी माँ गिर गई", "family_member"), ("He is my cousin", "family_member"),
        ("He is my friend", "friend"), ("mera dost behosh hai", "friend"), ("he is my close friend", "friend"), ("मेरा दोस्त गिर गया", "friend"),
        ("He is my neighbour", "known_person"), ("mere padosi ko attack aaya", "known_person"), ("I know him", "known_person"),
        ("he is my colleague", "known_person"), ("मेरे पड़ोसी हैं", "known_person"),
        ("I am a passerby", "witness"), ("I'm a stranger, I don't know him", "witness"), ("main rahgir hoon", "witness"), ("मैं अजनबी हूँ", "witness"),
        ("I am trapped in the car", "victim_or_involved"), ("mujhe chot lagi hai", "victim_or_involved"),
        ("There is a man with chest pain", "unknown"), ("send an ambulance", "unknown")])
    def test_each_class(self, text, cls):
        assert role(text)["role"] == cls, (text, role(text))

    def test_a_friend_is_not_a_family_member(self):
        r = role("He is my friend")
        assert r["role"] == "friend" and r["relationship"] == "friend" and r["role"] != "family_member"

    @pytest.mark.parametrize("text", ["he is not my father", "he is not my friend", "mera dost nahi hai", "I don't know him, he is not my relative"])
    def test_negated_relations_are_not_asserted(self, text):
        assert role(text)["role"] in ("unknown", "witness"), role(text)

    def test_a_third_persons_relation_is_not_the_callers(self):
        assert role("My friend's father is hurt")["role"] == "unknown"

    def test_victim_wins_over_a_relationship_word(self):
        assert role("my friend is hurt and I am trapped")["role"] == "victim_or_involved"

    def test_dispatcher_words_never_set_the_relationship(self):
        t = T(("dispatcher", "Is he your friend or your father?"), ("caller", "he has chest pain"))
        assert IF.caller_role(IF.caller_turns(t))["role"] == "unknown"

    def test_narrative_does_not_mislabel(self):
        r = IF.reconcile_incident({"emergency_type": "medical_emergency"}, T(("caller", "An elderly man has chest pain. He is my friend.")))
        info = r["additional_information"] or ""
        assert r["caller_role"]["role"] == "friend" and "friend" in info and "relative" not in info

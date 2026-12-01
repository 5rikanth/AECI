"""
Panel-review fixes (Phase 6).  Five groups, each with positive AND negative cases, English / Hindi / Hinglish:

  A. caller role wording            passer-by / bystander / "not a relative"  -> witness;  "my father" -> family_member
  B. Devanagari "में" in medical    "उसके chest में pain हो रहा है" -> chest_pain (not generic pain), no unsupported-pain claim
  C. location hierarchy             "Umall ground floor footcourt entrance par hain" -> venue > floor > area
  D. yes/no confirms ONE question   "Is he conscious?" "yes" confirms conscious;  "Do you need help?" "yes" confirms nothing
  E. ASR on non-speech audio        VAD before ASR, speech-only audio with ~300 ms padding, duration-scaled token budget,
                                    repetition guard, whisper handling, `asr_unverified` (kept, never evidence)

SCOPE: UNIT + MOCKED + PIPELINE-LEVEL (stub ASR / stub VAD for the pipeline logic; Silero VAD is used on the fixture WAVs only
when installed).  No Qwen, V2 LoRA, Qwen3-ASR, PANNs or real-GUI run is involved: nothing here measures real-model quality.
"""
import copy
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

import aeci_config as C                       # noqa: E402
import asr_guard as G                         # noqa: E402
import incident_facts as IF                   # noqa: E402
import incident_session as IS                 # noqa: E402
from aeci_pipeline import AECIPipeline, apply_asr_guard, classify_asr_stage   # noqa: E402
from aeci_status import ok                    # noqa: E402
from fakes import FakeASR, FakeExtractor, FakeService   # noqa: E402

AUDIO = os.path.join(HERE, "tests", "audio")


def T(*pairs, mode="typed"):
    return [{"turn": i + 1, "speaker": sp, "text": tx, "input_mode": mode} for i, (sp, tx) in enumerate(pairs)]


def caller(*texts, mode="typed"):
    return T(*[("caller", t) for t in texts], mode=mode)


# ============================================================================ A. caller role
class TestCallerRole:
    @pytest.mark.parametrize("text", [
        "I am a passerby, not a relative", "I'm just a bystander", "I was walking by, I'm a stranger to him",
        "main rahgir hoon", "main bas ek rahgir hoon, unka rishtedaar nahi hoon", "मैं राहगीर हूँ", "मैं उन्हें नहीं जानता, मैं अजनबी हूँ",
        "he is not related to me", "I don't know him", "main unhe nahi jaanta", "मैं उनका रिश्तेदार नहीं हूँ"])
    def test_bystander_wording_is_a_witness(self, text):
        r = IF.caller_role(caller(text))
        assert r["role"] == "witness" and r["relationship"] == "bystander_or_not_related", r
        assert r["evidence"] == text and r["source_turn"] == 1

    @pytest.mark.parametrize("text", ["He is my father", "she is my mother", "mere pita ko chest pain hai", "मेरे पिता को दर्द है",
                                      "meri wife behosh hai", "my husband fell"])
    def test_relative_is_a_family_member_not_an_occupant(self, text):
        r = IF.caller_role(caller(text))
        assert r["role"] == "family_member" and r["relationship"] == "relative", r

    @pytest.mark.parametrize("text", ["There is a man with chest pain", "send an ambulance", "mera naam Ravi hai", "yes", ""])
    def test_no_role_wording_stays_unknown(self, text):
        assert IF.caller_role(caller(text or "ok"))["role"] == "unknown"

    def test_victim_wording_still_wins(self):
        assert IF.caller_role(caller("I am trapped in the car, I am not a relative of the other driver"))["role"] == "victim_or_involved"

    def test_a_relative_is_not_reported_as_unrelated(self):
        # "not a relative" must not fire on a sentence about a relative
        assert IF.caller_role(caller("He is my father, he is a relative"))["role"] == "family_member"

    def test_dispatcher_words_never_set_the_role(self):
        t = T(("dispatcher", "Are you a passerby or a relative?"), ("caller", "he has chest pain"))
        assert IF.caller_role(IF.caller_turns(t))["role"] == "unknown"

    def test_role_flows_into_the_narrative_and_extraction(self):
        r = IF.reconcile_incident({"emergency_type": "medical_emergency"}, caller("An elderly man has chest pain. I am a passerby, not a relative."))
        assert r["caller_role"]["role"] == "witness"
        assert "bystander" in (r["additional_information"] or "")


# ============================================================================ B. Devanagari / mixed-script medical phrases
class TestMixedScriptMedical:
    @pytest.mark.parametrize("text", [
        "उसके chest में pain हो रहा है", "उन्हें chest में दर्द हो रहा है", "chest मे pain है", "उसे chest में बहुत pain है",
        "chest में तकलीफ है", "उनके छाती में pain है", "उसके सीने में pain हो रहा है", "uske chest mein dard ho raha hai",
        "he has pain in chest", "उन्हें चेस्ट पेन है"])
    def test_chest_pain_is_recognised(self, text):
        assert "chest_pain" in IF.concepts_in(text), text

    @pytest.mark.parametrize("text", ["उसके हाथ में pain हो रहा है", "उसके पैर में दर्द है", "chest में कुछ नहीं हुआ", "There is no chest pain"])
    def test_other_pain_or_negation_is_not_chest_pain(self, text):
        present = [c for c, pol, *_ in IF.concept_matches_ex(text) if c == "chest_pain" and pol == "present"]
        assert not present, text

    def test_no_unsupported_pain_claim_in_the_validator(self):
        model = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance",
                 "injuries": "chest pain", "additional_information": "Patient has chest pain.",
                 "affected_people": [{"description": "elderly man", "evidence": "chest pain", "conditions": [{"condition": "chest pain", "evidence": "chest pain"}]}]}
        r = IF.reconcile_incident(copy.deepcopy(model), caller("एक बुजुर्ग आदमी हैं। उसके chest में pain हो रहा है।"))
        bad = [u for u in r.get("unverified_claims") or [] if "pain" in str(u.get("claim", "")).lower()]
        assert not bad, bad
        p = [x for x in r["affected_people"] if x["role"] == "patient"]
        assert p and any("chest pain" in str(s).lower() for s in (p[0].get("symptoms") or []) + (p[0].get("signs") or [])), r["affected_people"]
        assert r["incident_established"] is not False


# ============================================================================ C. location hierarchy
def comps(text, mode="typed"):
    d = IF.aggregate_location(caller(text, mode=mode))["details"]["incident_location"]
    return d["components"], d


class TestLocationHierarchy:
    @pytest.mark.parametrize("text", ["Umall ground floor footcourt entrance par hain", "हम Umall ग्राउंड फ्लोर फुटकोर्ट एंट्रेंस पर हैं",
                                      "We are at Umall ground floor food court entrance", "hum Umall ke ground floor par footcourt entrance pe hain"])
    def test_full_hierarchy_is_kept(self, text):
        cs, _ = comps(text)
        v = [c for c in cs if c["type"] == "venue"]
        assert len(v) == 1, cs
        levels = {h["level"]: h["text"] for h in v[0]["hierarchy"]}
        assert levels.get("venue") == "Umall" and "floor" in levels["floor"].lower() or "फ्लोर" in levels["floor"]
        assert "entrance" in levels["area"].lower() or "एंट्रेंस" in levels["area"]
        assert "Umall" in v[0]["label"]

    def test_the_exact_phrase_is_not_reduced_to_a_fragment(self):
        cs, d = comps("Umall ground floor footcourt entrance par hain")
        assert "Umall" in d["summary"] and "ground floor" in d["summary"] and "footcourt entrance" in d["summary"]
        assert not any(c["label"] == "footcourt के entrance" for c in cs)

    def test_asr_heard_hierarchy_is_uncertain_at_every_level(self):
        # Phase 6 final: changed from "only the venue name is uncertain" - a mis-heard floor / entrance is as possible as a mis-heard name
        cs, _ = comps("Umall ground floor footcourt entrance par hain", mode="asr")
        v = next(c for c in cs if c["type"] == "venue")
        assert v["asr_uncertain"] and all(h["asr_uncertain"] for h in v["hierarchy"])
        typed, _ = comps("Umall ground floor footcourt entrance par hain", mode="typed")
        tv = next(c for c in typed if c["type"] == "venue")
        assert not tv["asr_uncertain"] and not any(h["asr_uncertain"] for h in tv["hierarchy"])

    @pytest.mark.parametrize("text,expect", [("City Mall third floor", "City Mall > third floor"), ("basement parking", "basement > parking"),
                                             ("Metro Plaza first floor lobby", "Metro Plaza > first floor > lobby")])
    def test_other_venues(self, text, expect):
        cs, _ = comps(text)
        assert next(c for c in cs if c["type"] == "venue")["label"] == expect

    @pytest.mark.parametrize("text", ["second floor par aag lagi hai", "दूसरी floor पर आग लगी है", "the fire is on the third floor", "near the lift",
                                      "Gate 3 ke paas accident hua hai", "I am at home", "send an ambulance"])
    def test_bare_floor_or_stray_word_is_not_a_place(self, text):
        cs, _ = comps(text)
        assert not [c for c in cs if c["type"] == "venue"], cs

    def test_existing_landmarks_still_work(self):
        cs, _ = comps("accident near Silk Board flyover, Gate 3 ke paas")
        assert {"flyover", "gate"} <= {c["type"] for c in cs}

    def test_model_location_is_still_unverified_when_not_spoken(self):
        d = IF.aggregate_location(caller("help me"), llm_location="Umall ground floor")["details"]
        assert d.get("model_location_unverified")


# ============================================================================ D. yes/no to a specific question
def conf(q, a):
    return IF.answer_confirmation(q, a)


class TestAnswerConfirmation:
    @pytest.mark.parametrize("q,a,concept,pol", [
        ("Is he conscious?", "yes", "conscious", "yes"), ("Is he breathing?", "no", "breathing", "no"),
        ("Is the patient bleeding?", "haan", "bleeding", "yes"), ("Kya woh saans le raha hai?", "haan", "breathing", "yes"),
        ("क्या वो बेहोश है?", "हाँ", "unconscious", "yes"), ("Is there a fire?", "yes", "fire", "yes"),
        ("Is there any smoke?", "nahi", "smoke", "no"), ("Does he have chest pain?", "yes", "chest_pain", "yes"),
        ("क्या उसे चेस्ट पेन है?", "हाँ", "chest_pain", "yes")])
    def test_specific_question_is_confirmed(self, q, a, concept, pol):
        c = conf(q, a)
        assert c and c["concept"] == concept and c["polarity"] == pol, c

    @pytest.mark.parametrize("q,a", [
        ("Do you need help?", "yes"), ("Is anyone hurt?", "yes"), ("Are you okay?", "yes"), ("Can you talk freely?", "yes"),
        ("Is he conscious or unconscious?", "yes"), ("Is he breathing and bleeding?", "yes"), ("Please stay on the line.", "yes"),
        ("Is he not breathing?", "yes"), ("Is he conscious?", "yes please hurry"), ("Is he conscious?", "maybe"), ("", "yes")])
    def test_generic_leading_or_unclear_questions_confirm_nothing(self, q, a):
        assert conf(q, a) is None

    def test_confirmed_fact_becomes_caller_evidence_with_the_question_kept(self):
        t = T(("dispatcher", "Is he conscious?"), ("caller", "yes"))
        ct = IF.caller_turns(t)
        assert "conscious" in IF.caller_concepts(ct)
        f = IF.confirmed_facts(t)[0]
        assert (f["concept"], f["polarity"], f["fact"], f["question"], f["answer"], f["source_turn"]) == (
            "conscious", "yes", "conscious", "Is he conscious?", "yes", 2)
        assert ct[0]["raw_text"] == "yes" and ct[0]["answered_question"] == "Is he conscious?"

    def test_negative_answer_is_a_negative_fact_not_a_present_one(self):
        t = T(("dispatcher", "Is he breathing?"), ("caller", "no"))
        assert "breathing" not in IF.caller_concepts(IF.caller_turns(t))
        assert IF.confirmed_facts(t)[0]["fact"] == "not breathing"

    def test_only_the_immediately_preceding_dispatcher_question_counts(self):
        t = T(("dispatcher", "Is he conscious?"), ("caller", "there is a man here"), ("caller", "yes"))
        assert IF.confirmed_facts(t) == []

    def test_dispatcher_words_alone_are_never_evidence(self):
        t = T(("dispatcher", "Is he conscious?"))
        assert IF.caller_turns(t) == [] and IF.confirmed_facts(t) == []

    def test_generic_yes_does_not_establish_an_incident(self):
        model = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance"}
        r = IF.reconcile_incident(copy.deepcopy(model), T(("caller", "I want to order pizza"), ("dispatcher", "Do you need help?"), ("caller", "yes")))
        assert r["incident_established"] is False and r["confirmed_by_answer"] == []

    def test_specific_yes_is_listed_in_the_extraction(self):
        r = IF.reconcile_incident({"emergency_type": "medical_emergency"},
                                  T(("caller", "An elderly man has chest pain"), ("dispatcher", "Is he conscious?"), ("caller", "yes")))
        assert [c["concept"] for c in r["confirmed_by_answer"]] == ["conscious"]


# ============================================================================ E. ASR guard: pure functions
class TestAsrGuardUnits:
    def test_regions_are_padded_merged_and_clipped(self):
        r = G.speech_regions([(1.0, 2.0), (2.4, 3.0), (8.0, 8.2)], 8.3)
        assert r == [(0.7, 3.3), (7.7, 8.3)]
        assert G.PAD_S == 0.3

    def test_trim_keeps_original_timestamps(self):
        sr = 16000
        wav = np.arange(10 * sr, dtype=np.float32) / (10 * sr)
        audio, segs = G.trim_to_speech(wav, [(1.0, 2.0), (5.0, 6.5)], sr)
        assert len(audio) == int(2.5 * sr)
        assert segs[0] == {"orig_start": 1.0, "orig_end": 2.0, "trim_start": 0.0, "trim_end": 1.0}
        assert segs[1]["orig_start"] == 5.0 and segs[1]["trim_start"] == 1.0
        assert G.to_original_time(1.5, segs) == 5.5 and G.to_original_time(0.25, segs) == 1.25 and G.to_original_time(9, segs) is None

    def test_token_budget_scales_with_speech_not_with_file_length(self):
        assert G.max_new_tokens_for(1.0) < G.max_new_tokens_for(10.0) < G.max_new_tokens_for(60.0)
        assert G.max_new_tokens_for(2.0, default=256) == 48 and G.max_new_tokens_for(60.0, default=256) == 256
        assert G.max_new_tokens_for(10.0) == 82            # 10 s * 5 tokens/s + 32 margin

    def test_whisper_is_normalised_but_silence_is_not(self):
        quiet = np.sin(np.linspace(0, 200, 16000)).astype(np.float32) * 0.03
        loud, gain = G.normalise_for_asr(quiet)
        assert gain > 20 and 0.6 < np.max(np.abs(loud)) <= 1.0
        z, g0 = G.normalise_for_asr(np.zeros(100, dtype=np.float32))
        assert g0 == 0.0 and not z.any()
        _, g1 = G.normalise_for_asr(np.full(100, 0.7, dtype=np.float32))
        assert g1 == 0.0
        assert G.WHISPER_VAD_THRESHOLD < 0.5

    @pytest.mark.parametrize("text,speech,found,reason", [
        ("thank you for watching", 0.0, False, "no_vad_speech"), ("thank you for watching", 2.0, False, "no_vad_speech"),
        ("one two three four five six seven eight nine ten", 1.0, True, "implausible_speech_rate"),
        ("thank you thank you thank you thank you thank you thank you", 30.0, True, "repetition_loop")])
    def test_invented_text_is_flagged(self, text, speech, found, reason):
        g = G.assess_reliability(text, speech, found)
        assert g["asr_unverified"] and reason in g["reasons"]

    @pytest.mark.parametrize("text,speech", [("there is a man with chest pain please send an ambulance", 6.0), ("help", 1.0),
                                             ("haan woh saans le raha hai", 3.0)])
    def test_normal_speech_is_not_flagged(self, text, speech):
        assert not G.assess_reliability(text, speech, True)["asr_unverified"]

    def test_token_limit_on_a_short_clip_is_hard_on_a_long_clip_soft(self):
        d = {"hit_token_limit": True}
        assert G.assess_reliability("hello there", 1.5, True, d)["asr_unverified"]
        long = G.assess_reliability("hello there my friend is hurt", 20.0, True, d)
        assert not long["asr_unverified"] and "hit_token_limit" in long["soft_flags"]

    def test_loop_collapses_in_a_copy_only(self):
        assert G.collapse_repetition("thank you thank you thank you thank you hello") == "thank you hello"
        assert G.collapse_repetition("I am here I am hurt") == "I am here I am hurt"

    def test_low_token_confidence_only_warns(self):
        g = G.assess_reliability("send help now", 3.0, True, None, 0.2)
        assert not g["asr_unverified"] and "low_token_confidence" in g["soft_flags"]


# ============================================================================ E. ASR guard: pipeline
class StubVADAcoustic:
    """Acoustic agent stand-in with a scripted VAD (speech_spans) so the pipeline's own pre-ASR logic is exercised."""
    def __init__(self, spans=(), whisper_only=False):
        self.spans, self.whisper_only, self.vad_calls = list(spans), whisper_only, []

    def availability(self):
        return {"vad": True, "panns": True}

    def speech_spans(self, wav16, threshold=None, sr=16000):
        self.vad_calls.append(threshold)
        if self.whisper_only and threshold is None:
            return []
        return list(self.spans)

    def analyze(self, path, store=None):
        none = not self.spans
        return {"silence": ok({"no_speech_detected": none, "speech_ratio": 0.0 if none else 0.5, "speech_duration_s":
                               0.0 if none else round(sum(e - s for s, e in self.spans), 2), "speech_segments": []}),
                "volume": ok({}), "speech_change": ok({}), "events": ok({"event_groups": [], "detected_events": []})}


class RecordingASR:
    def __init__(self, text="there is a man with chest pain", decoding=None):
        self.text, self.calls, self.decoding = text, [], decoding

    def load(self):
        return ok({"model": "SCRIPTED"})

    def unload(self):
        pass

    def transcribe(self, wav_path=None, wav16=None, max_new_tokens=None):
        self.calls.append({"samples": None if wav16 is None else len(wav16), "max_new_tokens": max_new_tokens})
        d = {"text": self.text, "language": "en", "model": "SCRIPTED", "token_confidence": {"status": "unavailable", "message": "scripted"}}
        if self.decoding:
            d["decoding"] = self.decoding
        return ok(d)


def wav_file(tmp_path, seconds=10, amp=0.2, name="x.wav"):
    import soundfile as sf
    x = (np.random.default_rng(1).standard_normal(int(16000 * seconds)) * amp).astype(np.float32)
    p = tmp_path / name
    sf.write(str(p), x, 16000, subtype="PCM_16")
    return str(p)


def mk(asr, ac):
    return AECIPipeline(asr_agent=asr, acoustic_agent=ac, extractor=FakeExtractor(), service_agent=FakeService(), verbose=False)


class TestAsrPipeline:
    def test_no_speech_means_asr_is_never_called(self, tmp_path):
        asr, ac = RecordingASR("Thank you for watching."), StubVADAcoustic([])
        clip = mk(asr, ac).analyse_clip(wav_file(tmp_path))
        assert asr.calls == [] and classify_asr_stage(clip["asr"]) == "no_speech_detected"
        assert clip["asr"]["reason"] == "no_speech_detected" and "not an ASR failure" in clip["asr"]["message"]

    def test_vad_runs_before_asr_and_asr_hears_only_speech_with_padding(self, tmp_path):
        asr, ac = RecordingASR(), StubVADAcoustic([(2.0, 3.0), (6.0, 8.0)])
        clip = mk(asr, ac).analyse_clip(wav_file(tmp_path, 10))
        assert ac.vad_calls and asr.calls
        n = asr.calls[0]["samples"] / 16000
        assert n == pytest.approx(1.6 + 2.6, abs=0.01)                    # (1+0.6) + (2+0.6) s, not 10 s
        pre = clip["asr"]["pre_asr_vad"]
        assert [(s["orig_start"], s["orig_end"]) for s in pre["regions"]] == [(1.7, 3.3), (5.7, 8.3)]
        assert pre["regions"][1]["trim_start"] == pytest.approx(1.6, abs=0.01)         # original timestamps are preserved
        assert "_audio" not in pre

    def test_token_budget_follows_speech_duration(self, tmp_path):
        short, long = RecordingASR(), RecordingASR()
        mk(short, StubVADAcoustic([(1.0, 2.0)])).analyse_clip(wav_file(tmp_path, 10, name="a.wav"))
        mk(long, StubVADAcoustic([(0.5, 9.5)])).analyse_clip(wav_file(tmp_path, 10, name="b.wav"))
        assert short.calls[0]["max_new_tokens"] < long.calls[0]["max_new_tokens"]
        assert short.calls[0]["max_new_tokens"] <= 80

    def test_whisper_is_retried_at_a_lower_threshold_on_normalised_audio(self, tmp_path):
        asr, ac = RecordingASR("help me"), StubVADAcoustic([(1.0, 2.0)], whisper_only=True)
        clip = mk(asr, ac).analyse_clip(wav_file(tmp_path, 4, amp=0.002))
        assert ac.vad_calls == [None, G.WHISPER_VAD_THRESHOLD]
        assert asr.calls and clip["asr"]["pre_asr_vad"]["normalised"] is True and clip["asr"]["pre_asr_vad"]["gain_db"] > 10

    def test_asr_stub_without_the_new_argument_still_works(self, tmp_path):
        from test_asr_speech_gate import CountingASR
        asr = CountingASR("hello there")
        clip = mk(asr, StubVADAcoustic([(1.0, 2.0)])).analyse_clip(wav_file(tmp_path, 4))
        assert asr.calls == 1 and classify_asr_stage(clip["asr"]) == "transcribed"

    def test_acoustic_agent_without_vad_spans_keeps_the_old_path(self, tmp_path):
        from test_asr_speech_gate import CountingASR, StubAcoustic
        asr = CountingASR("hello there")
        clip = mk(asr, StubAcoustic()).analyse_clip(wav_file(tmp_path, 4))
        assert asr.calls == 1 and clip["asr"]["pre_asr_vad"]["status"] == "not_supported" and "regions" not in clip["asr"]["pre_asr_vad"]

    def test_text_with_no_vad_speech_is_unverified_kept_and_not_evidence(self):
        stage = ok({"text": "thank you for watching", "language": "en", "token_confidence": {"status": "unavailable"}})
        ac = {"silence": ok({"no_speech_detected": True, "speech_duration_s": 0.0})}
        out = apply_asr_guard(stage, ac)
        d = out["data"]
        assert d["asr_unverified"] is True and d["text"] == "thank you for watching"          # kept, visible
        assert "UNVERIFIED" in out["warning"] and "NOT used as evidence" in out["warning"]

    def test_normal_transcript_is_not_flagged(self):
        stage = ok({"text": "there is a man with chest pain", "token_confidence": {"status": "unavailable"}})
        ac = {"silence": ok({"no_speech_detected": False, "speech_duration_s": 4.0})}
        assert "asr_unverified" not in apply_asr_guard(stage, ac)["data"]

    def test_unverified_text_never_reaches_facts_or_ies(self, tmp_path):
        looped = "two people trapped in a car on fire " * 8
        asr = RecordingASR(looped.strip(), decoding={"hit_token_limit": False})
        ac = StubVADAcoustic([(1.0, 1.5)])
        res = mk(asr, ac).run_audio(wav_file(tmp_path, 4), save=False)
        d = res["stages"]["asr"]["data"]
        assert d["asr_unverified"] is True and d["text"].startswith("two people trapped")
        assert res["asr_unverified_text"].startswith("two people trapped")
        f = res["final"]
        assert not f.get("affected_people") and not f.get("people_involved")
        assert (f.get("occupant_count") or {}).get("count") in (None, 0)
        assert d["text_deduplicated"].count("two people") == 1

    def test_session_shows_unverified_text_but_keeps_it_out_of_the_evidence_buffer(self, tmp_path, monkeypatch):
        # pre-ASR VAD off + normal VAD finds nothing -> the text is unverified (with the pre-VAD on, ASR would simply not have run)
        monkeypatch.setattr(C, "ASR_PRE_VAD", False)
        ac = StubVADAcoustic([])
        s = IS.IncidentSession(mk(RecordingASR("thank you for watching"), ac), save=False)
        s.add_caller_audio({"master_path": wav_file(tmp_path, 4)}, "speech")
        m = s.meta[-1]
        assert m["asr_unverified"] is True and m["text"] == "thank you for watching" and m["unverified_text"] == m["text"]
        assert [t["speaker"] for t in s.turns if t["text"]] == []

    def test_real_vad_on_the_fixture_audio_if_installed(self):
        pytest.importorskip("silero_vad")
        from acoustic_agent import AcousticAgent
        import soundfile as sf
        ag = AcousticAgent(device="cpu", verbose=False)
        sp, _ = sf.read(os.path.join(AUDIO, "A_speech_only.wav"), dtype="float32")
        if sp.ndim > 1:
            sp = sp.mean(axis=1)
        spans = ag.speech_spans(sp)
        assert spans and sum(e - s for s, e in spans) > 0.5
        noise = (np.random.default_rng(0).standard_normal(16000 * 3) * 0.05).astype(np.float32)
        assert ag.speech_spans(noise) == []


# ============================================================================ GUI (stubbed Streamlit AppTest) -- new fields appear
DIALOGUE = ("Caller: Umall ground floor footcourt entrance par hain. Ek uncle ko chest में pain हो रहा है. I am a passerby, not a relative.\n"
            "Dispatcher: Is he conscious?\n"
            "Caller: yes\n")


def test_gui_shows_role_hierarchy_and_confirmed_answer(monkeypatch, tmp_path):
    """STUBBED-BACKEND GUI test (Streamlit AppTest, scripted models): the new fields reach the dispatcher's screen."""
    import fakes
    import test_workflow as TW
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    TW._redirect_recordings(monkeypatch, tmp_path)
    model = {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance", "location": "Umall",
             "affected_people": [{"description": "uncle", "evidence": "chest में pain", "conditions": []}]}
    monkeypatch.setattr(fakes.FakeExtractor, "extract", lambda self, t: copy.deepcopy(model))
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(TW.HERE, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio[0].set_value("Typed transcript").run()
    at.text_area[0].set_value(DIALOGUE).run()
    at.button(key="an_text").click().run()
    assert not at.exception, [e.value for e in at.exception]
    page = TW._plain(TW._page(at))
    assert "Caller role" in page and "witness" in page and "bystander" in page
    assert "Umall > ground floor > footcourt entrance" in page
    assert "Confirmed by caller" in page and "Is he conscious?" in page
    final = at.session_state["history"][0]["final"]
    assert final["caller_role"]["role"] == "witness" and final["confirmed_by_answer"][0]["concept"] == "conscious"


def test_gui_source_has_the_unverified_and_no_speech_states():
    """Source-level check only (the unverified-ASR GUI path needs real audio + VAD; it is covered at session level above)."""
    src = open(os.path.join(HERE, "gui_app.py"), encoding="utf-8").read()
    assert "UNVERIFIED ASR - not used as evidence" in src and '"no_speech_detected"' in src

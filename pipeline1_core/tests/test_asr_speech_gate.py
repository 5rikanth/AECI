"""ASR speech-signal gate: digital silence must not produce fabricated text; everything else is still attempted.

REAL code under test: audio_io.signal_presence, AECIPipeline._asr_stage / analyse_clip / run_audio paths,
classify_asr_stage, flag_asr_without_vad_speech, IncidentSession, and the real fixture WAVs (tests/audio).
MOCKED: the ASR model (a counting stand-in whose transcript is scripted) and the acoustic agent (a stand-in with a
scripted VAD result). Whether the REAL Qwen3-ASR hallucinates on silence is checked by `run_model_checks.py --only asr`,
not here: these tests prove the gate stops the model from being called at all on silence."""
import os
import sys
import numpy as np
import pytest
import soundfile as sf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tests"))
import aeci_config as C                                         # noqa: E402
import audio_io                                                 # noqa: E402
from aeci_pipeline import AECIPipeline, classify_asr_stage, flag_asr_without_vad_speech   # noqa: E402
from aeci_status import ok, unavailable                         # noqa: E402
from fakes import FakeExtractor, FakeService                    # noqa: E402
from incident_session import IncidentSession                    # noqa: E402

AUDIO = os.path.join(HERE, "tests", "audio")


class CountingASR:
    def __init__(self, text="hello there", boom=None):
        self.text, self.boom, self.calls = text, boom, 0

    def load(self):
        return ok({"model": "SCRIPTED"})

    def unload(self):
        pass

    def transcribe(self, wav_path=None, wav16=None):
        self.calls += 1
        if self.boom:
            raise self.boom
        return ok({"text": self.text, "language": "en", "model": "SCRIPTED",
                   "token_confidence": {"status": "unavailable", "message": "scripted"}})


class StubAcoustic:
    """Stands in for the acoustic agent; records that it ran and reports a scripted VAD result."""
    def __init__(self, no_speech=False):
        self.no_speech, self.calls = no_speech, 0

    def availability(self):
        return {"vad": True, "panns": True}

    def analyze(self, path, store=None):
        self.calls += 1
        return {"silence": ok({"no_speech_detected": self.no_speech, "speech_ratio": 0.0 if self.no_speech else 0.8,
                               "speech_duration_s": 0.0 if self.no_speech else 5.0, "speech_segments": []}),
                "volume": ok({}), "speech_change": ok({}), "events": ok({"event_groups": [], "detected_events": []})}


def pipe(asr, acoustic=None, **kw):
    p = AECIPipeline(asr_agent=asr, acoustic_agent=acoustic or StubAcoustic(), extractor=FakeExtractor(),
                     service_agent=FakeService(), verbose=False, **kw)
    return p


def raw(path):
    """A prepared-recording dict built WITHOUT ingestion validation (audio_io.validate_audio refuses digital silence
    before the pipeline ever sees it; these tests exercise the pipeline's own gate behind it)."""
    return {"master_path": path}


def prep_file(path):
    r = audio_io.prepare_master_from_file(path)
    assert r["status"] == "ok", r
    return r["data"]


def write_wav(tmp_path, name, x, sr=16000):
    p = tmp_path / name
    sf.write(str(p), x.astype(np.float32), sr, subtype="PCM_16")
    return str(p)


def speech_at(rms_dbfs):
    x, _ = sf.read(os.path.join(AUDIO, "A_speech_only.wav"), dtype="float64")
    return x * (10 ** (rms_dbfs / 20) / np.sqrt(np.mean(x ** 2)))


# ------------------------------------------------------------------ layer 1 already existed: ingestion validation
def test_ingestion_already_refuses_digital_silence_before_the_pipeline_runs():
    """audio_io.validate_audio (SILENT_PEAK_DBFS) rejects dead-mic recordings outright, so in the GUI a silent file
    never reaches ASR. The pipeline gate below is the second layer for callers that skip that step."""
    r = audio_io.prepare_master_from_file(os.path.join(AUDIO, "S_silence.wav"))
    assert r["status"] == "error" and r["error_type"] == "InvalidRecording" and "No signal" in r["message"]
    assert C.ASR_MIN_PEAK_DBFS == C.SILENT_PEAK_DBFS            # one threshold, so the two layers cannot disagree


# ------------------------------------------------------------------ the pure gate
def test_signal_presence_digital_silence_has_no_signal():
    assert audio_io.signal_presence(np.zeros(16000))["has_signal"] is False
    assert audio_io.signal_presence(np.zeros(0))["has_signal"] is False


def test_signal_presence_uses_peak_so_quiet_speech_is_not_blocked():
    thr = C.ASR_MIN_PEAK_DBFS
    assert thr == -60.0
    for rms in (-20, -50, -60, -70, -79):                      # speech peaks ~20 dB above its RMS
        s = audio_io.signal_presence(speech_at(rms))
        assert s["has_signal"] is True, (rms, s)
    assert audio_io.signal_presence(speech_at(-85))["has_signal"] is False    # documents the limit: ~-65 dBFS peak


def test_signal_presence_a_few_lsb_of_dither_is_not_signal():
    rng = np.random.default_rng(0)
    assert audio_io.signal_presence(rng.integers(-1, 2, 16000) / 32768.0)["has_signal"] is False


# ------------------------------------------------------------------ pipeline: silence never reaches ASR; acoustic still runs
def test_digital_silence_fixture_does_not_call_asr_and_gives_no_text():
    asr, ac = CountingASR("Thank you for watching."), StubAcoustic(no_speech=True)
    clip = pipe(asr, ac).analyse_clip(os.path.join(AUDIO, "S_silence.wav"))
    assert asr.calls == 0                                       # the model was never given the chance to invent text
    st = clip["asr"]
    assert st["status"] == "not_applicable" and st["reason"] == "no_speech_signal" and st.get("data") is None
    assert "not an ASR failure" in st["message"] and classify_asr_stage(st) == "no_speech_signal"


def test_acoustic_analysis_still_runs_independently_during_silence():
    asr, ac = CountingASR(), StubAcoustic(no_speech=True)
    clip = pipe(asr, ac).analyse_clip(os.path.join(AUDIO, "S_silence.wav"))
    assert ac.calls == 1 and clip["acoustic"]["events"]["status"] == "ok" and asr.calls == 0


@pytest.mark.parametrize("name", ["A_speech_only.wav", "V_whisper.wav", "P_long_pause.wav", "N_pink_noise.wav"])
def test_speech_whisper_pause_and_noise_fixtures_are_all_still_attempted(name):
    asr = CountingASR("some words")
    clip = pipe(asr).analyse_clip(prep_file(os.path.join(AUDIO, name))["master_path"])
    assert asr.calls == 1 and classify_asr_stage(clip["asr"]) == "transcribed", name


def test_whisper_fixture_is_the_documented_attenuated_speech_not_natural_whispering():
    """V_whisper.wav is A_speech_only at -50 dBFS RMS (see manifest). It exercises the gate's level margin, not
    whisper acoustics (breathy, voiceless speech), which no fixture here contains."""
    import json
    m = {e["case"]: e for e in json.load(open(os.path.join(AUDIO, "manifest.json")))}
    assert m["V"]["source"] == "real, attenuated" and "-50" in m["V"]["description"]


@pytest.mark.parametrize("rms", [-55, -65, -75])
def test_quiet_genuine_speech_levels_are_attempted(tmp_path, rms):
    asr = CountingASR("quiet words")
    path = write_wav(tmp_path, f"q{rms}.wav", speech_at(rms))
    pipe(asr).analyse_clip(prep_file(path)["master_path"])
    assert asr.calls == 1


def test_inaudibly_quiet_audio_is_gated(tmp_path):
    asr = CountingASR()
    path = write_wav(tmp_path, "inaudible.wav", speech_at(-90))
    clip = pipe(asr).analyse_clip(path)
    assert asr.calls == 0 and classify_asr_stage(clip["asr"]) == "no_speech_signal"


# ------------------------------------------------------------------ distinguishable statuses
def test_failure_empty_transcription_no_speech_unavailable_and_success_are_all_distinguishable():
    speech = prep_file(os.path.join(AUDIO, "A_speech_only.wav"))["master_path"]
    silence = os.path.join(AUDIO, "S_silence.wav")
    got = {}
    got["transcribed"] = pipe(CountingASR("words")).analyse_clip(speech)["asr"]
    got["empty_transcription"] = pipe(CountingASR("")).analyse_clip(speech)["asr"]
    got["asr_failed"] = pipe(CountingASR(boom=RuntimeError("CUDA out of memory"))).analyse_clip(speech)["asr"]
    got["no_speech_signal"] = pipe(CountingASR("x")).analyse_clip(silence)["asr"]
    p = pipe(CountingASR("x")); p.load_asr = lambda: None; p.load_status["asr"] = unavailable("model not loaded")
    got["asr_unavailable"] = p.analyse_clip(speech)["asr"]
    for expected, stage in got.items():
        assert classify_asr_stage(stage) == expected, (expected, stage)
    assert len({(s["status"], s.get("reason")) for s in got.values()}) == 5          # five different (status, reason) pairs
    assert got["asr_failed"]["status"] == "error" and "CUDA out of memory" in got["asr_failed"]["message"]
    assert got["empty_transcription"]["status"] == "ok" and got["empty_transcription"]["reason"] == "empty_transcription"
    assert got["asr_unavailable"]["status"] == "unavailable"


def test_typed_text_and_disabled_asr_are_not_reported_as_asr_outcomes():
    from aeci_status import skipped
    assert classify_asr_stage(skipped("typed transcript -- no ASR")) == "not_run" and classify_asr_stage(None) == "not_run"


# ------------------------------------------------------------------ VAD cross-check (flag, never delete)
def test_text_without_any_vad_speech_is_flagged_but_kept():
    asr_stage = ok({"text": "Thank you."})
    out = flag_asr_without_vad_speech(asr_stage, StubAcoustic(no_speech=True).analyze("x"))
    assert out["data"]["vad_found_no_speech"] is True and "check the audio" in out["warning"]
    assert out["data"]["text"] == "Thank you."                          # a whisper the VAD missed must not be lost


def test_no_flag_when_vad_heard_speech_or_when_there_is_no_text():
    heard = StubAcoustic(no_speech=False).analyze("x")
    assert "warning" not in flag_asr_without_vad_speech(ok({"text": "hi"}), heard)
    assert "warning" not in flag_asr_without_vad_speech(ok({"text": ""}), StubAcoustic(no_speech=True).analyze("x"))
    assert "warning" not in flag_asr_without_vad_speech(ok({"text": "hi"}), None)


def test_silence_with_a_glass_break_has_signal_so_asr_is_attempted_and_a_hallucination_is_flagged():
    """Glass in digital silence IS signal: ASR may run, and if it returns text while the VAD heard no speech, the
    text is flagged for the dispatcher. PANNs detecting the glass is checked on the real model (test_panns_real)."""
    asr, ac = CountingASR("Thanks for watching"), StubAcoustic(no_speech=True)
    clip = pipe(asr, ac).analyse_clip(prep_file(os.path.join(AUDIO, "S_silence_glass_32k.wav"))["master_path"])
    assert asr.calls == 1 and ac.calls == 1
    assert clip["asr"]["data"]["vad_found_no_speech"] is True and clip["asr"]["data"]["text"] == "Thanks for watching"


# ------------------------------------------------------------------ full run_audio path and the incident session
def test_run_audio_on_silence_has_no_transcript_no_extraction_and_still_reports_acoustics(tmp_path):
    asr, ac = CountingASR("hallucinated"), StubAcoustic(no_speech=True)
    res = pipe(asr, ac).run_audio(os.path.join(AUDIO, "S_silence.wav"), save=False)
    assert asr.calls == 0 and res["stages"]["asr"]["reason"] == "no_speech_signal"
    assert res["final"]["transcription"] == "" and res["stages"]["acoustic"]["events"]["status"] == "ok"
    assert res["stages"]["extraction"]["status"] == "unavailable"       # nothing to extract from, and nothing invented


def test_incident_session_records_a_silent_turn_without_inventing_caller_words():
    asr, ac = CountingASR("hallucinated"), StubAcoustic(no_speech=True)
    s = IncidentSession(pipe(asr, ac), save=False)
    first = prep_file(os.path.join(AUDIO, "A_speech_only.wav"))
    s.add_caller_audio(first, "speech")
    s.add_dispatcher_turn("Are you safe?", "suggested")
    s.add_caller_audio(raw(os.path.join(AUDIO, "S_silence.wav")), "silence")
    last = s.meta[-1]
    assert last["speaker"] == "caller" and last["no_transcript"] is True and last["asr_state"] == "no_speech_signal"
    # Phase 6: the first clip's text came back although the (stub) VAD found NO speech, so it is now marked asr_unverified: shown,
    # but not evidence. Previously it was kept as a caller turn with only a warning. Neither turn is a caller turn any more.
    assert s.meta[0].get("asr_unverified") is True and s.meta[0]["text"] == "hallucinated"
    assert last["text"] == "" and [t["speaker"] for t in s.turns] == ["dispatcher"]    # no fake caller turn
    assert asr.calls == 1                                                                         # only the speech clip hit ASR
    assert s.result["stages"]["acoustic"]["events"]["status"] == "ok"                             # acoustics of the silent turn kept

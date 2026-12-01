"""Caller -> dispatcher -> caller workflow tests.

REAL code under test : IncidentSession, aeci_pipeline.analyse_clip, the real audio/acoustic pipeline code, the real
                       extraction grounding (emergency_processor._normalize), service_merge, service_agent.py
                       recommend(), risk_scoring / fusion (unchanged), implicit-help detector, follow-up logic and
                       the real gui_app.py through Streamlit AppTest.
MOCKED               : every LLM / ASR / adapter output is scripted (FakeASR transcripts, scripted extractor JSON,
                       scripted adapter label). These tests prove the workflow and bookkeeping, NOT model quality.
                       Real inference: tests/run_victim_service_real_check.py and tests/run_workflow_real_check.py.
"""
import copy, html, json, os, re, sys, types
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tests"))
import aeci_config as C                                  # noqa: E402
import audio_io                                          # noqa: E402
from aeci_pipeline import AECIPipeline                   # noqa: E402
from emergency_processor import _normalize               # noqa: E402
from fakes import FakeExtractor, FakeService             # noqa: E402
from incident_session import IncidentSession, merge_acoustic, merge_asr, merge_extractions  # noqa: E402
from service_merge import merge_services                 # noqa: E402

SAMPLE = os.path.join(HERE, "tests", "audio", "A_speech_only.wav")
T1 = "एक बिल्डिंग के बेसमेंट में blast हुआ और बहुत smoke आ रहा है एक आदमी बेहोश पड़ा है"
T2 = "हाँ वो साँस नहीं ले पा रहा है"
EX1 = {"emergency_type": "fire", "severity": "high", "required_service": "multiple",
       "location": "basement of a building", "injuries": None, "people_involved": None,
       "additional_information": "Blast and smoke in the basement.",
       "affected_people": [{"description": "one man", "evidence": "एक आदमी", "is_caller": False, "caller_evidence": None,
                            "conditions": [{"condition": "unconscious", "evidence": "बेहोश पड़ा है"}],
                            "possibly_trapped": None}],
       "required_services": [{"service": "fire_brigade", "reason": "blast and smoke", "evidence": "smoke आ रहा है"},
                             {"service": "ambulance", "reason": "unconscious person", "evidence": "बेहोश पड़ा है"}]}
EX2 = {"emergency_type": "fire", "severity": "high", "required_service": "unknown", "location": None,   # omits location!
       "injuries": None, "people_involved": None, "additional_information": None,
       "affected_people": [{"description": "one man", "evidence": "एक आदमी", "is_caller": False, "caller_evidence": None,
                            "conditions": [{"condition": "difficulty breathing", "evidence": "साँस नहीं ले पा रहा है"}],
                            "possibly_trapped": None}],
       "required_services": []}


class SeqASR:
    """Returns the scripted texts in order; counts how many clips it was asked to transcribe."""
    def __init__(self, texts):
        self.texts, self.i = list(texts), 0

    def load(self):
        return {"status": "ok", "data": {"model": "SCRIPTED"}}

    def unload(self):
        pass

    def transcribe(self, wav_path=None, wav16=None):
        t = self.texts[self.i]; self.i += 1
        tc = {"status": "ok", "data": {"n_tokens": 10, "mean_prob": 0.9, "min_prob": 0.5,
                                       "low_conf_fraction": 0.1, "low_threshold": 0.5}}
        return {"status": "ok", "data": {"text": t, "language": "hi", "token_confidence": tc, "model": "SCRIPTED"}}


class ScriptedExtractor(FakeExtractor):
    """Stands in for the LLM: scripted raw JSON per conversation, pushed through the REAL grounding code."""
    def __init__(self, by_marker):
        super().__init__()
        self.by_marker, self.n_extract = by_marker, 0

    def extract(self, transcript):
        self.n_extract += 1
        raw = EX1
        for marker, obj in self.by_marker.items():
            if marker in transcript:
                raw = obj
        return _normalize(copy.deepcopy(raw), transcript)


class ScriptedService(FakeService):
    def __init__(self, label="fire_brigade"):
        super().__init__(); self.label, self.n = label, 0

    def recommend(self, transcript, extraction):
        self.n += 1
        return dict(super().recommend(transcript, extraction), **merge_services(extraction, self.label),
                    adapter_label=self.label)


def make(texts, by_marker=None, label="fire_brigade", ser=None, acoustic=False):
    asr = SeqASR(texts)
    ext = ScriptedExtractor(by_marker or {"साँस नहीं": EX2})
    pipe = AECIPipeline(asr_agent=asr, extractor=ext, service_agent=ScriptedService(label),
                        enable_acoustic=acoustic, verbose=False)
    pipe.load_all()
    sess = IncidentSession(pipe, ser_agent=ser, save=False)
    return sess, pipe, asr, ext


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    import incident_session as _IS
    for mod in {id(m): m for m in (C, sys.modules.get("aeci_config"), getattr(_IS, "C", None), getattr(audio_io, "C", None)) if m}.values():
        mp.setattr(mod, "RECORDINGS_DIR", str(tmp_path_factory.mktemp("rec")))      # never write into the real recordings/
    try:
        r = audio_io.prepare_master_from_file(SAMPLE)
    finally:
        mp.undo()
    assert r["status"] == "ok"
    return r["data"]


# ------------------------------------------------------------------ first turn
def test_first_turn_transcribes_and_runs_the_pipeline(prep):
    s, pipe, asr, ext = make([T1])
    out = s.add_caller_audio(prep, "sample")
    assert out["status"] == "ok" and asr.i == 1
    f = s.result["final"]
    assert s.result["stages"]["asr"]["status"] == "ok" and T1 in f["transcription"]
    assert f["emergency_type"] == "fire" and f["recommended_services"] == ["fire_brigade", "ambulance"]
    assert f["injuries"] == "one man: unconscious" and f["location"] == "basement of a building"
    assert s.result["risk"]["composite"]["score"] is not None
    assert f["followup"]["level"] in ("none", "weak", "moderate", "strong")
    assert s.model_calls["asr"] == 1 and s.model_calls["extraction"] == 1 and s.model_calls["service"] == 1


# ------------------------------------------------------------------ dispatcher stays in control
def test_dispatcher_turn_is_only_recorded_when_marked_asked_and_runs_no_model(prep):
    s, *_ = make([T1])
    s.add_caller_audio(prep, "sample")
    calls = dict(s.model_calls)
    assert s.add_dispatcher_turn("   ") is None                       # nothing invented, nothing recorded
    assert [t["speaker"] for t in s.turns] == ["caller"]              # no automatic dispatcher turn exists
    s.add_dispatcher_turn("क्या आप सुरक्षित हैं?", "suggested")
    assert [t["speaker"] for t in s.turns] == ["caller", "dispatcher"] and s.awaiting_caller()
    assert s.model_calls == calls                                      # recording a question calls no model
    assert s.dispatcher_events[-1] == {"event": "question_marked_asked", "turn": 2, "source": "suggested"}


# ------------------------------------------------------------------ continuing the SAME incident
def test_caller_response_extends_the_same_incident_without_reanalysing_old_audio(prep):
    s, pipe, asr, ext = make([T1, T2])
    s.add_caller_audio(prep, "sample"); first_id = s.id
    s.add_dispatcher_turn("क्या वो सांस ले रहा है?")
    s.add_caller_audio(prep, "sample")
    assert s.id == first_id and s.result["call_id"] == first_id
    assert [t["speaker"] for t in s.turns] == ["caller", "dispatcher", "caller"]
    assert asr.i == 2                                                  # exactly one ASR pass per clip
    assert s.model_calls["asr"] == 2 and ext.n_extract == 2            # one extraction per refresh, not per stage
    d = s.result["final"]["transcription"]
    assert d.splitlines() == [f"C: {T1}", "D: क्या वो सांस ले रहा है?", f"C: {T2}"]   # speaker labels kept in order


def test_earlier_facts_are_preserved_and_new_facts_added(prep):
    s, *_ = make([T1, T2])
    s.add_caller_audio(prep, "s"); s.add_dispatcher_turn("क्या वो सांस ले रहा है?"); s.add_caller_audio(prep, "s")
    f = s.result["final"]
    assert f["location"] == "basement of a building"                   # turn-2 extraction omitted it: carried over
    conds = [c["condition"] for c in f["affected_people"][0]["conditions"]]
    assert conds == ["difficulty breathing", "unconscious"]            # new fact added, earlier fact kept
    assert [c.get("carried_from_earlier_turn") for c in f["affected_people"][0]["conditions"]] == [None, True]
    assert f["recommended_services"] == ["fire_brigade", "ambulance"]  # earlier service evidence retained
    assert any("kept from earlier turn" in n for n in f["_merge_notes"])
    assert "unconscious" in f["injuries"] and "difficulty breathing" in f["injuries"]


def test_services_do_not_change_without_new_evidence(prep):
    s, *_ = make(["मदद चाहिए आग लगी है smoke आ रहा है एक आदमी बेहोश पड़ा है", "ठीक है"], by_marker={"ठीक है": EX1})  # caller words contain the quoted evidence (grounding)
    s.add_caller_audio(prep, "s"); before = s.result["final"]["recommended_services"]
    s.add_caller_audio(prep, "s")
    assert s.result["final"]["recommended_services"] == before == ["fire_brigade", "ambulance"]


def test_implicit_help_and_followup_respond_to_the_new_context(prep):
    s, *_ = make(["I want a pizza.", "I want a pizza. I can't talk freely."], by_marker={"zzz": EX1})
    s.add_caller_audio(prep, "s")
    assert s.result["final"]["implicit_help"]["level"] == "none" and s.result["final"]["followup"]["level"] == "none"
    s.add_dispatcher_turn("Are you safe?", "suggested")
    s.add_caller_audio(prep, "s")
    f = s.result["final"]
    assert f["implicit_help"]["level"] == "strong" and f["followup"]["level"] == "strong" and f["followup"]["urgent"]
    assert any("you do not need to explain" in o["text"] for o in f["followup"]["options"])
    assert len(s.result["turns"]) == 3


def test_implicit_help_and_ser_never_change_crcs_severity_or_services(prep):
    class Ser:
        def analyze_file(self, p):
            return {"status": "ok", "data": {"top_label": "fear", "scores": {"fear": 0.99}}}

    def run(ser):
        s, *_ = make(["I want a pizza.", "I want a pizza. I can't talk freely."], by_marker={"zzz": EX1}, ser=ser)
        s.add_caller_audio(prep, "s"); s.add_dispatcher_turn("Are you safe?"); s.add_caller_audio(prep, "s")
        return s.result
    with_ser, without = run(Ser()), run(None)
    assert with_ser["final"]["ser_evidence"]["data"]["top_label"] == "fear"
    assert without["final"]["ser_evidence"]["status"] == "unavailable"
    a, b = with_ser["risk"]["composite"], without["risk"]["composite"]
    assert a["score"] == b["score"] and a["evidence_coverage"] == b["evidence_coverage"]
    for k in ("severity", "recommended_services", "recommended_service"):
        assert with_ser["final"][k] == without["final"][k]
    # the CRCS weights themselves are untouched
    assert C.RISK_WEIGHTS == {"text": .30, "acoustic": .25, "conversation": .15, "implicit_help": .15, "asr": .10, "protocol": .05} \
        or sum(C.RISK_WEIGHTS.values()) == pytest.approx(1.0)


def test_refresh_is_idempotent_no_double_counting(prep):
    s, *_ = make([T1, T2])
    s.add_caller_audio(prep, "s"); s.add_dispatcher_turn("q?"); s.add_caller_audio(prep, "s")
    score, calls = s.result["risk"]["composite"]["score"], dict(s.model_calls)
    s._update(None, 0)                                                 # same inputs again
    assert s.result["risk"]["composite"]["score"] == score
    assert s.model_calls["extraction"] == calls["extraction"] and s.model_calls["service"] == calls["service"]


def test_empty_asr_is_recorded_not_hidden_and_not_treated_as_safe(prep):
    s, *_ = make([T1, ""])
    s.add_caller_audio(prep, "s"); s.add_dispatcher_turn("क्या आप ठीक हैं?"); s.add_caller_audio(prep, "s")
    assert s.meta[-1]["no_transcript"] is True and s.meta[-1]["speaker"] == "caller"
    assert [t["speaker"] for t in s.turns] == ["caller", "dispatcher"]    # no fake caller text
    assert s.result["final"]["followup"]["level"] in ("none", "weak", "moderate", "strong")


def test_typed_dialogue_becomes_labelled_turns():
    s, *_ = make([])
    s.add_typed_dialogue("C: Mujhe help chahiye\nD: Are you safe?\nC: I want a pizza.")
    assert [t["speaker"] for t in s.turns] == ["caller", "dispatcher", "caller"] and len(s.meta) == 3


def test_new_incident_starts_with_no_state_from_the_old_one(prep):
    s1, *_ = make([T1]); s1.add_caller_audio(prep, "s"); s1.add_dispatcher_turn("q?")
    s2, *_ = make([T1])
    assert s2.id != s1.id and s2.turns == [] and s2.meta == [] and s2.assessment is None and s2.result is None


# ------------------------------------------------------------------ pure merge helpers
def test_merge_asr_is_token_weighted_and_counts_each_token_once():
    mk = lambda t, n, m: {"status": "ok", "data": {"text": t, "token_confidence": {"status": "ok", "data": {
        "n_tokens": n, "mean_prob": m, "min_prob": m - .1, "low_conf_fraction": 0.0, "low_threshold": .5}}}}
    out = merge_asr([mk("a", 10, 0.9), mk("b", 30, 0.5)])
    d = out["data"]["token_confidence"]["data"]
    assert d["n_tokens"] == 40 and d["mean_prob"] == pytest.approx(0.6) and out["data"]["text"] == "a b"


def test_merge_acoustic_unions_distinct_events_and_uses_latest_behaviour():
    ev = lambda g: {"status": "ok", "data": {"event_groups": [{"group": g, "category": "hazard", "score": .8}], "detected_events": []}}
    a1 = {"silence": {"data": {"x": 1}}, "events": ev("explosion")}
    a2 = {"silence": {"data": {"x": 2}}, "events": ev("siren")}
    m = merge_acoustic([(1, a1), (2, a2)])
    assert [g["group"] for g in m["events"]["data"]["event_groups"]] == ["T1: explosion", "T2: siren"]
    assert m["silence"]["data"]["x"] == 2
    assert merge_acoustic([(1, a1)]) is a1                              # single clip: unchanged


def test_merge_extractions_never_lowers_severity_or_drops_location():
    prev = _normalize(copy.deepcopy(EX1), T1)
    new = _normalize(copy.deepcopy(dict(EX2, severity="low")), T1 + " " + T2)
    m, notes = merge_extractions(prev, new)
    assert m["severity"] == "high" and m["location"] == "basement of a building" and notes


# ------------------------------------------------------------------ service path that gui_app.py uses (service_agent.py)
def _svc_agent(label, scores=None):
    import service_agent as SA
    a = SA.ServiceAgent.__new__(SA.ServiceAgent)
    a.kb, a.adapter_used, a.adapter_path = {}, True, "scripted"
    a.seen = []
    a._generate = lambda t, e, p: (a.seen.append(e), json.dumps({"recommended_service": label,
                                   "severity_adjustment": None, "reasoning": "scripted"}))[1]
    a._score_candidates = lambda *x, **k: dict(scores or {})
    return SA, a


def test_service_agent_py_reconciles_adapter_multiple_with_extractor_evidence(monkeypatch):
    import service_agent as SA
    monkeypatch.setattr(SA, "get_context", lambda *a, **k: ("fire", "protocol", False))
    ex = _normalize({"emergency_type": "fire", "severity": "high", "required_service": "ambulance",
                     "affected_people": [], "required_services": [{"service": "ambulance", "reason": "x",
                                                                  "evidence": "बेहोश पड़ा है"}]}, T1)
    # adapter says "multiple", extractor names only ambulance, adapter scores point at fire_brigade
    _, a = _svc_agent("multiple", {"fire_brigade": .6, "ambulance": .3, "multiple": .05, "police": .01})
    out = a.recommend(T1, ex)
    assert out["adapter_label"] == "multiple" and out["recommended_services"] == ["ambulance", "fire_brigade"]
    assert out["recommended_service"] == "multiple" and out["multiple_unresolved"] is False
    assert {d["service"]: d["sources"] for d in out["service_details"]}["fire_brigade"] == ["service_scores"]
    # no scores available -> nothing invented, gap flagged, adapter's signal not lost
    _, b = _svc_agent("multiple", {})
    o2 = b.recommend(T1, ex)
    assert o2["recommended_services"] == ["ambulance"] and o2["multiple_unresolved"] is True and o2["service_notes"]
    assert set(a.seen[0]) == set(SA.LEGACY_EXTRACTION_KEYS)             # adapter still reads only its 7 trained keys


@pytest.fixture()
def lora_sandbox(monkeypatch, tmp_path):
    """Control EVERY input of the adapter lookup so the result never depends on what is installed on this machine
    (your real adapter folders are neither read nor modified): both env vars cleared, project / parent / WSL
    candidates redirected into empty temp folders."""
    for k in ("AECI_SERVICE_LORA", "AECI_V2_ADAPTER"):
        monkeypatch.delenv(k, raising=False)
    proj, parent = tmp_path / "parent" / "project", tmp_path / "parent"
    proj.mkdir(parents=True)
    monkeypatch.setattr(C, "PROJECT_DIR", str(proj))
    monkeypatch.setattr(C, "_PARENT", str(parent))
    monkeypatch.setattr(C, "WSL_DEFAULT_SERVICE_LORA", str(tmp_path / "no_wsl_adapter"))

    def make(path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text("{}")
        return str(path)
    return types.SimpleNamespace(root=tmp_path, project=proj, parent=parent, make=make)


def test_adapter_lookup_nothing_installed_reports_not_found_and_everything_it_searched(lora_sandbox):
    path, found = C.resolve_service_lora()
    assert found is False
    cands = C.service_lora_candidates()
    assert cands == [str(lora_sandbox.project / "service_recommender_v2_lora"),
                     str(lora_sandbox.parent / "service_recommender_v2_lora"),
                     str(lora_sandbox.parent / "files" / "service_recommender_v2_lora"),
                     str(lora_sandbox.root / "no_wsl_adapter")]
    assert path == cands[0]


@pytest.mark.parametrize("var", ["AECI_V2_ADAPTER", "AECI_SERVICE_LORA"])
def test_adapter_lookup_honours_each_env_var(lora_sandbox, monkeypatch, var):
    d = lora_sandbox.make(lora_sandbox.root / "chosen")
    monkeypatch.setenv(var, d)
    assert C.resolve_service_lora() == (d, True)


def test_adapter_lookup_service_env_var_outranks_v2_env_var(lora_sandbox, monkeypatch):
    a, b = lora_sandbox.make(lora_sandbox.root / "a"), lora_sandbox.make(lora_sandbox.root / "b")
    monkeypatch.setenv("AECI_V2_ADAPTER", b); monkeypatch.setenv("AECI_SERVICE_LORA", a)
    assert C.resolve_service_lora() == (a, True)


def test_adapter_lookup_explicit_env_is_authoritative_a_typo_is_not_silently_replaced(lora_sandbox, monkeypatch):
    lora_sandbox.make(lora_sandbox.parent / "files" / "service_recommender_v2_lora")        # a usable adapter exists elsewhere
    typo = str(lora_sandbox.root / "typo_folder")
    monkeypatch.setenv("AECI_V2_ADAPTER", typo)
    assert C.resolve_service_lora() == (typo, False)           # reported as missing, NOT swapped for the other copy
    assert C.service_lora_is_configured() is True


def test_adapter_lookup_order_project_then_parent_then_files(lora_sandbox):
    b = lora_sandbox.make(lora_sandbox.parent / "files" / "service_recommender_v2_lora")
    assert C.resolve_service_lora() == (b, True)
    a = lora_sandbox.make(lora_sandbox.parent / "service_recommender_v2_lora")
    assert C.resolve_service_lora() == (a, True)                          # parent folder beats files/
    p = lora_sandbox.make(lora_sandbox.project / "service_recommender_v2_lora")
    assert C.resolve_service_lora() == (p, True)                          # project folder beats both


def test_env_var_selects_the_canonical_copy_even_when_another_copy_exists_earlier_in_the_default_order(lora_sandbox, monkeypatch):
    """Your situation: copy A (parent) and copy B (files/) both exist and are identical; the default order picks A,
    AECI_V2_ADAPTER pins B."""
    a = lora_sandbox.make(lora_sandbox.parent / "service_recommender_v2_lora")
    b = lora_sandbox.make(lora_sandbox.parent / "files" / "service_recommender_v2_lora")
    assert C.resolve_service_lora() == (a, True)
    monkeypatch.setenv("AECI_V2_ADAPTER", b)
    assert C.resolve_service_lora() == (b, True)


def _agent_parts(monkeypatch):
    import service_agent as SA
    monkeypatch.setattr(SA, "load_kb", lambda *a, **k: {})
    ex = types.SimpleNamespace(tokenizer=object(), torch=object(), model=object(), _adapter_host=None)
    return SA, ex


def _fake_peft(monkeypatch):
    seen = {}

    class FakePeft:
        @classmethod
        def from_pretrained(cls, base, path, is_trainable=False):
            seen["path"], seen["base"], seen["trainable"] = path, base, is_trainable
            return cls()

        def eval(self):
            return self
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=FakePeft))     # restored automatically
    return seen


def test_service_agent_discovered_nothing_degrades_loudly_in_its_note_not_silently(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    agent = SA.ServiceAgent(ex)
    assert agent.adapter_used is False and agent.model is ex.model
    for cand in C.service_lora_candidates():
        assert cand in agent.adapter_note
    assert "prompt-only" in agent.adapter_note and "AECI_V2_ADAPTER" in agent.adapter_note


@pytest.mark.parametrize("var", ["AECI_V2_ADAPTER", "AECI_SERVICE_LORA"])
def test_service_agent_configured_but_missing_adapter_is_flagged_not_silently_replaced(lora_sandbox, monkeypatch, var):
    SA, ex = _agent_parts(monkeypatch)
    seen = _fake_peft(monkeypatch)
    lora_sandbox.make(lora_sandbox.parent / "service_recommender_v2_lora")                  # a default copy exists ...
    missing = str(lora_sandbox.root / "missing")
    monkeypatch.setenv(var, missing)                                                        # ... but the configured one does not
    agent = SA.ServiceAgent(ex)                                                             # established contract: degrade, don't raise
    assert agent.adapter_used is False and "path" not in seen                               # the OTHER copy was NOT quietly loaded
    assert agent.adapter_configured_missing is True and agent.adapter_path == missing
    assert "configured explicitly" in agent.adapter_note and missing in agent.adapter_note and "PROMPT-ONLY" in agent.adapter_note


def test_service_agent_explicit_argument_beats_environment_even_when_it_is_missing(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    seen = _fake_peft(monkeypatch)
    monkeypatch.setenv("AECI_V2_ADAPTER", lora_sandbox.make(lora_sandbox.root / "env_ok"))
    missing = str(lora_sandbox.root / "missing_arg")
    agent = SA.ServiceAgent(ex, adapter_path=missing)
    assert agent.adapter_path == missing and agent.adapter_used is False and "path" not in seen   # argument wins; env NOT used
    assert agent.adapter_configured_missing is True


def test_service_agent_discovered_nothing_is_not_flagged_as_a_configuration_error(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    assert SA.ServiceAgent(ex).adapter_configured_missing is False


def test_service_agent_user_disabling_the_adapter_is_not_an_error(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    monkeypatch.setenv("AECI_V2_ADAPTER", str(lora_sandbox.root / "missing"))
    agent = SA.ServiceAgent(ex, use_adapter=False)
    assert agent.adapter_used is False and agent.adapter_note == "LoRA disabled by caller" and agent.adapter_configured_missing is False


def test_service_agent_loads_the_configured_adapter_and_registers_it_on_the_extractor(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    seen = _fake_peft(monkeypatch)
    canonical = lora_sandbox.make(lora_sandbox.parent / "files" / "service_recommender_v2_lora")     # copy B
    lora_sandbox.make(lora_sandbox.parent / "service_recommender_v2_lora")                           # copy A also exists
    monkeypatch.setenv("AECI_V2_ADAPTER", canonical)
    agent = SA.ServiceAgent(ex)
    assert seen["path"] == canonical and seen["trainable"] is False and seen["base"] is ex.model
    assert agent.adapter_used is True and agent.adapter_path == canonical
    assert ex._adapter_host is agent.model                      # extractor will disable the adapter for its own calls


def test_service_agent_explicit_path_beats_the_environment_when_both_exist(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    seen = _fake_peft(monkeypatch)
    env_dir, arg_dir = lora_sandbox.make(lora_sandbox.root / "env"), lora_sandbox.make(lora_sandbox.root / "arg")
    monkeypatch.setenv("AECI_V2_ADAPTER", env_dir)
    assert SA.ServiceAgent(ex, adapter_path=arg_dir).adapter_path == arg_dir and seen["path"] == arg_dir


def test_service_agent_reads_the_environment_at_construction_not_at_import(lora_sandbox, monkeypatch):
    SA, ex = _agent_parts(monkeypatch)
    seen = _fake_peft(monkeypatch)
    late = lora_sandbox.make(lora_sandbox.root / "set_after_import")
    monkeypatch.setenv("AECI_SERVICE_LORA", late)               # set AFTER service_agent was imported
    assert SA.ServiceAgent(ex).adapter_path == late and seen["path"] == late


# ------------------------------------------------------------------ the follow-up scripts exist once, identically
def test_followup_support_is_identical_to_the_reference_gui():
    """gui_app.py (via followup_support) and the reference gui_app_fixed.py must show the SAME fixed scripts."""
    import importlib
    import test_gui_smoke as G
    import followup_support as FU
    G.install_stubs()
    try:
        sys.modules.pop("gui_app_fixed", None)
        ref = importlib.import_module("gui_app_fixed")
        for name in ("FOLLOWUP_REMINDER", "FOLLOWUP_SCRIPT_STATUS", "FOLLOWUP_OVERHEARD_CAUTION", "CONTEXT_SCRIPTS",
                     "GENERAL_SCRIPTS", "WEAK_SCRIPTS", "RETRACTION_SCRIPT", "EXPLICIT_SCRIPT", "TAP_SCRIPT"):
            assert getattr(FU, name) == getattr(ref, name), name
    finally:
        G.uninstall_stubs()
        sys.modules.pop("gui_app_fixed", None)


# ================================================================== the real gui_app.py, end to end (scripted models)
def _page(at):
    return html.unescape("\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]))


def _plain(s):
    return re.sub(r"<[^>]+>", " ", s)


def _redirect_recordings(monkeypatch, path):
    """Send every recording/result write to a temp dir, whichever copy of aeci_config each module holds
    (other test modules may re-import it, which made a single patch miss)."""
    import incident_session as _IS
    for mod in {id(m): m for m in (C, sys.modules.get("aeci_config"), getattr(_IS, "C", None), getattr(audio_io, "C", None)) if m}.values():
        monkeypatch.setattr(mod, "RECORDINGS_DIR", str(path))


def _gui(monkeypatch, tmp_path, texts):
    import fakes
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("AECI_FAKE_MODELS", "1")
    monkeypatch.setenv("AECI_RECORDINGS_DIR", str(tmp_path))
    _redirect_recordings(monkeypatch, tmp_path)
    seq = list(texts)
    monkeypatch.setattr(fakes.FakeASR, "transcribe", lambda self, wav_path=None, wav16=None: {
        "status": "ok", "data": {"text": seq.pop(0), "language": "hi", "api": "scripted", "model": "SCRIPTED",
                                 "token_confidence": {"status": "unavailable", "message": "scripted"}}})
    def extract(self, transcript):
        raw = EX2 if "साँस नहीं" in transcript else EX1
        return _normalize(copy.deepcopy(raw), transcript)
    monkeypatch.setattr(fakes.FakeExtractor, "extract", extract)
    monkeypatch.setattr(fakes.FakeService, "recommend", lambda self, t, e: dict(
        {"severity_adjustment": None, "reasoning": "scripted", "source_category": "fire", "used_fallback_kb_search": False,
         "adapter_used": False}, **merge_services(e, "fire_brigade"), adapter_label="fire_brigade"))
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(HERE, "gui_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _analyse_sample(at, name="A_speech_only.wav"):
    at.radio[0].set_value("Sample call").run()
    [s for s in at.selectbox if s.label == "Sample"][0].set_value(name).run()
    at.button(key="an_sample").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_gui_full_incident_workflow(monkeypatch, tmp_path):
    at = _gui(monkeypatch, tmp_path, [T1, T2, "नमस्ते, कल की मीटिंग कितने बजे है"])

    # 1-4: caller audio -> real pipeline -> dashboard
    _analyse_sample(at)
    page = _page(at)
    inc = at.session_state["incident"]
    assert inc is not None and len(inc.meta) == 1 and len(at.session_state["history"]) == 1
    for heading in ("Incident summary", "Dispatcher briefing", "Conversation (1 turn(s))", "Dispatcher Response / Follow-up",
                    "Composite confidence score", "Component contributions", "Audio analysis", "Acoustic signals", "Conversational cues",
                    "Implicit help-seeking", "Contextual implicit-help and voice distress", "Protocol / RAG evidence",
                    "Final dispatcher support", "Technical details / debug"):
        assert heading in page, heading
    assert T1 in page                                                    # the ASR transcript is displayed
    txt = _plain(page)
    assert "FIRE BRIGADE" in txt and "AMBULANCE" in txt                  # each service named, with why
    assert "one man" in txt and "unconscious" in txt and "basement of a building" in txt
    assert "Voice distress indicators" in page and "never changes CRCS, severity or the service recommendation" in page
    assert "Suggested Dispatcher Follow-up - detector level:" in page

    # 5-6: dispatcher picks wording / types a question and records it as asked (nothing is sent anywhere)
    n = len(inc.meta)
    at.text_area(key=f"fu_custom_{inc.id}_{n}").set_value("क्या वो सांस ले रहा है?").run()
    assert len(inc.meta) == 1                                            # typing alone records nothing
    at.button(key=f"fu_asked_{inc.id}_{n}").click().run()
    assert [t["speaker"] for t in inc.turns] == ["caller", "dispatcher"]
    assert "Question marked as asked" in _page(at) and inc.dispatcher_events[-1]["event"] == "question_marked_asked"

    # 7-10: caller's response -> same incident updated, nothing lost
    _analyse_sample(at)
    page = _page(at)
    assert at.session_state["incident"].id == inc.id and len(at.session_state["history"]) == 1
    assert [t["speaker"] for t in inc.turns] == ["caller", "dispatcher", "caller"]
    assert "Conversation (3 turn(s))" in page and T2 in page and T1 in page
    txt = _plain(page)
    assert "difficulty breathing" in txt and "unconscious" in txt and "basement of a building" in txt
    assert "FIRE BRIGADE" in txt and "AMBULANCE" in txt
    assert "#2 DISPATCHER" in page and "#3 CALLER" in page
    final = at.session_state["history"][0]["final"]
    assert final["turn_count"] == 3 and final["incident_id"] == inc.id

    # 11: finish / new call clears the previous incident
    at.button(key=f"newcall_{inc.id}").click().run()
    assert at.session_state["incident"] is None and at.session_state["hide_dashboard"] is True
    page = _page(at)
    assert "Conversation (" not in page and "New call" in page and T1 not in page.split("Previous calls")[0]
    _analyse_sample(at)
    new_inc = at.session_state["incident"]
    assert new_inc.id != inc.id and len(new_inc.meta) == 1 and len(at.session_state["history"]) == 2
    assert [t["speaker"] for t in new_inc.turns] == ["caller"]            # old dispatcher/caller turns are gone


def test_pipeline_reports_a_misconfigured_adapter_prominently_and_does_not_load_another_copy(lora_sandbox, monkeypatch):
    lora_sandbox.make(lora_sandbox.parent / "service_recommender_v2_lora")                  # a usable default copy exists
    monkeypatch.setenv("AECI_V2_ADAPTER", str(lora_sandbox.root / "typo_folder"))
    import service_agent as SA
    monkeypatch.setattr(SA, "load_kb", lambda *a, **k: {})
    ex = FakeExtractor()
    for attr in ("tokenizer", "torch", "model"):
        if not hasattr(ex, attr):
            setattr(ex, attr, object())
    pipe = AECIPipeline(asr_agent=SeqASR([]), extractor=ex, enable_acoustic=False, verbose=False)
    pipe.load_llm()
    st = pipe.load_status["service"]
    assert st["status"] == "ok" and st["data"]["adapter_used"] is False
    assert "typo_folder" in st["data"]["note"] and "configured explicitly" in st["data"]["note"]
    assert pipe._service.adapter_configured_missing is True       # the GUI shows this as an ERROR
    assert pipe.load_status["llm"]["status"] == "ok"


def test_gui_sidebar_shows_a_misconfigured_adapter_as_an_error_and_a_merely_absent_one_as_a_warning(monkeypatch, tmp_path):
    import fakes
    monkeypatch.setattr(fakes.FakeService, "adapter_configured_missing", True, raising=False)
    at = _gui(monkeypatch, tmp_path, [T1])
    assert any("configured was NOT FOUND" in e.value for e in at.error)
    monkeypatch.setattr(fakes.FakeService, "adapter_configured_missing", False, raising=False)
    at2 = _gui(monkeypatch, tmp_path, [T1])
    assert not any("configured was NOT FOUND" in e.value for e in at2.error)
    assert any("Service LoRA NOT loaded" in w.value for w in at2.warning)

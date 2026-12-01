"""Regression tests: victim extraction + multiple service recommendations.

WHAT IS REAL AND WHAT IS MOCKED (read before trusting a green run):
  REAL code under test : EmergencyExtractor.extract() parsing + transcript grounding (emergency_processor),
                         service_merge, ServiceAgent.recommend()/__init__ adapter wiring (service_agent_enhanced),
                         fusion_agent.fuse(), and the real Streamlit GUI (gui_app_fixed.py) via AppTest.
  MOCKED               : the LLM text generation. The Qwen2.5 extractor, the V2 LoRA service label and its scores are
                         SCRIPTED per scenario (what a correct model would say). These tests therefore prove the
                         deterministic code around the model; they say NOTHING about how well the real model
                         extracts. Real-model behaviour: tests/run_victim_service_real_check.py (needs your GPU).
"""
import contextlib, html, json, os, re, sys, types
import pytest
pytest.importorskip("streamlit")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from test_gui_smoke import process, wav  # noqa: F401,E402   (reuse the AppTest helpers/fixture)
from stubbing import stub_module, restore_modules, drop_stub, forget_import  # noqa: E402

# ----------------------------------------------------------------------------- scenarios (scripted model output)
T_BLAST = ("हैलो एक बिल्डिंग के बेसमेंट में एक loud blast हुआ और glass टूटने की आवाज भी आई थी और बहुत सरा smoke आ रहा है "
           "एक आदमी बेहोश पड़ा है और नीचे पसा हुआ है और साँस लेने में दिक्कत हो रही है मुझे मदद चाहिए")
T_FIRE_ONLY = "ghar mein aag lag gayi hai jaldi fire brigade bhejo"
T_MEDICAL = "मेरे पिताजी को सीने में दर्द हो रहा है और वो बेहोश हो गए हैं जल्दी ambulance भेजिए"
T_FIRE_MEDICAL = "गोदाम में आग लगी है एक औरत बेहोश है और उसे सांस लेने में तकलीफ है"
T_NORMAL = "hello कल की meeting कितने बजे है"


def person(desc, ev, conds, trapped=None, is_caller=False, caller_ev=None):
    return {"description": desc, "evidence": ev, "is_caller": is_caller, "caller_evidence": caller_ev,
            "conditions": [{"condition": c, "evidence": e} for c, e in conds], "possibly_trapped": trapped}


def svc(name, reason, ev):
    return {"service": name, "reason": reason, "evidence": ev}


SCENARIOS = {
    "blast": dict(transcript=T_BLAST, adapter="fire_brigade",     # the real run: V2 adapter answered a single label
        model={"emergency_type": "fire", "severity": "critical", "required_service": "multiple",
               "location": "basement of a building", "injuries": "one man: unconscious; difficulty breathing",
               "people_involved": "one man",
               "additional_information": "Loud blast, sound of glass breaking, heavy smoke.",
               "affected_people": [person("one man", "एक आदमी", [("unconscious", "बेहोश पड़ा है"),
                                                                ("difficulty breathing", "साँस लेने में दिक्कत हो रही है")],
                                          trapped={"evidence": "नीचे पसा हुआ है"})],
               "required_services": [svc("fire_brigade", "blast and smoke", "smoke आ रहा है"),
                                    svc("ambulance", "unconscious person with breathing difficulty", "बेहोश पड़ा है")]}),
    "fire_only": dict(transcript=T_FIRE_ONLY, adapter="fire_brigade",
        model={"emergency_type": "fire", "severity": "high", "required_service": "fire_brigade", "location": "house",
               "injuries": None, "people_involved": None, "additional_information": "Fire at a house.",
               "affected_people": [], "required_services": [svc("fire_brigade", "fire", "aag lag gayi hai")]}),
    "medical_only": dict(transcript=T_MEDICAL, adapter="ambulance",
        model={"emergency_type": "medical_emergency", "severity": "critical", "required_service": "ambulance",
               "location": None, "injuries": "x", "people_involved": "x", "additional_information": None,
               "affected_people": [person("caller's father", "मेरे पिताजी", [("chest pain", "सीने में दर्द हो रहा है"),
                                                                           ("unconscious", "बेहोश हो गए हैं")])],
               "required_services": [svc("ambulance", "chest pain and unconscious", "बेहोश हो गए हैं")]}),
    "fire_medical": dict(transcript=T_FIRE_MEDICAL, adapter="fire_brigade",
        model={"emergency_type": "fire", "severity": "critical", "required_service": "multiple",
               "location": "godown", "injuries": None, "people_involved": None,
               "additional_information": "Fire in a godown.",
               "affected_people": [person("one woman", "एक औरत", [("unconscious", "बेहोश है"),
                                                                 ("difficulty breathing", "सांस लेने में तकलीफ है")])],
               "required_services": [svc("fire_brigade", "fire", "आग लगी है"),
                                     svc("ambulance", "unconscious woman", "बेहोश है")]}),
    "normal": dict(transcript=T_NORMAL, adapter="unknown",
        model={"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown", "location": None,
               "injuries": None, "people_involved": None, "additional_information": None,
               "affected_people": [], "required_services": []}),
}


# ----------------------------------------------------------------------------- module stubs (only if not installed)
_STUBBED = []


def _ensure(name, **attrs):
    try:
        __import__(name)
    except ImportError:
        stub_module(name, **attrs); _STUBBED.append(name)


def _install_import_stubs():
    _ensure("torch", cuda=types.SimpleNamespace(is_available=lambda: False), bfloat16=None, float32=None,
            no_grad=None, Tensor=type("Tensor", (), {}), __version__="0.0")
    _ensure("torch.nn"); _ensure("torch.nn.functional")
    _ensure("peft", PeftModel=type("PeftModel", (), {}))


@pytest.fixture(scope="module", autouse=True)
def _cleanup_stubs():
    yield
    restore_modules(_STUBBED)                 # put back the real modules; never destroy them
    _STUBBED.clear()
    forget_import("gui_app_fixed")
    drop_stub("service_agent_enhanced")


def load_modules():
    _install_import_stubs()
    drop_stub("service_agent_enhanced")       # only removes a test STUB (e.g. from the GUI smoke test), not the real module
    import emergency_processor, service_agent_enhanced, service_merge, fusion_agent  # noqa: F401
    return emergency_processor, service_agent_enhanced, service_merge, fusion_agent


# ----------------------------------------------------------------------------- scripted extractor / service agent
def scripted_extractor(EP, raw_by_transcript):
    ex = EP.EmergencyExtractor.__new__(EP.EmergencyExtractor)      # skip the HF model load
    ex._adapter_host = None

    def gen(messages, max_new_tokens=300):
        user = messages[-1]["content"]
        for t, raw in raw_by_transcript.items():
            if f'"{t}"' in user:
                return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        raise AssertionError("unscripted transcript: " + user[:80])
    ex.generate_chat = gen
    return ex


def scripted_service(SA, extractor, adapter_by_transcript, scores=None):
    from rag_retriever import load_kb
    agent = SA.ServiceAgent.__new__(SA.ServiceAgent)
    agent.extractor, agent.kb, agent.adapter_path, agent.model = extractor, load_kb(), "scripted", types.SimpleNamespace()
    agent.seen_prompt_extractions = []

    def gen(transcript, extraction, protocol_text):
        agent.seen_prompt_extractions.append(extraction)
        return json.dumps({"recommended_service": adapter_by_transcript[transcript],
                           "severity_adjustment": None, "reasoning": "scripted"})
    agent._generate = gen
    agent._score_candidates = lambda *a, **k: dict(scores or {"ambulance": .1, "police": .02, "fire_brigade": .8,
                                                              "rescue": .03, "multiple": .04, "unknown": .01})
    return agent


def run_pipeline(name):
    EP, SA, SM, FA = load_modules()
    sc = SCENARIOS[name]
    ex = scripted_extractor(EP, {sc["transcript"]: sc["model"]})
    agent = scripted_service(SA, ex, {sc["transcript"]: sc["adapter"]})
    extraction = ex.extract(sc["transcript"])
    rec = agent.recommend(sc["transcript"], extraction)
    final = FA.fuse(sc["transcript"], extraction, rec)
    return extraction, rec, final, agent


# ============================================================================ 1. extraction (structured output)
def test_exact_transcript_victim_is_one_man_not_the_caller():
    ex, rec, final, _ = run_pipeline("blast")
    assert ex["people_involved"] == "one man" and "caller" not in ex["people_involved"].lower()
    p, = ex["affected_people"]
    assert p["description"] == "one man" and p["is_caller"] is False and p["evidence_verified"] is True
    assert [c["condition"] for c in p["conditions"]] == ["unconscious", "difficulty breathing"]   # separate, same person
    assert all(c["evidence_verified"] is True for c in p["conditions"])
    assert ex["injuries"] == "one man: unconscious; difficulty breathing"
    assert p["possibly_trapped"] == {"evidence": "नीचे पसा हुआ है", "evidence_verified": True}
    assert "Possible entrapment" in ex["additional_information"]


def test_exact_transcript_hazards_and_location_preserved():
    ex, *_ = run_pipeline("blast")
    assert ex["location"] == "basement of a building"
    info = ex["additional_information"].lower()
    assert "blast" in info and "glass" in info and "smoke" in info
    assert ex["emergency_type"] == "fire"


def test_bad_legacy_strings_from_the_model_are_replaced_by_grounded_structure():
    """The reported bug output ('caller' / 'one person is injured') must not survive when structure is given."""
    EP, *_ = load_modules()
    bad = dict(SCENARIOS["blast"]["model"], people_involved="caller", injuries="one person is injured")
    out = EP._normalize(bad, T_BLAST)
    assert out["people_involved"] == "one man" and out["injuries"] != "one person is injured"


def test_no_invented_victims_injuries_or_entrapment():
    EP, *_ = load_modules()
    m = dict(SCENARIOS["blast"]["model"])
    m["affected_people"] = [
        person("one man", "एक आदमी", [("unconscious", "बेहोश पड़ा है"), ("bleeding heavily", "खून बह रहा है")],
               trapped={"evidence": "दबा हुआ है"}),
        person("a child", "एक बच्चा", [("burned", "जल गया")]),
    ]
    out = EP._normalize(m, T_BLAST)
    man, child = out["affected_people"]
    assert child["evidence_verified"] is False                                   # invented person: flagged
    assert [c["evidence_verified"] for c in man["conditions"]] == [True, False]  # invented injury: flagged
    assert man["possibly_trapped"]["evidence_verified"] is False                 # unsupported entrapment: flagged
    assert out["people_involved"] == "one man" and "child" not in out["people_involved"]
    assert out["injuries"] == "one man: unconscious" and "bleeding" not in out["injuries"]
    assert "entrapment" not in (out["additional_information"] or "").lower()     # never asserted as fact


def test_caller_is_victim_only_when_caller_words_are_verified():
    EP, *_ = load_modules()
    t = "मैं railway station पर हूँ मुझे चोट लगी है"
    base = {"emergency_type": "accident", "severity": "high", "required_service": "ambulance", "location": None,
            "injuries": None, "people_involved": "caller", "additional_information": None, "required_services": []}
    ok = EP._normalize(dict(base, affected_people=[person("the caller", "मुझे चोट लगी है", [("injured", "चोट लगी है")],
                                                         is_caller=True, caller_ev="मुझे चोट लगी है")]), t)
    assert ok["affected_people"][0]["is_caller"] is True and ok["people_involved"] == "the caller"
    claimed = EP._normalize(dict(base, affected_people=[person("one man", "one man", [], is_caller=True,
                                                              caller_ev="I am hurt")]), t)
    assert claimed["affected_people"][0]["is_caller"] is None                    # unverified claim -> unknown, not caller
    assert "(the caller)" not in (claimed["people_involved"] or "")


def test_old_style_model_output_keeps_the_original_schema():
    EP, *_ = load_modules()
    out = EP._normalize({"emergency_type": "fire", "severity": "high", "required_service": "fire_brigade",
                         "location": "x", "people_involved": "family"}, "x")
    assert set(out) == set(EP.REQUIRED_FIELDS)


def test_extraction_prompt_demands_reporter_victim_split_and_evidence():
    EP, *_ = load_modules()
    p = EP.SYSTEM_PROMPT
    assert "SEPARATE people" in p and "affected_people" in p and "required_services" in p and "evidence" in p
    assert "{{" not in p and "}}" not in p                                        # f-string braces rendered correctly
    assert T_BLAST not in p                                                       # exact test transcript is not baked in


# ============================================================================ 2. services (structured output)
def test_exact_transcript_recommends_both_services_not_just_the_adapter_label():
    ex, rec, final, _ = run_pipeline("blast")
    assert rec["adapter_label"] == "fire_brigade"                                  # what the adapter said on its own
    assert rec["recommended_services"] == ["fire_brigade", "ambulance"]
    assert rec["recommended_service"] == "multiple"                                # compat string, with names alongside
    by = {d["service"]: d for d in rec["service_details"]}
    assert by["fire_brigade"]["sources"] == ["service_adapter", "extractor"]
    assert by["ambulance"]["sources"] == ["extractor"] and by["ambulance"]["evidence_verified"] is True
    assert final["recommended_service"] == "multiple" and final["agent_agreement"] is True


def test_fire_without_victim_is_fire_brigade_only():
    ex, rec, final, _ = run_pipeline("fire_only")
    assert ex["affected_people"] == [] and ex["people_involved"] is None and ex["injuries"] is None
    assert rec["recommended_services"] == ["fire_brigade"] and rec["recommended_service"] == "fire_brigade"
    assert final["recommended_service"] == "fire_brigade"


def test_medical_without_fire_is_ambulance_only():
    ex, rec, final, _ = run_pipeline("medical_only")
    assert ex["injuries"] == "caller's father: chest pain; unconscious"
    assert rec["recommended_services"] == ["ambulance"] and final["recommended_service"] == "ambulance"


def test_fire_with_unconscious_person_breathing_difficulty_is_both():
    ex, rec, final, _ = run_pipeline("fire_medical")
    assert ex["injuries"] == "one woman: unconscious; difficulty breathing"
    assert rec["recommended_services"] == ["fire_brigade", "ambulance"] and final["recommended_service"] == "multiple"


def test_normal_conversation_produces_no_emergency_recommendation():
    ex, rec, final, _ = run_pipeline("normal")
    assert ex["emergency_type"] == "unknown" and ex["affected_people"] == [] and ex["required_services"] == []
    assert rec["recommended_services"] == [] and rec["recommended_service"] == "unknown"
    assert final["recommended_service"] == "unknown" and final["people_involved"] is None


def test_adapter_prompt_stays_in_distribution_with_the_original_seven_keys():
    EP, SA, *_ = load_modules()
    *_, agent = run_pipeline("blast")
    assert set(agent.seen_prompt_extractions[0]) == set(SA.LEGACY_EXTRACTION_KEYS)


def test_merge_edge_cases():
    *_, SM, _ = load_modules()
    m = SM.merge_services
    assert m({"required_service": "unknown"}, "multiple", {"fire_brigade": .5, "ambulance": .3, "police": .01}) \
        ["recommended_services"] == ["fire_brigade", "ambulance"]                 # inferred from V2 scores, labelled
    assert m({}, "multiple", {})["recommended_service"] == "multiple" and m({}, "multiple", {})["recommended_services"] == []
    assert m({"required_service": "ambulance"}, "unknown")["recommended_services"] == ["ambulance"]   # old extractor
    assert m({"required_services": [{"service": "Fire Brigade"}, {"service": "bogus"}]}, "unknown") \
        ["recommended_services"] == ["fire_brigade"]
    assert m({}, "police")["service_details"][0]["sources"] == ["service_adapter"]


def test_fusion_logic_unchanged_for_single_and_conflicting_services():
    *_, FA = load_modules()
    f = lambda e, s: FA.fuse("t", {"required_service": e, "severity": "high"}, {"recommended_service": s})
    assert f("fire_brigade", "fire_brigade")["recommended_service"] == "fire_brigade"
    assert f("unknown", "ambulance")["recommended_service"] == "ambulance"
    c = f("police", "ambulance")
    assert c["recommended_service"] == "multiple" and c["agent_agreement"] is False


# ============================================================================ 3. adapter loading
class FakePeft:
    """Stands in for peft.PeftModel: records that LoRA was injected and lets the extractor disable it."""
    entered = 0

    def __init__(self, path):
        self.peft_config = {"default": types.SimpleNamespace(base_model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct", r=16)}
        self.active_adapter, self.path = "default", path

    @classmethod
    def from_pretrained(cls, base, path, is_trainable=False):
        cls.last = (base, path, is_trainable)
        return cls(path)

    def eval(self):
        return self

    @contextlib.contextmanager
    def disable_adapter(self):
        FakePeft.entered += 1
        yield


def _adapter_dir(tmp_path, name="lora"):
    d = tmp_path / name; d.mkdir(); (d / "adapter_config.json").write_text("{}"); return str(d)


def _agent(monkeypatch, **kw):
    EP, SA, *_ = load_modules()
    monkeypatch.setattr(SA, "PeftModel", FakePeft)
    monkeypatch.setattr(SA, "load_kb", lambda *a, **k: {})
    ex = EP.EmergencyExtractor.__new__(EP.EmergencyExtractor)
    ex.model, ex.tokenizer, ex.torch, ex._adapter_host = object(), object(), object(), None
    return ex, SA.ServiceAgent(ex, **kw)


def test_configured_adapter_is_the_one_loaded_and_reported(monkeypatch, tmp_path):
    d = _adapter_dir(tmp_path)
    monkeypatch.setenv("AECI_V2_ADAPTER", d)
    ex, agent = _agent(monkeypatch)
    assert FakePeft.last[1] == d and FakePeft.last[2] is False and agent.adapter_path == d
    assert agent.adapter_used is True and agent.adapter_info["adapters"] == ["default"]
    assert agent.adapter_info["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct" and agent.adapter_info["rank"] == 16


def test_explicit_adapter_path_beats_environment(monkeypatch, tmp_path):
    env_dir, explicit = _adapter_dir(tmp_path, "env"), _adapter_dir(tmp_path, "explicit")
    monkeypatch.setenv("AECI_V2_ADAPTER", env_dir)
    _, agent = _agent(monkeypatch, adapter_path=explicit)
    assert agent.adapter_path == explicit


def test_missing_adapter_fails_loudly_instead_of_silently_running_without_it(monkeypatch, tmp_path):
    monkeypatch.setenv("AECI_V2_ADAPTER", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="AECI_V2_ADAPTER"):
        _agent(monkeypatch)


def test_extractor_is_told_to_disable_the_service_adapter(monkeypatch, tmp_path):
    """Regression for the in-place LoRA leak: ServiceAgent must register the PeftModel on the extractor."""
    monkeypatch.setenv("AECI_V2_ADAPTER", _adapter_dir(tmp_path))
    ex, agent = _agent(monkeypatch)
    assert ex._adapter_host is agent.model
    before = FakePeft.entered
    with ex.base_model_context():
        pass
    assert FakePeft.entered == before + 1


def test_recommend_reports_adapter_used(monkeypatch, tmp_path):
    *_, final, agent = run_pipeline("blast")[0:1] + run_pipeline("blast")[2:]
    assert final["service_adapter_used"] is True


# ============================================================================ 4. real GUI (AppTest) with scripted LLM
TRANSCRIPT = {"text": ""}


def _install_gui_stubs():
    _install_import_stubs()

    class Asr:
        @staticmethod
        def from_pretrained(*a, **k):
            return types.SimpleNamespace(transcribe=lambda audio, language=None: [types.SimpleNamespace(text=TRANSCRIPT["text"])])
    for n, attrs in (("qwen_asr", {"Qwen3ASRModel": Asr}),
                     ("acoustic_agent", {"AcousticAgent": type("Ac", (), {
                         "__init__": lambda self, device="cpu": None,
                         "analyze": lambda self, p: {"events": {"detected_events": [{"label": "Speech", "score": .9}]}}})})):
        stub_module(n, **attrs); _STUBBED.append(n)


def run_gui(monkeypatch, tmp_path, scenario):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    _install_gui_stubs()
    EP, SA, *_ = load_modules()
    sc = SCENARIOS[scenario]
    TRANSCRIPT["text"] = sc["transcript"]
    monkeypatch.setenv("AECI_V2_ADAPTER", _adapter_dir(tmp_path, f"lora_{scenario}"))

    def ext_init(self, *a, **k):
        self.model, self.tokenizer, self.torch, self._adapter_host, self.device = \
            types.SimpleNamespace(device="cpu"), object(), sys.modules["torch"], None, "cpu"

    def ext_gen(self, messages, max_new_tokens=300):
        assert f'"{sc["transcript"]}"' in messages[-1]["content"]
        return json.dumps(sc["model"], ensure_ascii=False)

    def svc_init(self, extractor, kb_dir=None, adapter_path=None):
        from rag_retriever import load_kb
        self.extractor, self.kb, self.model = extractor, load_kb(), types.SimpleNamespace()
        self.adapter_path, self.adapter_used = os.environ["AECI_V2_ADAPTER"], True

    monkeypatch.setattr(EP.EmergencyExtractor, "__init__", ext_init)
    monkeypatch.setattr(EP.EmergencyExtractor, "generate_chat", ext_gen)
    monkeypatch.setattr(SA.ServiceAgent, "__init__", svc_init)
    monkeypatch.setattr(SA.ServiceAgent, "_generate", lambda self, t, e, p: json.dumps(
        {"recommended_service": sc["adapter"], "severity_adjustment": None, "reasoning": "scripted"}))
    monkeypatch.setattr(SA.ServiceAgent, "_score_candidates", lambda self, *a, **k: {
        "ambulance": .1, "police": .02, "fire_brigade": .8, "rescue": .03, "multiple": .04, "unknown": .01})
    sys.modules.pop("gui_app_fixed", None)
    st.cache_resource.clear()
    at = AppTest.from_file(os.path.join(HERE, "gui_app_fixed.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def page(at):
    return html.unescape("\n".join([m.value for m in at.markdown] + [c.value for c in at.caption]))


def plain(s):
    return re.sub(r"<[^>]+>", "", s)


def boxes(at):
    return [m.value for m in at.markdown if m.value.lstrip().startswith("<div") and "background: var(--red-bg)" in m.value]


def row(at, label):
    r = [plain(html.unescape(m.value)) for m in at.markdown if f">{label}<" in m.value and "justify-content: space-between" in m.value]
    assert r, f"row {label!r} not rendered"
    return r[0]


def test_gui_exact_transcript(monkeypatch, tmp_path, wav):
    at = process(run_gui(monkeypatch, tmp_path, "blast"), wav)
    final = at.session_state["history"][0]["final"]
    assert final["recommended_service"] == "multiple" and final["recommended_services"] == ["fire_brigade", "ambulance"]
    b = boxes(at)
    assert len(b) == 2 and "🚒 FIRE_BRIGADE" in b[0] and "🚑 AMBULANCE" in b[1]          # each service shown separately
    assert "MULTIPLE" not in " ".join(b)
    assert row(at, "People Involved").endswith("one man") and "caller" not in row(at, "People Involved").lower()
    assert row(at, "Injuries").endswith("one man: unconscious; difficulty breathing")
    assert "basement" in row(at, "Location")
    t = page(at)
    assert "• unconscious" in t and "• difficulty breathing" in t                # separate condition lines
    assert 'possibly trapped – "नीचे पसा हुआ है"' in t
    assert "blast" in t.lower() and "glass" in t.lower() and "smoke" in t.lower()          # hazards kept (additional info)
    assert "service_adapter, extractor" in t and "extractor | unconscious person" in t     # provenance of each service
    # features that must be preserved
    assert any("IMPLICIT HELP" in m.value for m in at.markdown)
    assert "SUGGESTED DISPATCHER FOLLOW-UP" in t
    assert at.session_state["conversation"][-1]["speaker"] == "caller"


def test_gui_fire_only_has_no_victim_and_no_ambulance(monkeypatch, tmp_path, wav):
    at = process(run_gui(monkeypatch, tmp_path, "fire_only"), wav)
    b = boxes(at)
    assert len(b) == 1 and "🚒 FIRE_BRIGADE" in b[0]
    assert row(at, "People Involved").endswith("Not reported") and row(at, "Injuries").endswith("Not reported")
    assert not any("AMBULANCE" in x for x in b)


def test_gui_medical_only_has_no_fire_brigade(monkeypatch, tmp_path, wav):
    at = process(run_gui(monkeypatch, tmp_path, "medical_only"), wav)
    b = boxes(at)
    assert len(b) == 1 and "🚑 AMBULANCE" in b[0] and not any("FIRE" in x for x in b)
    assert "chest pain" in row(at, "Injuries") and "unconscious" in row(at, "Injuries")


def test_gui_fire_with_unconscious_person_shows_both_services(monkeypatch, tmp_path, wav):
    at = process(run_gui(monkeypatch, tmp_path, "fire_medical"), wav)
    b = boxes(at)
    assert len(b) == 2 and "FIRE_BRIGADE" in b[0] and "AMBULANCE" in b[1]
    assert row(at, "People Involved").endswith("one woman")
    assert "• unconscious" in page(at) and "• difficulty breathing" in page(at)


def test_gui_normal_conversation_shows_no_emergency_service(monkeypatch, tmp_path, wav):
    at = process(run_gui(monkeypatch, tmp_path, "normal"), wav)
    assert boxes(at) == [] and "No emergency service recommended." in page(at)
    final = at.session_state["history"][0]["final"]
    assert final["recommended_service"] == "unknown" and final["recommended_services"] == []
    assert row(at, "People Involved").endswith("Not reported")

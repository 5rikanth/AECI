"""Smoke test of the REAL gui_app_fixed.py via streamlit.testing AppTest, with stub backends
(no GPU / models / mic here). Verifies wiring + graceful degradation, NOT model quality."""
import os, sys, types
import numpy as np
import pytest
pytest.importorskip("streamlit")
import soundfile as sf
from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
from stubbing import stub_module, restore_modules   # noqa: E402
TRANSCRIPT = {"text": "I want a pizza."}


STUBBED = []


@pytest.fixture(autouse=True, scope="module")
def _remove_stubs_after_module():
    yield
    uninstall_stubs()


def uninstall_stubs():
    """Restore the ORIGINAL modules (real torch etc.); never leave fakes behind and never destroy real modules."""
    restore_modules(STUBBED)
    STUBBED.clear()


def _stub(name, **attrs):
    STUBBED.append(name)
    return stub_module(name, **attrs)


def install_stubs():
    cuda = types.SimpleNamespace(is_available=lambda: False)
    torch = _stub("torch", cuda=cuda, bfloat16=None, float32=None, no_grad=None,
                  Tensor=type("Tensor", (), {}), __version__="0.0")
    class Asr:
        @staticmethod
        def from_pretrained(*a, **k):
            return types.SimpleNamespace(transcribe=lambda audio, language=None: [types.SimpleNamespace(text=TRANSCRIPT["text"])])
    _stub("qwen_asr", Qwen3ASRModel=Asr)
    class Ext:
        def __init__(self, name):
            self.model, self.tokenizer, self.torch = types.SimpleNamespace(device="cpu"), object(), torch
        def extract(self, t):
            return {"emergency_type": "unknown_other", "severity": "unknown", "required_service": "unknown",
                    "location": None, "injuries": None, "people_involved": None, "additional_information": None}
    _stub("emergency_processor", EmergencyExtractor=Ext, print_env_info=lambda: None)
    class Svc:
        def __init__(self, ex): self.model = object()
        def recommend(self, t, e):
            return {"recommended_service": "unknown", "service_scores": {"unknown": 1.0}, "source_category": "unknown_other"}
    _stub("service_agent_enhanced", ServiceAgent=Svc)
    _stub("fusion_agent", fuse=lambda t, e, s, acoustic=None: {
        "transcription": t, "emergency_type": e["emergency_type"], "severity": "unknown", "location": None,
        "people_involved": None, "injuries": None, "recommended_service": s["recommended_service"],
        "agent_agreement": True, "kb_source_category": "unknown_other", "acoustic_analysis": acoustic})
    class Ac:
        def __init__(self, device="cpu"): pass
        def analyze(self, p): return {"events": {"detected_events": [{"label": "Speech", "score": 0.9}]}}
    _stub("acoustic_agent", AcousticAgent=Ac)
    _stub("rag_retriever", load_kb=lambda *a: {}, get_context=lambda *a: ("x", "", False))


@pytest.fixture()
def wav(tmp_path):
    p = tmp_path / "in.wav"
    sf.write(p, (0.1 * np.sin(np.arange(32000) / 20)).astype(np.float32), 16000)
    return str(p)


def run_app():
    install_stubs()
    import tempfile, json
    d = tempfile.mkdtemp(); json.dump({}, open(os.path.join(d, "adapter_config.json"), "w"))
    os.environ["AECI_V2_ADAPTER"] = d   # GUI pre-flight only checks that adapter_config.json exists
    at = AppTest.from_file(os.path.join(HERE, "gui_app_fixed.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def process(at, wav, question=None):
    if question:
        n = at.session_state["dq_nonce"]
        at.selectbox(key=f"dq_preset_{n}").select(question)
    at.session_state["pending_wav"], at.session_state["processing"] = wav, True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_boots_and_shows_context_panel():
    at = run_app()
    assert any("CALL CONTEXT" in m.value for m in at.markdown)


def test_pizza_after_safety_question_end_to_end(wav):
    TRANSCRIPT["text"] = "I want a pizza."
    at = process(run_app(), wav, "Are you safe?")
    final = at.session_state["history"][0]["final"]
    ih = final["implicit_help"]
    assert ih["status"] == "ok" and ih["level"] in ("weak", "moderate") and ih["contextual"]
    assert ih["stage2"]["status"] in ("failed", "skipped")          # stub tokenizer -> Stage 2 fails, non-fatal
    assert final["ser_evidence"]["status"] == "unavailable"          # no QnAce files here -> degrades, no crash
    assert any("IMPLICIT HELP" in m.value for m in at.markdown) and any("VOICE EMOTION" in m.value for m in at.markdown)
    assert at.session_state["conversation"][0]["speaker"] == "dispatcher"


def test_pizza_alone_is_none(wav):
    TRANSCRIPT["text"] = "I want a pizza."
    at = process(run_app(), wav)
    assert at.session_state["history"][0]["final"]["implicit_help"]["level"] == "none"


def test_covert_phrase_strong_and_context_persists_across_turns(wav):
    TRANSCRIPT["text"] = "Main abhi freely nahi bol sakta, bas normal baat karo."
    at = process(run_app(), wav, "Is someone there with you?")
    assert at.session_state["history"][0]["final"]["implicit_help"]["level"] == "strong"
    TRANSCRIPT["text"] = "I just need a taxi."
    at = process(at, wav, "Are you injured?")
    assert len(at.session_state["conversation"]) == 4               # both turns kept for multi-turn reasoning


def test_direct_request_is_direct_not_covert(wav):
    TRANSCRIPT["text"] = "Mujhe police chahiye, meri help karo."
    ih = process(run_app(), wav).session_state["history"][0]["final"]["implicit_help"]
    assert ih["direct_help_cue"] is True and ih["level"] == "none"


def test_new_call_resets_conversation(wav):
    TRANSCRIPT["text"] = "I want a pizza."
    at = process(run_app(), wav, "Are you safe?")
    at.button[[b.label for b in at.button].index("New call (reset conversation)")].click().run()
    assert at.session_state["conversation"] == []

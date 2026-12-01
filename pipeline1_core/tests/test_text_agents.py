"""Tests 11-13: transcript generation plumbing, emergency extraction, conversational cues.

Real-model versions of 11 and 12 are in run_model_checks.py (they need the
Qwen3-ASR and Qwen2.5 downloads). Here we test everything around the models.
"""

import json
import types

import numpy as np
import pytest

from asr_agent import ASRAgent, token_confidence_summary
from conversation_agent import ConversationAgent, deterministic_cues, parse_turns, verify_quotes
from emergency_processor import _normalize, _try_parse_json
from fakes import FakeExtractor


# 11 transcript generation -------------------------------------------------
def test_token_confidence_summary_math():
    s = token_confidence_summary([0.9, 0.8, 0.4, 1.0])
    assert s["n_tokens"] == 4
    assert s["mean_prob"] == pytest.approx(0.775)
    assert s["min_prob"] == 0.4
    assert s["low_conf_fraction"] == 0.25
    assert token_confidence_summary([]) is None


class _PublicOnlyASR:
    """Mimics Qwen3ASRModel with a non-transformers backend: the token path must refuse."""
    backend = "vllm"

    def transcribe(self, audio, language=None):
        return [types.SimpleNamespace(text=" mera accident ho gaya ", language="Hindi,English", time_stamps=None)]


def test_asr_falls_back_to_public_api_and_says_why():
    a = ASRAgent(token_confidence=True)
    a.model = _PublicOnlyASR()
    r = a.transcribe(wav16=np.zeros(16000, np.float32))
    assert r["status"] == "ok"
    d = r["data"]
    assert d["text"] == "mera accident ho gaya"
    assert d["api"] == "public transcribe()"
    assert d["token_confidence"]["status"] == "unavailable"
    assert "transformers backend" in d["token_confidence"]["message"]


def test_asr_crash_is_structured_error():
    class Boom(_PublicOnlyASR):
        def transcribe(self, audio, language=None):
            raise RuntimeError("CUDA error: device-side assert")
    a = ASRAgent(token_confidence=False)
    a.model = Boom()
    r = a.transcribe(wav16=np.zeros(16000, np.float32))
    assert r["status"] == "error" and "CUDA" in r["message"]


def _load_real_qwen_asr_utils(monkeypatch):
    """Use the REAL qwen_asr.inference.utils (parse_asr_output) even when the
    package's __init__ cannot import with this transformers version (the
    build sandbox has transformers 5.x; the project env pins its own)."""
    import importlib.util
    import sys
    try:
        import qwen_asr.inference.utils  # noqa: F401
        return
    except Exception:  # noqa: BLE001 -- fall through to file-level load
        pass
    spec = importlib.util.find_spec("qwen_asr")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("qwen-asr not installed")
    path = list(spec.submodule_search_locations)[0] + "/inference/utils.py"
    for name in ("qwen_asr", "qwen_asr.inference"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    uspec = importlib.util.spec_from_file_location("qwen_asr.inference.utils", path)
    utils = importlib.util.module_from_spec(uspec)
    uspec.loader.exec_module(utils)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", utils)


def test_asr_token_path_with_mocked_transformers_backend(monkeypatch):
    """Drive _transcribe_with_scores with a mock that has the qwen-asr
    transformers-backend shape: language prefix, <asr_text> marker, text tokens."""
    import torch
    vocab = ["language", " Hindi", "<asr_text>", "aag", " lagi", " hai", "<eos>"]
    probs = [0.99, 0.95, 0.99, 0.9, 0.6, 0.3, 0.99]

    class Tok:
        all_special_ids = [6]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab[i] for i in ids if not (skip_special_tokens and i == 6))

    class Proc:
        tokenizer = Tok()

        def __call__(self, text, audio, return_tensors, padding):
            class BF(dict):
                def to(self, *_):
                    return self
            return BF(input_ids=torch.zeros((1, 3), dtype=torch.long))

        def batch_decode(self, seqs, **kw):
            return ["".join(vocab[i] for i in seqs[0].tolist() if i != 6)]

    class Model:
        device, dtype = "cpu", torch.float32

        def generate(self, max_new_tokens, output_scores, **kw):
            seq = torch.tensor([[0, 0, 0] + list(range(7))])
            scores = []
            for tid, p in enumerate(probs):
                logits = torch.full((1, 7), -1e4)
                logits[0, tid] = np.log(p)
                logits[0, (tid + 1) % 7] = np.log(1 - p + 1e-9)
                scores.append(logits)
            return types.SimpleNamespace(sequences=seq, scores=scores)

    m = types.SimpleNamespace(backend="transformers", processor=Proc(), model=Model(), max_new_tokens=64,
                              _build_text_prompt=lambda context, force_language: "PROMPT")
    _load_real_qwen_asr_utils(monkeypatch)
    a = ASRAgent(token_confidence=True)
    a.model = m
    r = a._transcribe_with_scores(np.zeros(16000, np.float32))
    assert r["text"].strip() == "aag lagi hai"
    assert r["token_probs"] == pytest.approx([0.9, 0.6, 0.3], abs=1e-3)   # only transcript tokens


# 12 extraction ------------------------------------------------------------
@pytest.mark.parametrize("raw", [
    '{"emergency_type": "fire", "severity": "critical", "required_service": "fire_brigade", "location": "Sector 5", '
    '"injuries": null, "people_involved": "family", "additional_information": null}',
    '```json\n{"emergency_type": "Fire", "severity": "Critical", "required_service": "fire brigade", "location": "Sector 5", '
    '"injuries": "None", "people_involved": "family", "additional_information": ""}\n```',
    'Sure! Here is the JSON: {"emergency_type": "fire", "severity": "critical", "required_service": "fire_brigade", '
    '"location": "Sector 5", "people_involved": "family"} Hope this helps.',
])
def test_extractor_json_parsing_and_normalisation(raw):
    parsed = _try_parse_json(raw)
    assert parsed is not None
    out = _normalize(parsed)
    assert out["emergency_type"] == "fire" and out["severity"] == "critical"
    assert out["required_service"] == "fire_brigade"
    assert out["injuries"] is None and out["additional_information"] is None
    assert set(out) == {"emergency_type", "severity", "required_service", "location", "injuries",
                        "people_involved", "additional_information"}


def test_extractor_garbage_returns_none():
    assert _try_parse_json("I cannot help with that") is None


def test_service_lora_no_longer_leaks_into_extractor(tmp_path):
    """Regression for the in-place LoRA injection bug, on a tiny random Qwen2."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from emergency_processor import EmergencyExtractor
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    base = Qwen2ForCausalLM(cfg).eval()
    x = torch.tensor([[1, 2, 3]])
    ref = base(x).logits.clone()
    get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, target_modules=["q_proj", "v_proj"],
                                                     init_lora_weights=False)).save_pretrained(tmp_path)
    ext = EmergencyExtractor.__new__(EmergencyExtractor)   # skip HF download in __init__
    ext.model, ext._adapter_host = base, None
    svc_model = PeftModel.from_pretrained(base, str(tmp_path))
    assert not torch.allclose(base(x).logits, ref)          # the bug: base model is modified in place
    ext._adapter_host = svc_model                             # what ServiceAgent now registers
    with ext.base_model_context():
        assert torch.allclose(base(x).logits, ref)          # the fix: extractor sees the plain base model


# 13 conversational cues ----------------------------------------------------
def cues(text, silence=None):
    d = deterministic_cues(text, silence)["data"]
    return {c["cue"] for c in d["conversation_cues"]}, {c["cue"] for c in d["implicit_cues"]}, d


def test_explicit_emergency_has_no_hidden_cues():
    conv, impl, _ = cues("Ghar mein aag lag gayi hai, jaldi fire brigade bhejo, hum second floor par hain")
    assert impl == set()
    assert "restricted_response" not in conv


def test_restricted_and_assent_only():
    conv, _, _ = cues("haan... theek hai")
    assert {"restricted_response", "assent_only"} <= conv


def test_inhibition_nonanswer_repetition_hinglish():
    conv, _, _ = cues("ruko ruko... pata nahi, help help please jaldi")
    assert {"inhibition_terms", "non_answer", "urgent_repetition"} <= conv


def test_cannot_speak_and_coded_request():
    _, impl, _ = cues("Hi, I'd like to order a pizza to 14 MG Road. I can't talk right now, woh yahan hai")
    assert {"cannot_speak_freely", "coded_request"} <= impl


def test_silent_call_pattern_from_vad():
    _, impl, _ = cues("", silence={"total_duration_s": 12.0, "speech_ratio": 0.05, "speech_duration_s": 0.6})
    assert "silent_call_pattern" in impl


def test_word_boundaries_prevent_false_hits():
    conv, impl, _ = cues("The chupke waiter hid the pizzazz")   # 'chup'/'wait'/'pizza' only as substrings
    assert "inhibition_terms" not in conv and impl == set()


def test_question_answer_patterns_multi_turn():
    t = "D: What is your emergency?\nC: haan\nD: Where are you?\nC: pata nahi\nD: Where are you?\nC: ...\n"
    assert parse_turns(t)
    conv, _, d = cues(t)
    assert {"qa_non_answer", "qa_repeated_question", "qa_minimal_answers"} <= conv
    assert d["question_answer"]["status"] == "ok"
    assert d["question_answer"]["data"]["n_questions"] == 3


def test_single_speaker_qa_is_not_applicable_not_zero():
    _, _, d = cues("mera accident ho gaya hai")
    assert d["question_answer"]["status"] == "not_applicable"


def test_llm_quotes_must_exist_in_transcript():
    tr = "Hello, yes, I want to order a large pizza please. He is right here."
    llm = {"implicit_help_seeking": True, "implicit_quotes": ["order a large pizza", "he has a knife"],
           "contradiction": True, "contradiction_quotes": ["I am alone"],      # hallucinated
           "context_change": False, "context_change_quotes": []}
    agent = ConversationAgent(FakeExtractor(cue_json=llm))
    d = agent.analyze(tr)["data"]
    ih = d["llm"]["data"]["implicit_help_seeking"]
    assert ih["supported"] and ih["quotes"] == ["order a large pizza"] and ih["unverified_quotes"] == ["he has a knife"]
    assert not d["llm"]["data"]["contradiction"]["supported"]
    assert "contradiction" not in {c["cue"] for c in d["conversation_cues"]}
    assert "llm_implicit_help_supported" in {c["cue"] for c in d["implicit_cues"]}


def test_llm_invalid_json_is_error_and_deterministic_still_runs():
    agent = ConversationAgent(FakeExtractor(cue_json="no json here"))
    r = agent.analyze("haan")
    assert r["status"] == "ok"
    assert r["data"]["llm"]["status"] == "error"
    assert "restricted_response" in {c["cue"] for c in r["data"]["conversation_cues"]}


def test_verify_quotes_normalises_punctuation_and_case():
    kept, dropped = verify_quotes(["HE IS HERE!", "not said"], "he is here, please")
    assert kept == ["HE IS HERE!"] and dropped == ["not said"]


def test_service_agent_without_lora_reports_prompt_only(tmp_path):
    import types as _t
    from service_agent import ServiceAgent
    ext = _t.SimpleNamespace(model=object(), tokenizer=object(), torch=None, _adapter_host=None)
    svc = ServiceAgent(ext, adapter_path=str(tmp_path / "no_lora_here"))
    assert svc.adapter_used is False and "prompt-only" in svc.adapter_note
    assert ext._adapter_host is None
    assert svc.kb and "fire" in svc.kb          # knowledge_base/*.txt from the GitHub repo is present

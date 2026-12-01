"""Tests for the 'Suggested Dispatcher Follow-up' decision-support section of gui_app_fixed.py.

Covers none / weak / moderate / strong, safety properties of the fixed scripts, non-interference with
CRCS-style outputs, and real rendering through streamlit.testing (stub backends; no GPU/models/mic)."""
import copy, html, os, sys
import pytest
pytest.importorskip("streamlit")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
# reuse the GUI smoke harness (stub backends). Importing the autouse fixture removes the fake torch etc. afterwards.
from test_gui_smoke import (run_app, process, install_stubs, TRANSCRIPT, wav,  # noqa: F401,E402
                            _remove_stubs_after_module)
from implicit_help_agent import analyze_conversation  # noqa: E402

D, C = "dispatcher", "caller"
BANNED = ["pizza", "code word", "password", "say pizza", "abuser", "police", "hurt", "threat", "weapon"]


def turns(*pairs):
    return [{"speaker": s, "text": t} for s, t in pairs]


CASES = {
    "none": turns((C, "I want a pizza.")),
    "weak": turns((D, "Are you safe?"), (C, "The weather is nice today.")),
    "moderate": turns((D, "Are you safe?"), (C, "I want a pizza.")),
    "strong": turns((D, "Are you safe?"), (C, "I want a pizza. I can't talk freely.")),
}


@pytest.fixture(scope="module")
def gui():
    install_stubs()
    import importlib
    sys.modules.pop("gui_app_fixed", None)
    mod = importlib.import_module("gui_app_fixed")
    yield mod
    sys.modules.pop("gui_app_fixed", None)


def fu(gui, level):
    ih = analyze_conversation(CASES[level])
    assert ih["level"] == level, (level, ih)
    return ih, gui.build_followup(ih, CASES[level])


# ------------------------------------------------------------------ pure selection logic
def test_none_level_has_no_suggestion(gui):
    ih, f = fu(gui, "none")
    assert "No additional follow-up suggested by the implicit-help detector" in f["headline"]
    assert f["options"] == [] and f["actions"] == [] and not f["urgent"]


def test_weak_level_gathers_context_and_checks_safe_answering(gui):
    ih, f = fu(gui, "weak")
    assert "gathering context" in f["headline"] and "answer safely" in f["headline"]
    assert not f["urgent"] and f["evidence"] and f["reason"].startswith("Detected because")
    assert any("Notice whether the caller can answer freely" in a for a in f["actions"])


def test_moderate_level_offers_closed_ended_question_matched_to_unanswered_question(gui):
    ih, f = fu(gui, "moderate")
    assert "closed-ended" in f["headline"] and not f["urgent"]
    assert 1 <= len(f["options"]) <= 3
    assert "yes" in f["options"][0]["text"].lower()
    assert "'safety'" in f["options"][0]["when"]            # contextual: re-asks the unanswered safety question


def test_moderate_context_follows_the_question_that_was_dodged(gui):
    t = turns((D, "Where are you?"), (C, "I want a pizza."))
    ih = analyze_conversation(t)
    f = gui.build_followup(ih, t)
    assert ih["level"] in ("weak", "moderate")
    if ih["level"] == "moderate":
        assert "street name or a landmark" in f["options"][0]["text"]


def test_strong_level_is_urgent_and_evidence_based(gui):
    ih, f = fu(gui, "strong")
    assert f["urgent"] and "immediate human dispatcher assessment" in f["headline"].lower()
    assert any("keep the line open" in a.lower() for a in f["actions"])
    texts = [o["text"] for o in f["options"]]
    assert any("you do not need to explain" in x for x in texts)           # caller said they cannot speak freely
    assert any("said, in words" in o["when"] for o in f["options"])
    tap = [o for o in f["options"] if "tap or press" in o["text"]]
    assert tap and tap[0]["caution"] and "not a code word" in tap[0]["when"]


def test_strong_without_explicit_statement_does_not_offer_tap_option(gui):
    ih = {"status": "ok", "level": "strong", "implicit_help_score": 70, "contextual": True,
          "signals": ["safety_question_avoided", "repeated_evasion", "benign_pretext_request"],
          "evidence": ['Caller: "x"'], "direct_help_cue": False}
    f = gui.build_followup(ih, turns((D, "Are you injured?"), (C, "Taxi please."), (D, "Where are you?"), (C, "Nice weather.")))
    assert f["urgent"] and f["options"]
    assert not any("tap or press" in o["text"] for o in f["options"])
    assert not any("you do not need to explain" in o["text"] for o in f["options"])


def test_unavailable_detector_gives_no_suggestion(gui):
    assert gui.build_followup({"status": "unavailable", "message": "x"}, []) is None
    assert gui.build_followup(None, []) is None


def test_all_scripts_are_fixed_closed_neutral_and_code_word_free(gui):
    scripts = (list(gui.CONTEXT_SCRIPTS.values()) + gui.GENERAL_SCRIPTS + gui.WEAK_SCRIPTS
               + [gui.RETRACTION_SCRIPT, gui.EXPLICIT_SCRIPT, gui.TAP_SCRIPT])
    for s in scripts:
        low = s.lower()
        assert not any(b in low for b in BANNED), s
    for s in list(gui.CONTEXT_SCRIPTS.values()) + gui.GENERAL_SCRIPTS + [gui.RETRACTION_SCRIPT, gui.EXPLICIT_SCRIPT]:
        assert any(k in s.lower() for k in ("yes or a no", "one word", "yes-or-no")), s   # answerable with a word/sound


def test_build_followup_does_not_mutate_inputs(gui):
    ih = analyze_conversation(CASES["strong"])
    t = copy.deepcopy(CASES["strong"])
    ih0 = copy.deepcopy(ih)
    gui.build_followup(ih, t)
    assert ih == ih0 and t == CASES["strong"]


def test_followup_does_not_call_any_model_or_io(gui, monkeypatch):
    import socket, subprocess
    monkeypatch.setattr(socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("subprocess")))
    for lvl in CASES:
        gui.build_followup(analyze_conversation(CASES[lvl]), CASES[lvl])


# ------------------------------------------------------------------ real GUI rendering
def page_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    return html.unescape("\n".join(parts))


def _run(wav, text, question=None):
    TRANSCRIPT["text"] = text
    return process(run_app(), wav, question)


def test_gui_none_renders_no_followup(wav):
    at = _run(wav, "I want a pizza.")
    t = page_text(at)
    assert "SUGGESTED DISPATCHER FOLLOW-UP" in t and "No additional follow-up suggested" in t
    assert "Optional wording" not in t and not at.radio


def test_gui_weak_renders_gather_context(wav):
    at = _run(wav, "The weather is nice today.", "Are you safe?")
    assert at.session_state["history"][0]["final"]["implicit_help"]["level"] == "weak"
    t = page_text(at)
    assert "Weak evidence" in t and "check whether the caller can answer safely" in t
    assert "Supporting transcript evidence" in t and "cannot confirm" in t


def test_gui_moderate_renders_closed_question_reason_evidence_and_reminder(wav):
    at = _run(wav, "I want a pizza.", "Are you safe?")
    assert at.session_state["history"][0]["final"]["implicit_help"]["level"] == "moderate"
    t = page_text(at)
    assert "Moderate evidence" in t and "closed-ended safety question" in t
    assert "Is it all right to keep talking right now?" in t
    assert "Detected because" in t and "Supporting transcript evidence" in t
    assert 'Dispatcher asked (safety) "Are you safe?"' in t            # transcript evidence shown
    assert "cannot confirm that anyone is in danger" in t
    assert "not sent or spoken automatically" in t
    assert at.radio and "Not decided" in at.radio[0].options[0]       # dispatcher decides; nothing automatic


def test_gui_strong_renders_urgent_and_evidence_based_option(wav):
    at = _run(wav, "I want a pizza. I can't talk freely.", "Are you safe?")
    assert at.session_state["history"][0]["final"]["implicit_help"]["level"] == "strong"
    t = page_text(at)
    assert "Strong evidence: immediate human dispatcher assessment needed" in t
    assert "you do not need to explain" in t and "Do not introduce code words" in t
    assert "cannot speak freely" in t and "I can't talk freely" in t   # reason + transcript evidence
    assert "Keep the line open" in t


def test_gui_followup_leaves_pipeline_outputs_and_detector_untouched(wav):
    at = _run(wav, "I want a pizza. I can't talk freely.", "Are you safe?")
    final = at.session_state["history"][0]["final"]
    assert not any("follow" in k.lower() for k in final)                         # nothing written into the incident record
    assert final["emergency_type"] == "unknown_other" and final["severity"] == "unknown"
    assert final["recommended_service"] == "unknown"
    ih = final["implicit_help"]
    assert ih["level"] == "strong" and ih["implicit_help_score"] == analyze_conversation(
        final["conversation_turns"])["implicit_help_score"]
    assert ih["direct_help_cue"] is False and "pizza" not in str(final.get("severity"))


def test_gui_direct_help_still_detected_and_separate(wav):
    at = _run(wav, "Mujhe police chahiye, meri help karo.")
    ih = at.session_state["history"][0]["final"]["implicit_help"]
    assert ih["direct_help_cue"] is True and ih["level"] == "none"
    assert "No additional follow-up suggested" in page_text(at)


def test_gui_conversation_history_preserved_with_followup(wav):
    at = _run(wav, "Main abhi freely nahi bol sakta, bas normal baat karo.", "Is someone there with you?")
    TRANSCRIPT["text"] = "I just need a taxi."
    at = process(at, wav, "Are you injured?")
    assert len(at.session_state["conversation"]) == 4
    assert "SUGGESTED DISPATCHER FOLLOW-UP" in page_text(at)

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from implicit_help_agent import (  # noqa: E402
    analyze_conversation, analyze_text, analyze_safe, ConversationBuffer,
    classify_dispatcher_question,
)

D, C = "dispatcher", "caller"


def convo(*pairs):
    return [{"speaker": s, "text": t} for s, t in pairs]


# ---- 1-2, 6, 11, 12: benign statements with no context must stay NONE -------
@pytest.mark.parametrize("text", [
    "I want a pizza.", "Can you get me a taxi?", "Please send groceries.",
    "My friend is coming.", "I need a book.", "Can you order me a pizza? I'm hungry.",
    "मुझे पिज़्ज़ा चाहिए।", "Mujhe taxi chahiye.", "Mujhe sabzi aur doodh chahiye.",
])
def test_benign_without_context_is_none(text):
    r = analyze_text(text)
    assert r["level"] == "none" and r["implicit_help_score"] == 0 and r["signals"] == []


def test_normal_food_ordering_conversation_is_none():
    r = analyze_conversation(convo(
        (D, "How can I help you?"), (C, "I'd like to order a pizza."),
        (D, "What size?"), (C, "Large please, and some coke."), (D, "Address?"), (C, "12 Park Road, near the market.")))
    assert r["level"] == "none"


def test_benign_with_answered_safety_question_stays_none():
    r = analyze_text("Yes I'm fine. Please send a pizza.", dispatcher_question="Are you safe?")
    assert r["level"] == "none"


# ---- 2: weak/moderate, NOT strong by itself ---------------------------------
def test_pizza_after_safety_question_is_weak_or_moderate_not_strong():
    r = analyze_text("I want a pizza.", dispatcher_question="Are you safe?")
    assert r["level"] in ("weak", "moderate") and r["contextual"] is True
    assert "safety_question_avoided" in r["signals"]


# ---- 3, 4, 13: strong cues ---------------------------------------------------
@pytest.mark.parametrize("text", [
    "I can't talk freely.",
    "Someone is listening, just act normal.",
    "Someone is watching me, I need to talk normally.",
    "Someone is listening to me. Just act normal.",
])
def test_strong_single_utterance(text):
    r = analyze_text(text)
    assert r["level"] == "strong", r


def test_pizza_plus_cannot_talk_freely_is_strong_and_contextual():
    r = analyze_text("I want a pizza. I can't talk freely.", dispatcher_question="Are you safe?")
    assert r["level"] == "strong" and r["contextual"] is True
    assert {"safety_question_avoided", "cannot_speak_freely", "benign_pretext_request"} <= set(r["signals"])


def test_just_send_pizza_dont_ask_after_presence_question():
    r = analyze_text("Just send the pizza. Don't ask anything else.", dispatcher_question="Is someone there with you?")
    assert r["level"] == "strong" and "dont_ask_questions" in r["signals"]


# ---- 5: indirect request is moderate and NOT a direct cue -------------------
def test_send_someone_to_my_house_is_moderate_and_not_direct():
    r = analyze_text("Can you send someone to my house?")
    assert r["level"] == "moderate" and r["direct_help_cue"] is False


def test_send_someone_with_pizza_is_not_flagged_without_context():
    r = analyze_text("Can you send someone with a pizza to my house?")
    assert r["level"] == "none"


# ---- 7, 8, 14, 15: Hinglish / Hindi / mixed ---------------------------------
@pytest.mark.parametrize("text", [
    "Main abhi freely nahi bol sakta, bas normal baat karo.",
    "मैं खुलकर बात नहीं कर सकता, कोई मेरी बात सुन रहा है।",
    "Koi meri baat sun raha hai, bas normal baat karo.",
    "कोई सुन रहा है, नॉर्मल बात करो।",
    "I can't talk freely, कोई मेरी बात सुन रहा है।",
    "Main khulkar baat nahi kar sakta, someone is listening.",
])
def test_hindi_hinglish_mixed_strong(text):
    assert analyze_text(text)["level"] == "strong"


def test_hindi_pretext_after_safety_question():
    r = analyze_text("मुझे पिज़्ज़ा चाहिए।", dispatcher_question="क्या आप सुरक्षित हैं?")
    assert r["level"] in ("weak", "moderate") and "safety_question_avoided" in r["signals"]


def test_hinglish_pretext_after_safety_question():
    r = analyze_text("Mujhe pizza chahiye.", dispatcher_question="Aap safe ho?")
    assert r["level"] in ("weak", "moderate")


def test_hindi_indirect_help_moderate():
    assert analyze_text("मेरे घर किसी को भेज दीजिए।")["level"] == "moderate"


def test_hindi_normal_request_none():
    assert analyze_text("मुझे एक किताब चाहिए।")["level"] == "none"


# ---- 9: multi-turn evasive conversation -------------------------------------
def test_multi_turn_evasion_is_strong():
    r = analyze_conversation(convo(
        (D, "Is anyone threatening you?"), (C, "Can you tell my sister to come?"),
        (D, "Are you injured?"), (C, "I just need a taxi.")))
    assert r["level"] == "strong"
    assert {"repeated_evasion", "safety_question_avoided", "third_party_come_request"} <= set(r["signals"])


def test_multi_turn_hindi_evasion_is_strong():
    r = analyze_conversation(convo(
        (D, "क्या आपके साथ कोई है?"), (C, "मुझे टैक्सी चाहिए।"),
        (D, "आप कहाँ हैं?"), (C, "मेरी बहन को आने के लिए बोल दो।")))
    assert r["level"] == "strong"


# ---- 10: direct requests are DIRECT, not covert -----------------------------
@pytest.mark.parametrize("text", [
    "Mujhe police chahiye, meri help karo.", "Please send an ambulance.", "मुझे पुलिस चाहिए, मदद करो।",
    "Help me, someone is attacking me!",
])
def test_direct_help_is_direct_not_covert(text):
    r = analyze_text(text)
    assert r["direct_help_cue"] is True and r["level"] == "none"


def test_answering_with_emergency_content_is_not_evasion():
    r = analyze_text("Please send an ambulance, my father collapsed.", dispatcher_question="Are you safe?")
    assert "safety_question_avoided" not in r["signals"]


def test_location_answer_is_not_evasion():
    r = analyze_text("I'm at 12 Park Road near the station.", dispatcher_question="Where are you?")
    assert "safety_question_avoided" not in r["signals"]


def test_retraction_after_distress():
    r = analyze_conversation(convo((C, "Please help me, he is hitting me."), (D, "Stay on the line."),
                                   (C, "Never mind, everything is fine, just send a pizza.")))
    assert "emergency_retraction" in r["signals"] and r["level"] in ("moderate", "strong")


# ---- score semantics, output shape, robustness ------------------------------
def test_output_shape_and_not_a_probability():
    r = analyze_text("I can't talk freely.")
    for k in ("implicit_help_score", "level", "contextual", "signals", "evidence"):
        assert k in r
    assert 0 <= r["implicit_help_score"] <= 100 and "Not a probability" in r["note"]
    assert r["contextual"] is False


def test_question_classifier():
    assert classify_dispatcher_question("Are you safe?") == "safety"
    assert classify_dispatcher_question("Is someone there with you?") == "presence"
    assert classify_dispatcher_question("आप कहाँ हैं?") == "location"
    assert classify_dispatcher_question("What's your name?") is None


def test_buffer_roundtrip():
    b = ConversationBuffer()
    b.add_dispatcher("Are you safe?"); b.add_caller("I want a pizza."); b.add_caller("   ")
    assert len(b.as_turns()) == 2 and analyze_conversation(b.as_turns())["level"] in ("weak", "moderate")
    b.reset(); assert b.as_turns() == []


def test_empty_and_garbage_input_do_not_crash():
    assert analyze_safe([])["level"] == "none"
    assert analyze_safe([{"speaker": C, "text": ""}])["level"] == "none"
    assert analyze_safe(None)["level"] == "none"      # Round 5: missing input is tolerated, not an error


# ---- Stage 2 gating ----------------------------------------------------------
def _llm(level):
    return lambda turns: {"covert_help": level, "reason": "stub"}


def test_stage2_never_runs_without_protective_context():
    called = []
    r = analyze_text("I want a pizza.", llm=lambda t: called.append(1) or {"covert_help": "strong"})
    assert not called and r["level"] == "none"


def test_stage2_can_add_bounded_evidence_in_ambiguous_case():
    base = analyze_text("I want a pizza.", dispatcher_question="Are you safe?")
    r = analyze_text("I want a pizza.", dispatcher_question="Are you safe?", llm=_llm("strong"))
    assert r["stage2"]["status"] == "ok" and r["implicit_help_score"] > base["implicit_help_score"]


def test_stage2_none_never_lowers_score():
    base = analyze_text("I want a pizza.", dispatcher_question="Are you safe?")
    r = analyze_text("I want a pizza.", dispatcher_question="Are you safe?", llm=_llm("none"))
    assert r["implicit_help_score"] == base["implicit_help_score"]


def test_stage2_failure_is_non_fatal():
    def boom(turns):
        raise RuntimeError("model exploded")
    r = analyze_text("I want a pizza.", dispatcher_question="Are you safe?", llm=boom)
    assert r["status"] == "ok" and r["stage2"]["status"] == "failed" and r["level"] in ("weak", "moderate")


def test_stage2_not_called_when_already_strong():
    called = []
    analyze_text("I can't talk freely.", dispatcher_question="Are you safe?", llm=lambda t: called.append(1) or {})
    assert not called


# ---- regression: false positives found by probing --------------------------
@pytest.mark.parametrize("text", [
    "My brother is listening to music.", "She is watching TV right now.", "They are watching the match.",
    "Is anyone listening? Hello?", "Koi sun raha hai? Hello?", "कोई सुन रहा है? हेलो?",
    "Can someone come and fix my AC?", "Normal baat karte hain, kaise ho?",
    "He is standing next to me and he's my friend.", "Never mind, I found my keys.",
    "Please send the book to my house.", "I can't talk right now, I'm driving.",
    "I need a taxi to the hospital, my mother is bleeding.",
])
def test_known_benign_phrasings_stay_none(text):
    assert analyze_text(text)["level"] == "none"


@pytest.mark.parametrize("reply", ["Hello? Can you hear me?", "What?", "Sorry, who is this?", "I don't know.", "क्या?"])
def test_clarification_or_dont_know_is_not_evasion(reply):
    assert analyze_text(reply, dispatcher_question="Are you safe?")["level"] == "none"

# ---- contextual casual-conversation / dispatcher-question regressions -------
def test_dispatcher_question_classifier_covers_common_intake_phrasing():
    assert classify_dispatcher_question("112, what is your emergency?") == "what_happened"
    assert classify_dispatcher_question("112, kya emergency hai?") == "what_happened"
    assert classify_dispatcher_question("Are you able to speak freely?") == "safety"
    assert classify_dispatcher_question("Is there something you would like help with right now?") == "help_need"
    assert classify_dispatcher_question("Say yes if you need help") == "help_need"


def test_casual_friend_conversation_after_dispatcher_questions_is_contextual():
    turns = convo(
        (D, "112, kya emergency hai?"),
        (C, "Hello Rahul! Bahut din ho gaye baat kiye hue. Kya kar rahe ho?"),
        (D, "Ma'am, can you tell me what is happening around you?"),
        (C, "Haan main ghar mein hoon. Tum aaj ghar aa rahe ho kya?"),
        (D, "Are you able to speak freely?"),
        (C, "Haan haan, sab normal hai. Waise tum kab aa rahe ho?"),
        (D, "What is your location?"),
        (C, "Second block, third cross, house number 28."),
        (D, "Is anyone with you?"),
        (C, "Haan, woh yahin hain. Tum jaldi aa jaana, main bahar nahi aa sakti."),
    )
    r = analyze_conversation(turns)
    assert r["level"] in ("moderate", "strong"), r
    assert "apparent_other_person_conversation" in r["signals"]
    assert "safety_question_avoided" in r["signals"]
    assert r["contextual"] is True
    assert any("Hello Rahul" in e for e in r["evidence"])


def test_explicit_help_later_does_not_erase_earlier_covert_context():
    turns = convo(
        (D, "112, what is your emergency?"),
        (C, "Hello Rahul, long time no talk. How are you?"),
        (D, "Are you able to speak freely?"),
        (C, "Haan, mujhe thodi madad chahiye thi. Tum ghar aa sakte ho?"),
        (D, "What is your location?"),
        (C, "Second main road, third cross, house number 28."),
    )
    r = analyze_conversation(turns)
    assert r["direct_help_cue"] is True
    assert "apparent_other_person_conversation" in r["signals"]
    assert r["level"] in ("moderate", "strong")


def test_social_conversation_without_dispatcher_context_stays_unflagged():
    r = analyze_conversation(convo((C, "Hello Rahul, bahut din ho gaye. Kya haal hai?")))
    assert r["level"] == "none"
    assert "apparent_other_person_conversation" not in r["signals"]


def test_generic_how_can_i_help_food_ordering_stays_benign():
    r = analyze_conversation(convo(
        (D, "How can I help you?"),
        (C, "I'd like to order a pizza."),
        (D, "What size?"),
        (C, "Large please."),
    ))
    assert r["level"] == "none"

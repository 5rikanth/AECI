"""Caller says YES to 'is there an emergency?' but keeps talking about an ordinary request (the pizza-order case)."""
from implicit_help_agent import analyze_conversation as run

D, C = "dispatcher", "caller"


def go(conv):
    return run([{"speaker": s, "text": t} for s, t in conv])


def test_yes_to_emergency_question_then_pizza_order_is_flagged_strong():
    r = go([(C, "I want to order a pizza"), (D, "Is there any emergency?"),
            (C, "Yes, I want to order for 2 people, this is my address"), (D, "So 2 people, you and one other?"),
            (C, "Yes that's right, 2 pizzas and garlic bread")])
    assert r["level"] == "strong" and "affirmed_emergency_with_pretext" in r["signals"]


def test_hinglish_version_is_flagged():
    r = go([(C, "mujhe pizza order karna tha"), (D, "Kya koi emergency hai?"), (C, "Haan, 2 pizza bhej dijiye, address 12 Park Road")])
    assert "affirmed_emergency_with_pretext" in r["signals"]


def test_no_to_the_emergency_question_stays_quiet():
    assert go([(C, "I want to order a pizza"), (D, "Is there any emergency?"), (C, "No, I want 2 pizzas, 12 Park Road")])["level"] == "none"


def test_ordinary_order_without_a_question_stays_quiet():
    assert go([(C, "I'd like to order a pizza."), (D, "Address?"), (C, "12 Park Road, near the market.")])["level"] == "none"


def test_real_incident_with_yes_is_not_treated_as_covert():
    assert go([(D, "Do you need help?"), (C, "Haan, there is a fire at my house")])["level"] == "none"

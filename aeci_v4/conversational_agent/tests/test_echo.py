"""15 Nov 2026: the agent's own voice leaking into a caller turn (speaker -> microphone)."""
from aeci_agent.nlu.echo import strip_echo

Q = ["Is there an emergency, or are you in any danger right now? A yes or a no is enough."]


def test_pure_echo_is_removed():
    assert strip_echo("danger right now.", Q, 0.54) == ("", "danger right now.")
    assert strip_echo("enough.", Q, 0.62)[0] == ""
    assert strip_echo("I didn't catch that.", ["Sorry, I didn't catch that. Could you say that again?"], 0.89)[0] == ""


def test_real_answers_are_kept():
    for a in ("yes", "no", "Yes, that's right.", "help", "Someone is breaking into my house"):
        assert strip_echo(a, Q, 0.9)[0] == a


def test_echo_prefix_is_cut_and_the_answer_kept():
    assert strip_echo("danger right now. Yes he is here", Q, 0.8) == ("Yes he is here", "danger right now")


def test_whisper_hallucination_on_silence():
    assert strip_echo("Thank you", [], 0.3)[0] == ""
    assert strip_echo("Thank you", [], 0.9)[0] == "Thank you"          # a confident "thank you" is kept

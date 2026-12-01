"""A widely reported real 911 call (Ohio, a daughter ordering a pizza to signal domestic violence). Dialogue as quoted in the
TV news report. The detector must stay quiet on the greeting and the plain order, and reach 'strong' once the caller insists
and then says yes to 'is the other guy still there?' while still ordering.
The same cues must not fire for an ordinary wrong-number pizza call."""
from implicit_help_agent import analyze_conversation

D, C = "dispatcher", "caller"
CALL = [(D, "Oregon 911."), (C, "I would like to order a pizza at..."), (D, "You called 911 to order a pizza?"),
        (C, "Uh, yeah, apartment..."), (D, "This is the wrong number to call for a pizza."),
        (C, "No no no... you're not understanding me."), (D, "Is the other guy still there?"),
        (C, "Yep. I need a large pizza."), (D, "All right. How about medical. You need medical?"), (C, "No. With pepperoni.")]


def lvl(n, call=CALL):
    return analyze_conversation([{"speaker": s, "text": t} for s, t in call[:n]])["level"]


def test_quiet_before_any_signal():
    assert lvl(2) == "none" and lvl(4) == "none"


def test_flags_once_caller_insists_and_strong_after_yep():
    assert lvl(6) in ("moderate", "strong") and lvl(8) == "strong" and lvl(10) == "strong"


def test_ordinary_wrong_number_pizza_stays_none():
    # the caller orders first and is only then told it is the wrong number: no safety question was avoided
    call = [(C, "Hi, I'd like to order a pizza."), (D, "This is the wrong number to call for a pizza."),
            (C, "Oh, sorry about that, I'll try the right number, thank you.")]
    assert lvl(3, call) == "none"

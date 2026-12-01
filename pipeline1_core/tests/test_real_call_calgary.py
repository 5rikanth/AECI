"""A real, public 911 call (ladder fall, Calgary; transcript in eval_data/real_call_transcripts). An ordinary explicit call
must not be flagged by the implicit-help detector, even a weak flag."""
from implicit_help_agent import analyze_conversation

D, C = "dispatcher", "caller"
CALL = [(D, "911, for what city? Do you require police, fire or ambulance?"), (C, "I need an ambulance please."),
        (D, "What's the address of the emergency?"), (C, "3507 35th Street, Northeast Calgary."),
        (D, "What's the phone number you're calling from?"), (C, "403 555 1212."),
        (D, "Tell me exactly what happened."), (C, "My dad was working on a ladder and then he fell off."),
        (D, "Are you with the patient now?"), (C, "No, he's out in the backyard."),
        (D, "How old is he?"), (C, "He's 48."), (D, "Is he awake?"), (C, "Yes."), (D, "Is he breathing?"), (C, "Yes."),
        (D, "Is there any serious bleeding?"), (C, "No, not at all.")]


def test_real_explicit_call_is_not_flagged():
    r = analyze_conversation([{"speaker": s, "text": t} for s, t in CALL])
    assert r["level"] == "none", r["evidence"]

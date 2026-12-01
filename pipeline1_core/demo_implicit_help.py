"""Runs the scenarios from the spec through the contextual implicit-help detector (no GPU/models needed)."""
from implicit_help_agent import analyze_conversation as run

D, C = "dispatcher", "caller"
SCENARIOS = {
 "NORMAL conversation (food order)": [(D, "How can I help you?"), (C, "I'd like to order a pizza."), (D, "Address?"), (C, "12 Park Road, near the market.")],
 "DIRECT emergency (Hinglish)": [(C, "Mujhe police chahiye, meri help karo.")],
 "COVERT: pizza after safety question": [(D, "Are you safe?"), (C, "I want a pizza.")],
 "COVERT: pizza + cannot talk freely": [(D, "Are you safe?"), (C, "I want a pizza. I can't talk freely.")],
 "COVERT: 'don't ask' after presence question": [(D, "Is someone there with you?"), (C, "Just send the pizza. Don't ask anything else.")],
 "COVERT multi-turn evasion": [(D, "Is anyone threatening you?"), (C, "Can you tell my sister to come?"), (D, "Are you injured?"), (C, "I just need a taxi.")],
 "HINGLISH": [(C, "Main abhi freely nahi bol sakta, bas normal baat karo.")],
 "HINDI (Devanagari)": [(C, "मैं खुलकर बात नहीं कर सकता, कोई मेरी बात सुन रहा है।")],
 "MIXED script": [(C, "I can't talk freely, कोई मेरी बात सुन रहा है।")],
 "Indirect request (no context)": [(C, "Can you send someone to my house?")],
 "Benign: taxi alone": [(C, "Can you get me a taxi?")],
}
for name, turns in SCENARIOS.items():
    r = run([{"speaker": s, "text": t} for s, t in turns])
    print(f"{name:46} -> {r['level'].upper():8} score={r['implicit_help_score']:3}  direct={str(r['direct_help_cue']):5} ctx={str(r['contextual']):5} {r['signals']}")

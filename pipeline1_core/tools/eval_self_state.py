#!/usr/bin/env python3
"""
tools/eval_self_state.py - how well does AECI tell that the CALLER cannot leave? rules only vs rules + language model.

    python tools\\eval_self_state.py            # loads the real model (GPU), about 1-2 minutes
    python tools\\eval_self_state.py --rules-only

The sentences below are hand-written by the project author, NOT taken from the model's prompt examples. They are short scripted
sentences, so the numbers are a sanity check of wording coverage, not a measure of accuracy on real emergency calls.
Writes eval_data/self_state_report.md
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import incident_facts as IF  # noqa: E402
import self_state_agent as SS  # noqa: E402

POS = [
    "Aag lagi hai aur hamare liye neeche jaane ka koi raasta nahi bacha", "Hum chhat par fans gaye hain, seedhi jal gayi hai",
    "I'm on the second floor and the stairs are on fire, I can't go down", "The fire is blocking the only exit and I am in the bedroom",
    "Mere kamre ka darwaza lock ho gaya hai aur main andar hoon", "मैं बाथरूम में हूँ और दरवाज़ा अंदर से जाम हो गया है",
    "धुआं बहुत है, मुझे बाहर का रास्ता नहीं दिख रहा, मैं यहीं फंसी हुई हूँ", "I cannot find a way out of the building",
    "We are on the balcony, fire below us, no way to come down", "Gaadi ke andar se darwaza nahi khul raha, main andar hi hoon",
    "My leg is stuck under the shelf, I can't move", "main lift mein hoon aur lift ruk gayi hai", "हम बेसमेंट में हैं और ऊपर जाने का रास्ता बंद है",
    "I'm trapped", "main phans gaya hoon please jaldi aaiye", "मैं बाहर नहीं निकल पा रहा हूँ", "mai andar band ho gayi hoon",
    "The gate is locked from outside and I'm inside the shop", "The window is too high, I can't climb out of this room",
    "mujhse bahar nahi jaya ja raha, sab taraf dhuan hai", "Car overturned hai aur main seat belt mein atka hua hoon",
    "we're stuck in the elevator", "hum teen log ghar mein fanse hain", "I am inside and the door will not open",
    "Pani bahut badh gaya hai aur hum chhat tak nahi pahunch pa rahe", "मेरा दरवाज़ा बाहर से बंद है, मैं अंदर अकेला हूँ",
]
NEG = [
    "My father is stuck inside the house", "मेरे पापा अंदर फंसे हैं", "mere bhai ko bahar nikalne mein dikkat ho rahi hai", "She can't get out of the car",
    "Fire is in my neighbour's house, I am standing outside", "I got out safely, please send the fire brigade", "main bahar aa gaya hoon, ghar mein aag lagi hai",
    "I am not stuck, I am on the road", "hum safe hain, bahar khade hain", "There is a fire near my office", "Ek aadmi gir gaya hai please ambulance bhejiye",
    "मैं सड़क पर खड़ा हूँ और सामने गाड़ी जल रही है", "Mujhe pizza order karna hai", "What time does the library close today?", "Please send someone quickly",
    "Mere ghar ke bahar chori ho rahi hai", "He is trapped under the truck and I am next to him", "लिफ्ट में दो बच्चे फंसे हैं, मैं बाहर हूँ",
    "The lift in my building is stuck but I am on the ground floor", "I can leave anytime, I just want to report a fire", "Someone is following me",
    "mera dost behosh hai, main uske saath hoon", "Meri bahan andar phasi hai, main darwaza tod raha hoon", "My car broke down on the highway",
    "Aap kahan hain? Main Indiranagar mein hoon", "ghar mein dhuan hai par main bahar nikal gaya", "The door was jammed but I opened it and I am out",
    "My mother can't walk, she is on the bed", "Hello? Can you hear me?", "mere paas koi nahi hai, main bahar hi hoon",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--out", default="eval_data/self_state_report.md")
    a = ap.parse_args(argv)
    model = None
    if not a.rules_only:
        from aeci_config import BASE_LLM
        from emergency_processor import EmergencyExtractor
        print("loading", BASE_LLM, "...")
        model = EmergencyExtractor(BASE_LLM)
    rows = [(t, 1) for t in POS] + [(t, 0) for t in NEG]
    res, t0 = [], time.time()
    for text, y in rows:
        rule = bool(IF.self_trapped_evidence(text))
        j = SS.judge_turn(model, text) if (model and not rule) else None
        llm = bool(j and j["answer"] == "yes")
        res.append((text, y, rule, llm, (j or {}).get("quote"), (j or {}).get("answer")))
    secs = time.time() - t0

    def stats(pred):
        tp = sum(1 for _, y, *r in res if y and pred(r)); fn = sum(1 for _, y, *r in res if y and not pred(r))
        fp = sum(1 for _, y, *r in res if not y and pred(r)); tn = sum(1 for _, y, *r in res if not y and not pred(r))
        return tp, fn, fp, tn

    out = ["# Caller-cannot-leave detection: rules vs rules + model", "",
           f"{len(POS)} positive and {len(NEG)} negative short scripted sentences (written by the author; not emergency-call audio).", "",
           "| Method | Caught (of %d) | Missed | False alarms (of %d) | Correctly ignored |" % (len(POS), len(NEG)), "|---|---|---|---|---|"]
    for name, pred in (("Rules only", lambda r: r[0]), ("Rules + model", lambda r: r[0] or r[1])):
        if name != "Rules only" and not model:
            continue
        tp, fn, fp, tn = stats(pred)
        out.append(f"| {name} | {tp} | {fn} | {fp} | {tn} |")
    out += ["", f"Model time: {secs:.0f} s for {len(rows)} sentences.", "", "## Errors", ""]
    for text, y, rule, llm, quote, ans in res:
        hit = rule or llm
        if hit != bool(y):
            out.append(f"- {'MISSED' if y else 'FALSE ALARM'}: {text!r}  (rule={rule}, model={ans}, quote={quote!r})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

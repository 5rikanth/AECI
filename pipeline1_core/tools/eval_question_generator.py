#!/usr/bin/env python3
"""
tools/eval_question_generator.py - what questions does the language model write for different emergencies? (needs the real model)

    python tools\\eval_question_generator.py

Runs 6 scripted calls through question_planner + question_generator with the real Qwen2.5-1.5B model and prints, for each, the
generated questions, how many the rule checks accepted, and how many were dropped. Writes eval_data/question_generator_report.md.
Read the questions yourself: a good question is about THIS emergency, one fact, and not already answered.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import question_generator as QG  # noqa: E402
import question_planner as QP  # noqa: E402

D, C = "dispatcher", "caller"
CASES = {
    "Fire, father collapsed": ({"emergency_type": "fire", "hazard_status": {"fire_status": "confirmed"},
                                "affected_people": [{"description": "the caller's father", "conditions": [{"condition": "collapsed"}]}]},
                               [(C, "Ghar mein aag lagi hai aur mere papa behosh ho gaye hain")]),
    "Road accident": ({"emergency_type": "road_accident", "location": "outer ring road near Silk Board"},
                      [(C, "Two cars collided near Silk Board, one driver is bleeding from the head")]),
    "House break-in": ({"emergency_type": "personal_safety"}, [(C, "Someone broke into my house, I am hiding in the bedroom")]),
    "Medical, chest pain": ({"emergency_type": "medical_emergency", "affected_people": [{"description": "the caller's mother"}]},
                            [(C, "Meri mummy ko chest mein bahut dard ho raha hai, woh pasine se bheeg gayi hain")]),
    "Trapped in lift": ({"emergency_type": "accident", "affected_people": [{"description": "the caller", "is_caller": True,
                                                                          "possibly_trapped": {"evidence": "stuck"}}]},
                        [(C, "I am stuck in the lift and it is getting hot and hard to breathe")]),
    "Pizza order (no emergency)": ({"emergency_type": "unknown"}, [(C, "I want to order a pizza")]),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_data/question_generator_report.md")
    a = ap.parse_args(argv)
    import aeci_config as C_
    from emergency_processor import EmergencyExtractor
    print("loading", C_.BASE_LLM, "...")
    model = EmergencyExtractor(C_.BASE_LLM, use_4bit=False)
    lines = ["# Generated dispatcher questions (real model)", ""]
    for name, (final, turns) in CASES.items():
        ts = [{"speaker": s, "text": t} for s, t in turns]
        plan = QP.plan(final, ts)
        raw_before = len(plan.get("next") or [])
        out = QG.augment(plan, model, final, ts)
        lines += [f"## {name}", f"Scenario: {plan.get('scenario')}  | generated: {bool(out.get('generated'))}", ""]
        for q in out.get("next") or []:
            lines.append(f"- [{q.get('origin') or 'rule'}] {q['text']}" + (f"  ({q['hinglish']})" if q.get("hinglish") else ""))
        lines.append("")
    rep = "\n".join(lines)
    print(rep)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

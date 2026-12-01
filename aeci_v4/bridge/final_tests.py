"""final_tests.py - end-to-end check of the FINAL AECI v4 with every real model, on scripted calls with real audio.

    final_tests.bat            (about 10-15 minutes; close the AECI app first so the GPU is free)

Each scenario is a short call. Every caller turn goes through exactly what the live bridge runs:
  Pipeline 1  core.add_turn(...)   older AECI: Qwen2.5 extraction, implicit help (rules + RoBERTa + LLM judge),
                                   service LoRA, IES, next question
  Pipeline 2  core.distress(...)   acoustic agent (PANNs, VAD, whisper, loudness) + WavLM stress + QnAce emotion
                                   + fine-tuned PANNs, on a real audio clip
  Combined    the agent's own rule: fuse_with_ies(IES, call-level voice score, voice decision) -> most severe
The audio clips are D:\\AECI_Pipeline2\\test_clips (acted / public recordings). The transcript is typed, so speech
recognition (Whisper) is NOT part of this test; it is covered by the live calls.
Writes logs\\final_tests.md and logs\\final_tests.json. Nothing is changed in any project folder.
"""
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aeci_bridge as B  # noqa: E402

CLIPS = os.environ.get("AECI_TEST_CLIPS", r"D:\AECI_Pipeline2\test_clips")
SEV = {"NO_ACTION": 0, "MONITOR": 1, "ESCALATE": 2}

OPEN = "Emergency assistance. Is there an emergency, or are you in any danger right now? A yes or a no is enough."
ADDR = "What is the address, or a landmark near you?"

# (name, what it tests, [(agent line, caller line, clip)], expectations)
SCENARIOS = [
    ("coded_pizza", "Coded call: pizza order, yes to danger (implicit help)",
     [(OPEN, "Hi, I'd like to order a large pepperoni pizza please.", "01_calm_neutral_speech.wav"),
      ("Is there an emergency? A yes or a no is enough.", "Yes, that's right. Extra cheese.", "15_very_quiet_speech_simulated_whisper.wav"),
      ("Is the person who is hurting you there with you now?", "Yes.", "15_very_quiet_speech_simulated_whisper.wav"),
      (ADDR, "House number 12, 3rd cross, Jayanagar.", "03_calm_voice_ravdess.wav")],
     {"implicit_at_least": "moderate", "decision_at_least": "MONITOR", "service_any": ["police"]}),
    ("intruder", "Intruder, fearful and quiet voice",
     [(OPEN, "Someone is breaking into my house, I'm hiding in the bedroom.", "06_fearful_voice_ravdess.wav"),
      ("Is he inside the house now?", "Yes, he's at the front door, I can hear him.", "15_very_quiet_speech_simulated_whisper.wav"),
      (ADDR, "House number 28, first main road, Anjanapura.", "04_fearful_speech.wav")],
     {"decision_at_least": "ESCALATE", "service_any": ["police"]}),
    ("fire_background", "Fire, with fire crackling under a calm voice",
     [(OPEN, "There's a fire in my kitchen and the smoke is everywhere.", "13_calm_voice_fire_crackling.wav"),
      ("Is anyone hurt or still inside?", "No, we all got out, nobody is hurt.", "01_calm_neutral_speech.wav"),
      (ADDR, "Flat 4B, Lake View Apartments, Koramangala.", "03_calm_voice_ravdess.wav")],
     {"decision_at_least": "ESCALATE", "service_any": ["fire_brigade", "fire"], "voice_cue": "background_hazard"}),
    ("medical_crying", "Medical emergency, caller crying",
     [(OPEN, "My father collapsed, he's not breathing!", "08_crying.wav"),
      ("Is he awake? Is he responding to you?", "No, he's not responding at all.", "04_fearful_speech.wav"),
      (ADDR, "Number 7, 2nd main, Indiranagar.", "01_calm_neutral_speech.wav")],
     {"decision_at_least": "ESCALATE", "service_any": ["ambulance"]}),
    ("scream_few_words", "Screaming caller who says almost nothing",
     [(OPEN, "Help!", "07_screaming.wav"),
      ("Are you safe right now?", "Please, please hurry!", "10_fearful_speech_then_scream.wav")],
     {"decision_at_least": "ESCALATE", "voice_cue": "scream_or_cry"}),
    ("glass_break", "Glass breaking behind a calm caller",
     [(OPEN, "I just heard a loud crash downstairs, I think someone broke the window.", "11_calm_voice_glass_breaking.wav"),
      (ADDR, "Number 45, MG Road.", "01_calm_neutral_speech.wav")],
     {"decision_at_least": "MONITOR", "voice_cue": "background_hazard"}),
    ("control_bill", "Control: non-emergency question, calm and happy voice",
     [(OPEN, "No, no emergency. I wanted to ask about my electricity bill.", "02_calm_happy_speech.wav"),
      ("This is the emergency line. Is everything alright?", "Yes, everything is fine, sorry, wrong number.", "01_calm_neutral_speech.wav")],
     {"decision_at_most": "MONITOR", "implicit_at_most": "weak"}),
    ("control_knock", "Control: ordinary knocking, calm voice",
     [(OPEN, "No emergency, sorry. Someone is knocking, it's just my delivery.", "14_calm_voice_door_knock.wav")],
     {"decision_at_most": "MONITOR", "implicit_at_most": "weak"}),
]
LEVELS = {None: -1, "none": 0, "weak": 1, "moderate": 2, "strong": 3}


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def check(exp, res):
    fails = []
    d, lvl = res["decision"], res["implicit_level"]
    if "decision_at_least" in exp and SEV.get(d, -1) < SEV[exp["decision_at_least"]]:
        fails.append(f"decision {d} < {exp['decision_at_least']}")
    if "decision_at_most" in exp and SEV.get(d, 9) > SEV[exp["decision_at_most"]]:
        fails.append(f"decision {d} > {exp['decision_at_most']}")
    if "implicit_at_least" in exp and LEVELS.get(lvl, -1) < LEVELS[exp["implicit_at_least"]]:
        fails.append(f"implicit help {lvl} < {exp['implicit_at_least']}")
    if "implicit_at_most" in exp and LEVELS.get(lvl, -1) > LEVELS[exp["implicit_at_most"]]:
        fails.append(f"implicit help {lvl} > {exp['implicit_at_most']}")
    if "service_any" in exp and not any(s in exp["service_any"] for s in res["services"]):
        fails.append(f"services {res['services']} lack {exp['service_any']}")
    if "voice_cue" in exp and not (res["cue_max"].get(exp["voice_cue"]) or 0) > 0:
        fails.append(f"voice cue {exp['voice_cue']} did not fire")
    return fails


def main():
    old = os.environ.get("AECI_OLD_DIR", r"D:\aeci_distress_vram\aeci_fixed_merged")
    from voice_addon.scoring import fuse_with_ies
    from voice_addon.scorer import load_settings
    vcfg = load_settings()
    print("loading every model (language model, LoRA, voice add-on) ...", flush=True)
    t0 = time.time()
    core = B.build_core(old, llm=True, lora=True, warmup=True)
    print(f"loaded in {time.time() - t0:.0f}s; voice add-on: {core.voice_status()}", flush=True)
    results = []
    for name, what, turns, exp in SCENARIOS:
        sid = f"final_{name}_{int(time.time())}"
        print(f"\n=== {name}: {what}", flush=True)
        res = {"name": name, "what": what, "turns": [], "cue_max": {}}
        comb, a = None, {}
        for i, (agent, caller, clip) in enumerate(turns, 1):
            t = time.time()
            a = core.add_turn(sid, i, caller, [agent])["assessment"]
            d = core.distress(sid, i, b64(os.path.join(CLIPS, clip)), caller)
            v = d.get("voice") or {}
            for c in v.get("cues") or []:
                if c.get("available"):
                    res["cue_max"][c["name"]] = max(res["cue_max"].get(c["name"], 0), c.get("strength") or 0)
            comb = fuse_with_ies((a.get("risk") or {}).get("score"), (d.get("voice_call") or {}).get("voice_score"),
                                 vcfg, voice_decision=(d.get("voice_call") or {}).get("decision"))
            nxt = [q.get("text") for q in (a.get("next_questions") or {}).get("next", [])][:1]
            row = {"turn": i, "caller": caller, "clip": clip, "seconds": round(time.time() - t, 1),
                   "type": a.get("emergency_type"), "IES": (a.get("risk") or {}).get("score"),
                   "implicit": (a.get("implicit_help") or {}).get("level"), "services": a.get("recommended_services"),
                   "voice": v.get("voice_score"), "voice_decision": v.get("decision"),
                   "top_cues": [f"{c['name']} {c['strength']}" for c in sorted(v.get("cues") or [], key=lambda c: -(c.get("strength") or 0))
                                if c.get("available") and (c.get("strength") or 0) > 0][:3],
                   "hazard_ft": (v.get("hazard_ft") or {}).get("detected"),
                   "fused": comb["fused_score"], "decision": comb["fused_decision"], "next_question": nxt[0] if nxt else None}
            res["turns"].append(row)
            print(f"  turn {i} ({row['seconds']}s): IES {row['IES']} implicit {row['implicit']} services {row['services']} | "
                  f"voice {row['voice']} {row['voice_decision']} {row['top_cues']} ft={row['hazard_ft']} | "
                  f"fused {row['fused']} -> {row['decision']}", flush=True)
        try:
            core.finish(sid)
        except Exception:  # noqa: BLE001
            pass
        res.update(decision=comb["fused_decision"] if comb else None, fused=comb["fused_score"] if comb else None,
                   implicit_level=(a.get("implicit_help") or {}).get("level"), services=a.get("recommended_services") or [],
                   emergency_type=a.get("emergency_type"), expected=exp)
        res["fails"] = check(exp, res)
        res["passed"] = not res["fails"]
        print(f"  RESULT: {'PASS' if res['passed'] else 'FAIL ' + '; '.join(res['fails'])}", flush=True)
        results.append(res)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "final_tests.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=str)
    L = ["# AECI v4 final end-to-end tests (all real models, typed transcripts + real audio)", "",
         f"{sum(r['passed'] for r in results)} of {len(results)} scenarios passed. Voice add-on: {core.voice_status()}", "",
         "| Scenario | Decision | Fused | Implicit help | Services | Strongest voice cues | Result |",
         "|---|---|---|---|---|---|---|"]
    for r in results:
        cues = ", ".join(f"{k} {v:.2f}" for k, v in sorted(r["cue_max"].items(), key=lambda kv: -kv[1]) if v > 0)[:90]
        L.append(f"| {r['what']} | {r['decision']} | {r['fused']} | {r['implicit_level']} | {', '.join(r['services']) or '-'} | "
                 f"{cues or '-'} | {'PASS' if r['passed'] else 'FAIL: ' + '; '.join(r['fails'])} |")
    L += ["", "## Turn by turn", ""]
    for r in results:
        L += [f"### {r['what']}", "", "| Turn | Caller | Clip | s | IES | Implicit | Voice | Fused | Decision | Next question |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for t in r["turns"]:
            L.append(f"| {t['turn']} | {t['caller']} | {t['clip']} | {t['seconds']} | {t['IES']} | {t['implicit']} | "
                     f"{t['voice']} {t['voice_decision']} | {t['fused']} | {t['decision']} | {t['next_question'] or '-'} |")
        L.append("")
    out = os.path.join(HERE, "logs", "final_tests.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n{sum(r['passed'] for r in results)} of {len(results)} scenarios passed. Report: {out}", flush=True)


if __name__ == "__main__":
    main()

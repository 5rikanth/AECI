"""
Fusion of the voice-model outputs into one voice score and a decision ("action = decision based on model outputs").

Pure functions (no models): easy to test and to explain in the report.

    strength_i in [0, 1]   per cue, from one model output (below)
    voice_score = 100 * (1 - prod_i (1 - weight_i * strength_i))      noisy-OR, same family as the older IES

    decision = ESCALATE  if voice_score >= escalate_at, or a scream / hazard event >= hard_trigger,
                         or stress is above its high-precision threshold AND emotion agrees
               MONITOR   if voice_score >= monitor_at
               NO_ACTION otherwise

Cues (each optional: a cue whose model is unavailable is listed as unavailable and simply contributes nothing):
    vocal_stress       stress model P(stressed), 0 at the model's balanced threshold, 1 at P = 1
    emotion_distress   QnAce P(fear) + P(anger) + 0.5 P(sad), ramped between emotion_ramp
    scream_or_cry      strongest PANNs "distress" sound event (scream, crying, ...)
    background_hazard  strongest PANNs "hazard" sound event (gunshot, glass, alarm, explosion, ...)
    whisper            whisper detector fired (pitch- or level-based)
    loudness_jump      largest 1 s level jump in speech, ramped between loudness_jump_db
Weights, ramps and thresholds are hand-set (config.yaml), not fitted, and are reported with every result.
"""

ESCALATE, MONITOR, NO_ACTION = "ESCALATE", "MONITOR", "NO_ACTION"
ACTIONS = {
    ESCALATE: "Escalate now: treat as a likely emergency, alert the dispatcher and send help to the confirmed location.",
    MONITOR: "Monitor: keep the caller on the line and re-assess on the next turn; prepare to dispatch.",
    NO_ACTION: "No vocal distress detected: continue normal call handling.",
}
CUE_TEXT = {
    "vocal_stress": "stressed voice", "emotion_distress": "fearful / angry / distressed emotion",
    "scream_or_cry": "distressed vocal sound (scream, cry, whimper, groan)", "background_hazard": "dangerous background sound",
    "whisper": "whispering (possibly hiding)", "loudness_jump": "sudden shouting / loudness jump",
}


def ramp(x, lo, hi):
    if x is None:
        return None
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return max(0.0, min(1.0, (float(x) - lo) / (hi - lo)))


def _ok(stage):
    return isinstance(stage, dict) and stage.get("status") == "ok"


def _data(stage):
    return (stage or {}).get("data") if _ok(stage) else None


def extract_cues(stress=None, emotion=None, acoustic=None, cfg=None, hazard_ft=None):
    """Model outputs -> list of cues {name, strength (0..1 or None), weight, detail, available}.
    hazard_ft: optional result of the fine-tuned PANNs detector (hazard_ft.HazardFT.predict). It can only RAISE the
    scream_or_cry / background_hazard cues (the larger of original and fine-tuned score is used), never lower them."""
    fcfg = (cfg or {}).get("fusion", {})
    W = fcfg.get("weights", {})
    cues = []

    def add(name, strength, detail):
        cues.append({"name": name, "label": CUE_TEXT[name], "strength": None if strength is None else round(strength, 4),
                     "weight": float(W.get(name, 0.0)), "detail": detail, "available": strength is not None})

    # stress model
    if _ok(stress):
        p, th = stress["prob"], stress.get("threshold", 0.5)
        add("vocal_stress", ramp(p, th, 1.0), f"P(stressed)={p:.2f} (threshold {th:.2f})")
    else:
        add("vocal_stress", None, f"unavailable: {(stress or {}).get('message', 'not run')}")

    # QnAce emotion
    em = _data(emotion)
    if em and em.get("scores"):
        s = em["scores"]
        d = float(s.get("fear", 0)) + float(s.get("anger", 0)) + 0.5 * float(s.get("sad", 0))
        lo, hi = fcfg.get("emotion_ramp", [0.4, 1.0])
        add("emotion_distress", ramp(d, lo, hi),
            f"fear {s.get('fear', 0):.2f}, anger {s.get('anger', 0):.2f}, sad {s.get('sad', 0):.2f} (top: {em.get('top_label')})")
    else:
        add("emotion_distress", None, f"unavailable: {(emotion or {}).get('message', 'not run')}")

    # acoustic agent (PANNs events, whisper, loudness)
    ac = acoustic if isinstance(acoustic, dict) else {}
    ev = _data(ac.get("events"))
    if ev is not None:
        evs = ev.get("detected_events", []) or []
        for name, cat in (("scream_or_cry", "distress"), ("background_hazard", "hazard")):
            top = max((e for e in evs if e.get("category") == cat), key=lambda e: e.get("score", 0), default=None)
            add(name, float(top["score"]) if top else 0.0,
                f'{top["label"]} p={top["score"]:.2f} at {top.get("start_time")}-{top.get("end_time")} s' if top
                else f"PANNs ran: no {cat} sound")
    else:
        msg = (ac.get("events") or {}).get("message", "acoustic agent not run")
        add("scream_or_cry", None, f"unavailable: {msg}")
        add("background_hazard", None, f"unavailable: {msg}")

    w = ac.get("possible_whisper_combined")
    add("whisper", None if w is None else (1.0 if w else 0.0),
        "unavailable: no speech measured" if w is None else ("whisper detected" if w else "normal voice level"))

    ch = _data(ac.get("speech_change"))
    if ch and ch.get("max_jump_db") is not None:
        lo, hi = fcfg.get("loudness_jump_db", [6.0, 20.0])
        add("loudness_jump", ramp(ch["max_jump_db"], lo, hi), f'largest 1 s level jump {ch["max_jump_db"]} dB')
    else:
        add("loudness_jump", None, "unavailable: not enough speech")
    _add_hazard_ft(cues, hazard_ft)
    return cues


FT_GROUPS = (("scream_or_cry", ("scream_cry",)), ("background_hazard", ("fire", "glass", "siren", "alarm")))
FT_TEXT = {"scream_cry": "scream / cry", "fire": "fire", "glass": "glass breaking", "siren": "siren", "alarm": "alarm"}


def _add_hazard_ft(cues, hazard_ft):
    hf = _data(hazard_ft)
    if hf is None:
        return
    sc, th, tm = hf.get("scores", {}), hf.get("thresholds", {}), hf.get("times", {})
    for name, classes in FT_GROUPS:
        cue = next((c for c in cues if c["name"] == name), None)
        if cue is None:
            continue
        hits = [(c, float(sc[c])) for c in classes if c in sc and float(sc[c]) >= float(th.get(c, 1.0))]
        if not hits:
            if not cue["available"]:                  # original PANNs did not run, the fine-tuned one did: a real 0
                cue.update(strength=0.0, available=True, detail="fine-tuned PANNs ran: nothing above its threshold")
            continue
        c, p = max(hits, key=lambda t: t[1])
        if not cue["available"] or (cue["strength"] or 0.0) < p:
            t = tm.get(c) or ["?", "?"]
            was = f"; original PANNs: {cue['detail']}" if cue["available"] else ""
            cue.update(strength=round(p, 4), available=True,
                       detail=f"fine-tuned PANNs: {FT_TEXT.get(c, c)} p={p:.2f} at {t[0]}-{t[1]} s{was}")


def voice_score(cues):
    prod = 1.0
    for c in cues:
        if c["available"] and c["strength"]:
            prod *= 1.0 - min(1.0, c["weight"] * c["strength"])
    return round(100.0 * (1.0 - prod), 1)


def decide(cues, cfg=None, stress=None):
    dcfg = (cfg or {}).get("decision", {})
    esc, mon, hard = dcfg.get("escalate_at", 60), dcfg.get("monitor_at", 30), dcfg.get("hard_trigger", 0.5)
    score = voice_score(cues)
    by = {c["name"]: c for c in cues}
    triggers = []
    for name in ("scream_or_cry", "background_hazard"):
        c = by.get(name)
        if c and c["available"] and c["strength"] >= hard:
            triggers.append(f"{c['label']}: {c['detail']}")
    emo = by.get("emotion_distress")
    if _ok(stress) and stress.get("strongly_stressed") and emo and emo["available"] and emo["strength"] > 0:
        triggers.append("strongly stressed voice confirmed by emotion model")
    decision = ESCALATE if (score >= esc or triggers) else MONITOR if score >= mon else NO_ACTION
    contrib = sorted([c for c in cues if c["available"] and c["strength"]], key=lambda c: -c["weight"] * c["strength"])
    reasons = [f"{c['label']} ({c['detail']})" for c in contrib[:3]]
    return {
        "decision": decision, "action": ACTIONS[decision], "voice_score": score,
        "triggers": triggers, "reasons": reasons or ["no distress cue fired"],
        "unavailable": [c["name"] for c in cues if not c["available"]],
        "thresholds": {"escalate_at": esc, "monitor_at": mon, "hard_trigger": hard},
        "formula": "voice_score = 100 * (1 - prod(1 - weight * strength)) over available cues",
        "note": "Hand-set weights and thresholds, not calibrated: a decision aid for the dispatcher, not a diagnosis.",
    }


def aggregate_turns(turn_results):
    """Several caller turns -> the call-level decision: the most severe turn wins (distress at any point matters)."""
    order = {NO_ACTION: 0, MONITOR: 1, ESCALATE: 2}
    valid = [t for t in turn_results if t and t.get("decision")]
    if not valid:
        return None
    worst = max(valid, key=lambda t: (order[t["decision"]], t["voice_score"]))
    return dict(worst, turns=len(valid), per_turn_scores=[t["voice_score"] for t in valid])

"""
Integration at the scoring part: Pipeline 2's voice score enters the older Incident Evidence Strength (IES).

The older score is a noisy-OR over grounded evidence:  IES = 100 * (1 - prod(1 - s_i)).
Adding the voice channel as one more (discounted) entry keeps the same mathematics:

    fused = 100 * (1 - (1 - IES/100) * (1 - d * voice/100))         d = integration.voice_discount (0.6)

Decision = the most severe of (Pipeline 1's decision, Pipeline 2's own decision, the fused-score decision).

So: voice evidence can only ADD to the text evidence, a calm voice never lowers a clear verbal report,
and the discount keeps a model-derived channel weaker than an explicit statement (like the older
acoustic "behaviour" cues, which use 0.5).
"""
from .fusion import ESCALATE, MONITOR, NO_ACTION

SEVERITY = {NO_ACTION: 0, MONITOR: 1, ESCALATE: 2}


def most_severe(*decisions):
    ds = [d for d in decisions if d in SEVERITY]
    return max(ds, key=SEVERITY.get) if ds else None


def decision_from_score(score, escalate_at, monitor_at):
    if score is None:
        return None
    return ESCALATE if score >= escalate_at else MONITOR if score >= monitor_at else NO_ACTION


def fuse_with_ies(ies, voice, cfg=None, voice_decision=None):
    icfg = (cfg or {}).get("integration", {})
    d = float(icfg.get("voice_discount", 0.6))
    esc, mon = icfg.get("escalate_at", 50), icfg.get("monitor_at", 25)
    ies_v = None if ies is None else max(0.0, min(100.0, float(ies)))
    voice_v = None if voice is None else max(0.0, min(100.0, float(voice)))
    if ies_v is None and voice_v is None:
        fused = None
    else:
        fused = 100.0 * (1.0 - (1.0 - (ies_v or 0.0) / 100.0) * (1.0 - d * (voice_v or 0.0) / 100.0))
        fused = round(fused, 1)
    return {
        "pipeline1_ies": ies_v, "voice_score": voice_v, "voice_discount": d, "fused_score": fused,
        "pipeline1_decision": decision_from_score(ies_v, esc, mon),
        "fused_score_decision": decision_from_score(fused, esc, mon),
        # the call-level decision: the most severe of Pipeline 1, Pipeline 2 and the fused score, so a clear verbal
        # report and a clearly distressed voice can each escalate on their own (the score alone discounts the voice)
        "fused_decision": most_severe(decision_from_score(ies_v, esc, mon), voice_decision,
                                      decision_from_score(fused, esc, mon)),
        "voice_added_points": None if fused is None else round(fused - (ies_v or 0.0), 1),
        "formula": "fused = 100 * (1 - (1 - IES/100) * (1 - d * voice/100))",
        "thresholds": {"escalate_at": esc, "monitor_at": mon},
    }

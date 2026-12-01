"""
risk_scoring.py

COMPOSITE RISK CONFIDENCE SCORE (CRCS), 0-100.

What it is: a deterministic, auditable weighted sum of how strongly each
evidence channel (text, acoustic, conversational, implicit help-seeking,
ASR reliability, protocol match) currently supports elevated risk on this
call. It is meant to steer the dispatcher's attention.

What it is NOT: a probability that an emergency is occurring, a severity
grade, or a calibrated risk estimate. No part of it has been fitted to
labelled outcomes. Treat 70 as "several channels corroborate", not as
"70 % likely".

    CRCS = sum_i  w_i * s_i  /  sum_{i available} w_i

    s_i  = component score 0-100 (below), None if the component could not
           run (model missing, stage error, no transcript...)
    w_i  = aeci_config.RISK_WEIGHTS (sum to 1.0)

Components with s_i = None are LEFT OUT and the remaining weights are
renormalised; they are NOT scored as 0, because "PANNs failed" is not
"no acoustic risk". How much of the intended evidence was actually
available is reported separately:

    Evidence Coverage = sum_i w_i * coverage_i        (0-100 %)

where coverage_i is 1 for a fully-available component, 0 for a missing one,
and in between for a partially-available one (e.g. acoustic ran VAD and
dBFS but PANNs was unavailable).

Inside a component, cue strengths are combined with
    max_plus_corroboration:  min(100, max_k c_k + BONUS * sum_{k != max} c_k / 100)
so one strong cue (a gunshot) is not averaged away by absent cues, and
each additional cue adds a bounded amount.
"""

import math

import aeci_config as C

COMPONENT_LABELS = {
    "text": "Textual / Emergency Intent",
    "acoustic": "Acoustic Evidence",
    "conversation": "Conversational Cues",
    "implicit_help": "Implicit Help-Seeking",
    "asr": "ASR Reliability",
    "protocol": "Protocol / Context",
}
SCORE_NAME = "Composite Risk Confidence Score"
SCORE_DISCLAIMER = ("Weighted strength of the evidence detected on this call, 0-100. "
                    "Not a probability of an emergency and not statistically calibrated. "
                    "The dispatcher makes the decision.")


def validate_weights(weights=None):
    w = weights or C.RISK_WEIGHTS
    missing = set(COMPONENT_LABELS) - set(w)
    if missing:
        raise ValueError(f"RISK_WEIGHTS missing components: {sorted(missing)}")
    if any(v < 0 for v in w.values()):
        raise ValueError("RISK_WEIGHTS must be non-negative")
    total = sum(w.values())
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError(f"RISK_WEIGHTS must sum to 1.0 (got {total:.4f})")
    return w


validate_weights()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def linmap(value, at0, at100):
    """Linear map to 0..100 (works for increasing or decreasing scales)."""
    if value is None:
        return None
    frac = (value - at0) / (at100 - at0)
    return round(100.0 * min(1.0, max(0.0, frac)), 1)


def aggregate(cues, method=None, subweights=None):
    """cues: list of (name, strength 0-100 or None). Returns (score, explanation)."""
    method = method or C.SUBSCORE_AGGREGATION
    avail = [(n, s) for n, s in cues if s is not None]
    if not avail:
        return None, "no sub-evidence available"
    if method == "weighted_mean" and subweights:
        wsum = sum(subweights.get(n, 0) for n, _ in avail)
        if wsum <= 0:
            return 0.0, "weighted_mean: zero weight"
        score = sum(subweights.get(n, 0) * s for n, s in avail) / wsum
        return round(score, 1), "weighted mean of available sub-scores"
    strengths = sorted((s for _, s in avail), reverse=True)
    top = strengths[0]
    bonus = C.CORROBORATION_BONUS * sum(strengths[1:]) / 100.0
    score = min(100.0, top + bonus)
    return round(score, 1), (f"max {top:.0f} + corroboration {bonus:.1f}" if bonus else f"max {top:.0f}")


def _comp(status, score=None, coverage=0.0, explanation="", subscores=None, message=None):
    return {"status": status, "score": None if score is None else round(float(score), 1),
            "coverage": round(float(coverage), 3), "explanation": explanation,
            "subscores": subscores or [], "message": message}


def _stage_data(stage):
    if isinstance(stage, dict) and stage.get("status") == "ok":
        return stage.get("data")
    return None


# --------------------------------------------------------------------------
# component scorers
# --------------------------------------------------------------------------

SEV_ORDER = {"unknown": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def score_text(transcript, extraction_stage, service_stage):
    if not (transcript or "").strip():
        return _comp("unavailable", message="No transcript (silent call, or ASR produced no text).")
    ex = _stage_data(extraction_stage)
    if ex is None:
        st = (extraction_stage or {}).get("status", "unavailable")
        return _comp(st if st in ("error", "unavailable", "skipped") else "unavailable",
                     message=(extraction_stage or {}).get("message", "Extractor did not run."))
    if ex.get("_parse_error"):
        return _comp("error", message="Extractor output was not valid JSON (see debug panel).")
    sev = ex.get("severity", "unknown")
    svc = _stage_data(service_stage) or {}
    adj = svc.get("severity_adjustment")
    if adj and SEV_ORDER.get(adj, 0) > SEV_ORDER.get(sev, 0):
        sev_used, sev_src = adj, "service-agent correction"
    else:
        sev_used, sev_src = sev, "extractor"
    subs = []
    if sev_used in C.SEVERITY_POINTS:
        subs.append(("severity", C.SEVERITY_POINTS[sev_used], f"stated severity '{sev_used}' ({sev_src})"))
    elif ex.get("emergency_type") not in (None, "unknown", "other", "unknown_other"):
        subs.append(("emergency_type_only", C.TYPE_ONLY_POINTS,
                     f"type '{ex.get('emergency_type')}' stated, severity unclear"))
    else:
        subs.append(("no_emergency_content", 0.0, "no emergency type or severity stated"))
    if ex.get("injuries"):
        subs.append(("injuries_reported", C.INJURY_CUE_POINTS, f"injuries: {ex.get('injuries')}"))
    score, how = aggregate([(n, s) for n, s, _ in subs])
    return _comp("ok", score, 1.0, how, [{"name": n, "score": s, "detail": d} for n, s, d in subs])


def _capped(strength, cue):
    """Scale a 0-100 cue strength into 0..ACOUSTIC_CUE_CAPS[cue]."""
    if strength is None:
        return None
    return round(strength * C.ACOUSTIC_CUE_CAPS.get(cue, 100.0) / 100.0, 1)


def score_acoustic(acoustic):
    if not acoustic:
        return _comp("unavailable", message="Acoustic agent did not run.")
    subs, cov = [], 0.0
    sw = C.ACOUSTIC_SUBWEIGHTS

    ev = _stage_data(acoustic.get("events"))
    if ev is not None:
        d_ev = [e for e in ev.get("detected_events", []) if e["category"] == "distress"]
        h_ev = [e for e in ev.get("detected_events", []) if e["category"] == "hazard"]
        top_d = max(d_ev, key=lambda e: e["score"], default=None)
        top_h = max(h_ev, key=lambda e: e["score"], default=None)
        subs.append(("distress_event", round(100 * top_d["score"], 1) if top_d else 0.0,
                     (f'{top_d["label"]} p={top_d["score"]:.2f} at {top_d["start_time"]}-{top_d["end_time"]}s'
                      if top_d else "PANNs ran: no distress sound above threshold")))
        subs.append(("hazard_event", round(100 * top_h["score"], 1) if top_h else 0.0,
                     (f'{top_h["label"]} p={top_h["score"]:.2f} at {top_h["start_time"]}-{top_h["end_time"]}s'
                      if top_h else "PANNs ran: no hazard sound above threshold")))
        cov += sw["distress_event"] + sw["hazard_event"]
    else:
        msg = (acoustic.get("events") or {}).get("message", "PANNs did not run")
        subs.append(("distress_event", None, f"UNAVAILABLE: {msg}"))
        subs.append(("hazard_event", None, f"UNAVAILABLE: {msg}"))

    vol = _stage_data(acoustic.get("volume"))
    if vol is not None and vol.get("active_speech_dbfs") is not None:
        s = _capped(linmap(vol["active_speech_dbfs"], *C.WHISPER_MAP_DBFS), "whisper")
        subs.append(("whisper", s, f'active speech level {vol["active_speech_dbfs"]} dBFS ({vol["method"]})'))
        cov += sw["whisper"]
    elif vol is not None:
        subs.append(("whisper", None, "no speech to measure"))
        cov += sw["whisper"]          # it ran; the cue simply does not apply
    else:
        subs.append(("whisper", None, "UNAVAILABLE: volume analysis failed"))

    sil = _stage_data(acoustic.get("silence"))
    if sil is not None:
        if sil.get("num_speech_segments", 0) >= 2:
            lp = sil.get("longest_pause_s", 0.0) or 0.0
            if lp < C.LONG_PAUSE_S:
                # the VAD agent itself does not call this a long pause: an ordinary gap between phrases is not a cue
                subs.append(("long_pause", 0.0, f"longest pause between speech {lp}s is below the {C.LONG_PAUSE_S}s long-pause threshold"))
            else:
                s = _capped(linmap(lp, *C.PAUSE_MAP_S), "long_pause")
                subs.append(("long_pause", s, f'longest pause between speech {lp}s'))
        else:
            subs.append(("long_pause", 0.0 if sil.get("num_speech_segments") == 1 else None,
                         "fewer than two speech segments -- no between-speech pause"))
        cov += sw["long_pause"]
    else:
        subs.append(("long_pause", None, "UNAVAILABLE: VAD failed"))

    ch = _stage_data(acoustic.get("speech_change"))
    if ch is not None and ch.get("max_jump_db") is not None:
        s = _capped(linmap(ch["max_jump_db"], *C.SPEECH_CHANGE_MAP_DB), "speech_change")
        subs.append(("speech_change", s, f'largest 1 s level jump {ch["max_jump_db"]} dB (energy only)'))
        cov += sw["speech_change"]
    elif ch is not None:
        subs.append(("speech_change", None, ch.get("note", "not enough speech")))
        cov += sw["speech_change"]
    elif (acoustic.get("speech_change") or {}).get("status") == "not_applicable":
        subs.append(("speech_change", None, acoustic["speech_change"].get("message", "not applicable")))
        cov += sw["speech_change"]      # it ran; nothing to measure
    else:
        subs.append(("speech_change", None, "UNAVAILABLE: " + (acoustic.get("speech_change") or {}).get("message", "")))

    cov = cov / sum(sw.values())
    score, how = aggregate([(n, s) for n, s, _ in subs], subweights=sw)
    if score is None:
        return _comp("unavailable", coverage=0.0, message="No acoustic sub-analysis produced a value.",
                     subscores=[{"name": n, "score": s, "detail": d} for n, s, d in subs])
    return _comp("ok", score, cov, how, [{"name": n, "score": s, "detail": d} for n, s, d in subs],
                 message=None if cov >= 0.999 else "Partial: some acoustic analyses unavailable (coverage reduced).")


def _score_cue_component(name, conversation_stage, cue_key, transcript_required=True, transcript=""):
    conv = _stage_data(conversation_stage)
    if conv is None:
        return _comp((conversation_stage or {}).get("status", "unavailable"),
                     message=(conversation_stage or {}).get("message", "Conversation agent did not run."))
    shares = C.COMPONENT_EVIDENCE_SHARES[name]
    llm_ok = (conv.get("llm") or {}).get("status") == "ok"
    cov = shares["deterministic"] + (shares["llm"] if llm_ok else 0.0)
    cues = conv.get(cue_key, [])
    if transcript_required and not (transcript or "").strip() and not cues:
        return _comp("unavailable", message="No transcript to analyse.")
    subs = [{"name": c["cue"], "score": float(c["strength"]),
             "detail": (c["evidence"] if isinstance(c["evidence"], str) else "; ".join(map(str, c["evidence"])))
             + (f' -- {c["detail"]}' if c.get("detail") else "")} for c in cues]
    if not subs:
        return _comp("ok", 0.0, cov, "no cues detected", [],
                     message=None if llm_ok else "LLM cue layer unavailable -- deterministic cues only.")
    score, how = aggregate([(s["name"], s["score"]) for s in subs])
    return _comp("ok", score, cov, how, subs,
                 message=None if llm_ok else "LLM cue layer unavailable -- deterministic cues only.")


def score_conversation(conversation_stage, transcript):
    return _score_cue_component("conversation", conversation_stage, "conversation_cues", True, transcript)


def score_implicit(conversation_stage, transcript):
    # silent-call pattern works without a transcript, so transcript not required
    return _score_cue_component("implicit_help", conversation_stage, "implicit_cues", False, transcript)


def _loop_factor(words):
    for i in range(len(words) - 3):
        if len(set(words[i:i + 4])) == 1:
            return 0.5, f'"{words[i]}" repeated 4+ times in a row (possible ASR loop)'
    tri = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    for t in set(tri):
        if tri.count(t) >= 3:
            return 0.5, f'"{t}" repeated 3+ times (possible ASR loop)'
    return 1.0, None


def score_asr(asr_stage, silence_stage=None):
    asr = _stage_data(asr_stage)
    if asr is None:
        return _comp((asr_stage or {}).get("status", "unavailable"),
                     message=(asr_stage or {}).get("message", "ASR did not run."))
    tc = asr.get("token_confidence") or {}
    if tc.get("status") == "ok":
        d = tc["data"]
        s = 100.0 * d["mean_prob"]
        return _comp("ok", s, 1.0, "mean token probability x 100 (model logits)",
                     [{"name": "mean_token_prob", "score": round(s, 1),
                       "detail": f'{d["n_tokens"]} tokens, min {d["min_prob"]}, '
                                 f'{d["low_conf_fraction"]*100:.0f}% below {d["low_threshold"]}'}])
    text = (asr.get("text") or "").strip()
    words = text.split()
    sil = _stage_data(silence_stage)
    speech_s = sil.get("speech_duration_s") if sil else None
    if not words:
        if speech_s is not None and speech_s >= 1.0:
            return _comp("ok", 0.0, 1.0, "proxy: VAD heard speech but ASR returned nothing",
                         [{"name": "transcript_present", "score": 0.0, "detail": f"{speech_s}s speech, 0 words"}])
        return _comp("not_applicable", message="No speech and no transcript -- ASR reliability not applicable.")
    subs = []
    if speech_s is None:
        return _comp("ok", 50.0, 0.5, "proxy with VAD unavailable: transcript present, cannot check rate",
                     [{"name": "transcript_present", "score": 50.0, "detail": f"{len(words)} words; VAD unavailable"}])
    dur_f = min(1.0, speech_s / C.ASR_MIN_SPEECH_S)
    wps = len(words) / speech_s if speech_s > 0 else float("inf")
    lo, hi = C.ASR_PLAUSIBLE_WPS
    lo0, hi0 = C.ASR_IMPLAUSIBLE_WPS
    if lo <= wps <= hi:
        rate_f = 1.0
    elif wps < lo:
        rate_f = 0.4 + 0.6 * max(0.0, (wps - lo0) / (lo - lo0)) if wps > lo0 else 0.4
    else:
        rate_f = 0.4 + 0.6 * max(0.0, (hi0 - wps) / (hi0 - hi)) if wps < hi0 else 0.4
    loop_f, loop_note = _loop_factor([w.lower() for w in words])
    s = 100.0 * dur_f * rate_f * loop_f
    subs = [
        {"name": "speech_duration_factor", "score": round(100 * dur_f, 1), "detail": f"{speech_s}s VAD speech"},
        {"name": "word_rate_factor", "score": round(100 * rate_f, 1),
         "detail": f"{wps:.2f} words/s of speech (plausible {lo}-{hi})"},
        {"name": "loop_factor", "score": round(100 * loop_f, 1), "detail": loop_note or "no repetition loop"},
    ]
    why = tc.get("message") or "token confidence unavailable"
    return _comp("ok", s, 1.0, "proxy = 100 x duration x rate x loop factors (no model confidence exposed)",
                 subs, message=f"ASR Reliability is a PROXY: {why}")


def score_protocol(protocol_stage):
    p = _stage_data(protocol_stage)
    if p is None:
        return _comp((protocol_stage or {}).get("status", "unavailable"),
                     message=(protocol_stage or {}).get("message", "Protocol retrieval did not run."))
    matches = p.get("matches", [])
    if not matches:
        return _comp("ok", 0.0, 1.0, "no protocol matched", [])
    from rag_retriever import PRIORITY_POINTS
    subs = [{"name": m["protocol_id"], "score": round(PRIORITY_POINTS.get(m["priority"], 0) * m["match_strength"], 1),
             "detail": f'{m["title"]} [{m["priority"]}, {m["match_type"]}'
                       + (f': {", ".join(m["matched_keywords"])}' if m["matched_keywords"] else "") + "]"}
            for m in matches]
    best = max(subs, key=lambda s: s["score"])
    return _comp("ok", best["score"], 1.0, "priority points x match strength of best-matching protocol", subs)


# --------------------------------------------------------------------------
# composite
# --------------------------------------------------------------------------

def band(score):
    for lo, name in C.SCORE_BANDS:
        if score is not None and score >= lo:
            return name
    return "n/a"


def composite(components, weights=None):
    w = validate_weights(weights)
    avail = {k: c for k, c in components.items() if c["status"] == "ok" and c["score"] is not None}
    w_avail = sum(w[k] for k in avail)
    rows = []
    for k in COMPONENT_LABELS:
        c = components.get(k) or _comp("unavailable", message="not computed")
        used = k in avail
        contrib = (w[k] * c["score"] / w_avail) if used and w_avail > 0 else None
        rows.append({
            "component": k, "label": COMPONENT_LABELS[k], "weight": w[k],
            "effective_weight": round(w[k] / w_avail, 4) if used and w_avail > 0 else 0.0,
            "score": c["score"], "status": c["status"], "coverage": c["coverage"] if used else 0.0,
            "raw_contribution": round(w[k] * c["score"], 2) if used else None,
            "contribution": round(contrib, 2) if contrib is not None else None,
            "explanation": c["explanation"], "message": c.get("message"),
        })
    if w_avail <= 0:
        return {"name": SCORE_NAME, "score": None, "band": "insufficient evidence", "evidence_coverage": 0.0,
                "rows": rows, "low_coverage": True, "disclaimer": SCORE_DISCLAIMER,
                "formula": "no component available", "renormalized": True}
    score = sum(w[k] * avail[k]["score"] for k in avail) / w_avail
    coverage = sum(w[k] * (components[k]["coverage"] if k in avail else 0.0) for k in COMPONENT_LABELS)
    unnorm = sum(w[k] * avail[k]["score"] for k in avail)
    return {
        "name": SCORE_NAME,
        "score": round(score, 1),
        "band": band(score),
        "evidence_coverage": round(100 * coverage, 1),
        "low_coverage": coverage < C.MIN_COVERAGE_WARN,
        "score_if_missing_counted_as_zero": round(unnorm, 1),
        "renormalized": w_avail < 0.999,
        "available_weight": round(w_avail, 3),
        "rows": rows,
        "formula": "CRCS = sum(w_i * s_i) / sum(w_i over available components)",
        "disclaimer": SCORE_DISCLAIMER,
        "weights": dict(w),
        "aggregation": C.SUBSCORE_AGGREGATION,
    }


def implicit_reconciliation(components, ih):
    """Explain, from the SAME objects that were scored/displayed, why the CRCS "Implicit Help-Seeking" component and
    the contextual detector's own 0-100 score can differ (e.g. 30 vs 68). Pure; changes no score.

      * CRCS component  = aggregate() over the auditable cues the conversation agent projected into the channel
                          (max + corroboration bonus of cue strengths). Optional LLM judgement is never projected.
      * detector score  = 1 - prod(1 - w) over ALL detector signals (incl. the optional Stage-2 LLM judge); display only.
    Neither is a probability."""
    comp = (components or {}).get("implicit_help") or {}
    basis = [{"cue": x.get("name"), "strength": x.get("score")} for x in comp.get("subscores") or []]
    ih = ih or {}
    csc, dsc = comp.get("score"), ih.get("implicit_help_score")
    stage2 = (ih.get("stage2") or {})
    why = ("CRCS component and detector score are different aggregations of different evidence sets: the component "
           "uses only the auditable rule cues projected into CRCS (strength max + corroboration), the detector adds "
           "every signal it found (1-prod(1-w)) and, if it ran, an optional LLM Stage-2 judgement that never enters CRCS.")
    if csc in (None, 0, 0.0) and (dsc or 0) == 0:
        why = "No implicit-help evidence in either: CRCS component 0 and detector 0."
    elif csc not in (None,) and dsc is not None and csc != dsc:
        why += f" Here: CRCS component {csc} vs detector {dsc}."
    return {"crcs_component_score": csc, "crcs_component_basis": basis, "detector_score": dsc,
            "detector_level": ih.get("level"), "detector_signals": ih.get("signals") or [],
            "detector_stage2": stage2.get("judgement") or stage2.get("status"),
            "ordinary_incident_report": bool(ih.get("ordinary_incident_report")),
            "explanation": why, "not_a_probability": True}


def compute(transcript, extraction_stage, service_stage, acoustic, conversation_stage, asr_stage,
            protocol_stage, weights=None):
    """All-in-one: component scores + composite. Pure function of stage outputs."""
    silence_stage = (acoustic or {}).get("silence")
    comps = {
        "text": score_text(transcript, extraction_stage, service_stage),
        "acoustic": score_acoustic(acoustic),
        "conversation": score_conversation(conversation_stage, transcript),
        "implicit_help": score_implicit(conversation_stage, transcript),
        "asr": score_asr(asr_stage, silence_stage),
        "protocol": score_protocol(protocol_stage),
    }
    return {"components": comps, "composite": composite(comps, weights)}


def format_table(result):
    """Plain-text contribution table (CLI, logs, report appendix)."""
    comp = result["composite"]
    if comp.get("version") == CRCS_VERSION:
        m = comp["measurements"]
        lines = [f'Incident Evidence Strength: {comp["score"]} / 100 ({comp["band"]}); measurement coverage {comp["evidence_coverage"]}%',
                 f'Extraction Confidence: {m["extraction_confidence"]["score"]} / 100 ({m["extraction_confidence"]["band"]})',
                 f'Severity: {m["severity"]["value"]} (independent)', "", f'{"ID":4s} {"Strength":>8s} {"Points":>7s}  Fact']
        for e in comp["ledger"]:
            lines.append(f'{e["id"]:4s} {e["strength"]:8.2f} {e["attribution_points"]:7.1f}  {e["fact"]}')
        lines.append("-" * 60)
        lines.append(f'{"IES":4s} {"":8s} {comp["score"]:7}  {comp["formula"]}')
        for x in comp["excluded_components"]:
            lines.append(f'excluded: {x["component"]} [{x["status"]}] {x["reason"]}')
        lines.append(comp["disclaimer"])
        return "\n".join(lines)
    lines = [f'{comp["name"]}: {comp["score"]} / 100  ({comp["band"]})',
             f'Evidence coverage: {comp["evidence_coverage"]}%' + ("  [LOW COVERAGE]" if comp["low_coverage"] else ""),
             "", f'{"Component":28s} {"Weight":>6s} {"Score":>6s} {"Contrib":>8s}  Status']
    for r in comp["rows"]:
        sc = "-" if r["score"] is None else f'{r["score"]:.0f}'
        ct = "-" if r["contribution"] is None else f'{r["contribution"]:.1f}'
        lines.append(f'{r["label"]:28s} {r["weight"]*100:5.0f}% {sc:>6s} {ct:>8s}  {r["status"]}')
    lines.append("-" * 60)
    lines.append(f'{"Total":28s} {"":6s} {"":6s} {comp["score"] if comp["score"] is not None else "-":>8}')
    if comp.get("renormalized"):
        lines.append(f'(weights renormalised over available components = {comp["available_weight"]*100:.0f}% of total; '
                     f'missing counted as 0 would give {comp["score_if_missing_counted_as_zero"]})')
    lines.append(comp["disclaimer"])
    return "\n".join(lines)


# ==========================================================================
# CRCS v2 -- three separate measurements
#   1. Incident Evidence Strength  (IES)  how strongly GROUNDED, de-duplicated evidence supports an incident
#   2. Extraction Confidence       (EC)   how reliably AECI extracted and attributed that information
#   3. Severity                           the existing rule-based call-type urgency, passed through, never altered
#
# IES  = 100 * (1 - prod_i (1 - s_i))    over a fact-level evidence ledger (noisy-OR; s_i from aeci_config.EVIDENCE_STRENGTH)
#   * only grounded facts enter the ledger; the same fact stated twice, or re-stated by another agent, enters ONCE
#   * a detector that found nothing, an unavailable detector, and a non-applicable channel all contribute nothing to IES
#     and are NOT counted as evidence against the incident (they differ only in how they are REPORTED)
#   * ASR reliability and protocol retrieval are never evidence: ASR feeds EC per fact, protocols are metadata
# EC   = weighted mean of the applicable components (fact confidence uses the ASR reliability of each fact's OWN turn)
# Neither number is a probability and neither is calibrated; both are heuristic indicators.
# ==========================================================================
import math
import re as _re

import incident_facts as _IF

CRCS_VERSION = 2
SEVERITY_LABEL = {"unknown": "Unknown", "low": "Low", "medium": "Moderate", "high": "High", "critical": "Critical"}
CHANNELS = {"text": "Caller-stated facts (grounded)", "acoustic": "Acoustic corroboration",
            "conversation": "Conversational cues", "implicit_help": "Implicit help-seeking cues"}
IES_FORMULA = "IES = 100 x (1 - prod_i(1 - s_i)) over the de-duplicated, grounded evidence ledger (noisy-OR; heuristic, not a probability)"
EC_FORMULA = ("EC = 100 x sum(w_k * c_k) / sum(w_k over applicable components); fact_confidence uses each fact's own source-turn "
              "ASR reliability")


def _band_of(score, bands):
    for lo, name in bands:
        if score is not None and score >= lo:
            return name
    return "Insufficient"


def _toks(text):
    return {t for t, _, _ in _IF.tokens(text or "") if len(t) > 1}


def _overlap(a, b):
    ta, tb = _toks(a), _toks(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _strongest_concept(label):
    cs = [c for c, pol in _IF.concepts_in(label).items() if c in _IF.CLAIM_CONCEPTS and pol != "negated"]
    return max(cs, key=lambda c: C.EVIDENCE_STRENGTH.get(c, 0), default=None)


class _Ledger:
    """De-duplicating evidence ledger. add() returns the entry, or None when the fact is already present."""

    def __init__(self, transcript=None):
        self.entries, self.duplicates, self.rejected, self.excluded_cues = [], [], [], []
        turns = _IF.normalise_turns(_IF.parse_transcript(transcript or ""))
        self.caller = [t for t in turns if t["speaker"] == "caller"]
        self.dispatcher = [dict(t, speaker="caller") for t in turns if t["speaker"] == "dispatcher"]

    def reject(self, channel, fact, reason, source="", evidence=None):
        self.rejected.append({"channel": channel, "fact": fact, "reason": reason, "source": source, "evidence": evidence})

    def add(self, channel, kind, concept, strength, subject=None, fact=None, evidence=None, turn=None, hedged=False,
            source="", dedupe_key=None, detail=None):
        strength = max(0.0, min(0.99, float(strength) * (C.HEDGED_FACTOR if hedged else 1.0)))
        if strength <= 0:
            return None
        if isinstance(evidence, str) and evidence.strip() and channel in ("text", "conversation", "implicit_help") and self.caller:
            # dispatcher words are never caller evidence: a quote must lie in a CALLER turn
            if not _IF.ground_quote(evidence, self.caller)["verified"] and kind != "cue":
                self.reject(channel, fact or concept, "quoted evidence is not inside any caller turn", source, evidence)
                return None
            if kind == "cue" and not _IF.ground_quote(evidence, self.caller)["verified"] \
                    and _IF.ground_quote(evidence, self.dispatcher)["verified"]:
                self.reject(channel, fact or concept, "the text is a dispatcher turn, not caller evidence", source, evidence)
                return None
        key = dedupe_key or f"{channel}|{subject}|{concept}"
        rec = {"channel": channel, "kind": kind, "concept": concept, "subject": subject, "fact": fact or concept,
               "strength": round(strength, 4), "hedged": hedged, "turn": turn, "evidence": evidence, "source": source,
               "dedupe_key": key, "detail": detail}
        for e in self.entries:
            same_key = e["dedupe_key"] == key
            # a SECONDARY restatement (service summary, conversational cue) of text already counted is a duplicate;
            # two different people who happen to share a quoted phrase are not
            same_text = kind in ("service_need", "cue") and bool(evidence) and bool(e.get("evidence")) \
                and _overlap(evidence, e["evidence"]) >= 0.6
            if same_key or same_text:
                self.duplicates.append({"dropped": f"{channel}:{rec['fact']}", "source": source, "duplicate_of": e["id"],
                                        "reason": "same dedupe key" if same_key else "same transcript evidence already counted"})
                if same_key and rec["strength"] > e["strength"] and e["channel"] == channel:
                    e.update(strength=rec["strength"], hedged=hedged, evidence=evidence or e["evidence"])
                return None
        rec["id"] = f"E{len(self.entries) + 1}"
        self.entries.append(rec)
        return rec


def _text_entries(led, facts, transcript):
    """Grounded caller facts -> ledger. Returns the text-channel status."""
    if not (transcript or "").strip():
        return "not_applicable", "No transcript (silent call or ASR produced no text)."
    people = facts.get("affected_people")
    S = C.EVIDENCE_STRENGTH
    if isinstance(people, list):
        hz = facts.get("hazard_status") or {}
        for p in people:
            who = p.get("description") or p.get("role") or "person"
            for c in p.get("conditions") or []:
                concept = _strongest_concept(c.get("condition", ""))
                if concept is None:         # conscious / talking: status information, not emergency evidence
                    continue
                # a quote that merely EXISTS in the transcript does not prove the claim: re-read it in the caller's full
                # sentence ("mujhe nahi pata ki usko chot lagi hai ya nahi" supports no injury)
                if led.caller and c.get("evidence"):
                    g = _IF.ground_quote(c["evidence"], led.caller)
                    ok, _a, why = (_IF.condition_supported(c["condition"], c["evidence"], g["source_text"], g["span"])
                                   if g["verified"] else (False, None, "evidence not found in any caller turn"))
                    if not ok:
                        led.reject("text", f"{who}: {c['condition']}", why, "incident_facts.reconcile_incident", c.get("evidence"))
                        continue
                led.add("text", "condition", concept, S[concept], subject=p.get("id") or who,
                        fact=f"{who}: {c['condition']}", evidence=c.get("evidence"), turn=c.get("source_turn"),
                        hedged=c.get("attribution") == "uncertain", source="incident_facts.reconcile_incident",
                        dedupe_key=f"person:{p.get('identity_key') or p.get('id')}|{concept}")
            if p.get("possibly_trapped") and led.caller and (p["possibly_trapped"] or {}).get("evidence"):
                g = _IF.ground_quote(p["possibly_trapped"]["evidence"], led.caller)
                if not g["verified"] or _IF._ctx_polarity(p["possibly_trapped"]["evidence"], g["source_text"], g["span"]).get("trapped") != "present":
                    led.reject("text", f"{who}: unable to get out", "entrapment wording is not a stated fact in the caller's sentence",
                               "incident_facts.reconcile_incident", p["possibly_trapped"].get("evidence"))
                    continue
            if p.get("possibly_trapped"):
                led.add("text", "entrapment", "trapped", S["trapped"], subject=p.get("id") or who,
                        fact=f"{who}: unable to get out" + (" (door jammed)" if p.get("entrapment_reason") else ""),
                        evidence=(p["possibly_trapped"] or {}).get("evidence"), turn=p.get("entrapment_source_turn"),
                        source="incident_facts.reconcile_incident", dedupe_key=f"person:{p.get('identity_key') or p.get('id')}|trapped")
        fs = hz.get("fire_status")
        if fs == "confirmed" and led.caller and _IF.hazard_status(led.caller)["fire_status"] != "confirmed":
            led.reject("text", "fire reported by caller", "re-reading the caller's words does not confirm a fire (smoke / negated flames / unsure)",
                       "incident_facts.hazard_status", hz.get("evidence"))
            fs = "unconfirmed" if hz.get("smoke") else None
        if fs == "confirmed":
            led.add("text", "hazard", "fire_confirmed", S["fire_confirmed"], subject="incident", fact="fire reported by caller",
                    evidence=hz.get("evidence"), turn=hz.get("source_turn"), source="incident_facts.hazard_status",
                    dedupe_key="hazard|fire")
        elif fs in ("unconfirmed", "smoke_only", "uncertain"):
            led.add("text", "hazard", "smoke_unconfirmed", S["smoke_unconfirmed"], subject="incident",
                    fact="smoke reported, fire not confirmed", evidence=hz.get("evidence"), turn=hz.get("source_turn"),
                    source="incident_facts.hazard_status", dedupe_key="hazard|smoke")
        for s in facts.get("required_services") or []:
            if not s.get("evidence_verified"):
                continue
            nm = s.get("service")
            k = "crime_or_threat" if nm == "police" else "service_need"
            led.add("text", "service_need", k, S[k], subject="incident", fact=f"{nm} need: {s.get('reason') or ''}".strip(),
                    evidence=s.get("evidence"), turn=s.get("source_turn"), source="service recommendation (evidence-linked)",
                    dedupe_key=f"service|{nm}")
        et = facts.get("emergency_type")
        setting = (hz.get("setting") if hz else None) or _IF.incident_setting(transcript)
        if et not in (None, "unknown", "other", "unknown_other") and (setting != "unknown" or led.entries):
            ct = [t for t in _IF.caller_turns(_IF.parse_transcript(transcript))] or [{"turn": 1, "text": transcript}]
            first = next((t for t in ct if _IF.incident_setting(t["text"]) != "unknown"), ct[0])
            led.add("text", "incident_report", "incident_report", S["incident_report"], subject="incident",
                    fact=f"{et} reported by caller", evidence=first["text"], turn=first.get("turn"),
                    source="incident_facts (caller words) + extractor emergency_type", dedupe_key="incident_report")
        return ("ok" if led.entries else "measured_none"), None
    # no reconciled facts: fall back to concepts found in the caller's own words (still grounded in the transcript)
    for concept, pol in _IF.concepts_in(transcript).items():
        if pol == "negated":
            continue
        if concept in _IF.CLAIM_CONCEPTS:
            led.add("text", "condition", concept, S[concept], subject="caller statement", fact=concept, hedged=pol == "uncertain",
                    evidence=None, source="transcript concept match", dedupe_key=f"text|{concept}")
        elif concept == "trapped":
            led.add("text", "entrapment", "trapped", S["trapped"], subject="caller statement", fact="trapped",
                    hedged=pol == "uncertain", source="transcript concept match", dedupe_key="text|trapped")
        elif concept in ("fire", "flame", "explosion") and pol == "present":
            led.add("text", "hazard", "fire_confirmed", S["fire_confirmed"], subject="incident", fact="fire",
                    source="transcript concept match", dedupe_key="hazard|fire")
    return ("ok" if led.entries else "measured_none"), None


def _acoustic_entries(led, acoustic):
    if not acoustic:
        return "not_applicable", "No audio for this call (typed text)."
    comp = score_acoustic(acoustic)
    if comp["status"] != "ok":
        return "unavailable", comp.get("message") or "acoustic analysis produced no value"
    n0 = len(led.entries)
    unavailable = [s["name"] for s in comp["subscores"] if s["score"] is None and str(s["detail"]).startswith("UNAVAILABLE")]
    for s in comp["subscores"]:
        if not s["score"]:
            continue
        ev = s["name"] in ("distress_event", "hazard_event")
        d = C.CHANNEL_DISCOUNT["acoustic_event" if ev else "acoustic_context"]
        led.add("acoustic", "acoustic_event" if ev else "acoustic_context", s["name"], s["score"] / 100.0 * d,
                subject="audio", fact=s["name"], evidence=None, source="PANNs / VAD (independent of the transcript)",
                dedupe_key=f"acoustic|{s['name']}", detail=s["detail"])
    status = "ok" if len(led.entries) > n0 else "measured_none"
    return status, (f"partly unavailable: {', '.join(unavailable)}" if unavailable else None)


def _cue_entries(led, conversation_stage, channel, key):
    conv = _stage_data(conversation_stage)
    if conv is None:
        return "unavailable", (conversation_stage or {}).get("message") or "conversation agent did not run"
    cues = conv.get(key) or []
    n0 = len(led.entries)
    # Incident Evidence Strength measures how strongly grounded evidence supports an INCIDENT. A context-only cue (a dispatcher
    # question left unanswered, a benign errand after it) belongs to the dispatcher-context assessment (help_assessment); it only
    # adds to IES when something else already grounds an incident (caller-stated facts or a PANNs distress/hazard event).
    grounded = any(e["channel"] == "text" or e.get("kind") == "acoustic_event" for e in led.entries)
    for c in cues:
        if c.get("tier") == "context_only" and not grounded:
            led.excluded_cues.append({"cue": c["cue"], "channel": channel, "evidence": c.get("evidence"), "detail": c.get("detail"),
                                      "reason": "dispatcher-context cue with no caller-grounded incident to corroborate; reported in "
                                                "help_assessment for the dispatcher, not counted as incident evidence",
                                      "effect_on_IES": "none"})
            continue
        if c["cue"] in C.NON_EVIDENCE_CUES:
            led.excluded_cues.append({"cue": c["cue"], "channel": channel, "evidence": c.get("evidence"), "detail": c.get("detail"),
                                      "reason": C.NON_EVIDENCE_CUES[c["cue"]], "effect_on_IES": "none"})
            continue
        ev = c["evidence"] if isinstance(c.get("evidence"), str) else "; ".join(map(str, c.get("evidence") or []))
        led.add(channel, "cue", c["cue"], float(c["strength"]) / 100.0 * C.CHANNEL_DISCOUNT[channel], subject="dialogue",
                fact=c["cue"], evidence=ev, source=f"conversation agent ({key})", dedupe_key=f"{channel}|{c['cue']}",
                detail=c.get("detail"))
    if len(led.entries) > n0:
        return "ok", None
    if channel == "implicit_help":
        if any(x.get("channel") == channel for x in led.excluded_cues):
            return "not_applicable", ("Covert-help indicators were found and are shown to the dispatcher (help assessment); they are not counted "
                                      "as incident evidence because nothing the caller said establishes an incident.")
        return "not_applicable", "No covert-help indicators; absence is not evidence against an ordinary emergency."
    return "measured_none", None


def incident_evidence_strength(entries):
    prod = 1.0
    for e in entries:
        prod *= (1.0 - e["strength"])
    return round(100.0 * (1.0 - prod), 1)


def _extraction_confidence(facts, led, asr_by_turn, asr_comp, typed):
    people = facts.get("affected_people") if isinstance(facts, dict) else None
    comps = []

    def asr_factor(turn):
        if typed:
            return 1.0, "typed text: no ASR"
        if asr_by_turn and turn in asr_by_turn and asr_by_turn[turn] is not None:
            return float(asr_by_turn[turn]), f"turn {turn} ASR mean token probability"
        if asr_comp and asr_comp.get("status") == "ok" and asr_comp.get("score") is not None:
            return asr_comp["score"] / 100.0, "call-level ASR reliability (turn-level unavailable)"
        return None, "ASR reliability unavailable"

    # 1. per-fact confidence = grounding x ASR reliability of that fact's own turn
    fact_rows, num, den = [], 0.0, 0.0
    for e in led.entries:
        if e["channel"] != "text":
            continue
        g = C.HEDGED_GROUNDING if e["hedged"] else 1.0
        a, a_note = asr_factor(e["turn"])
        conf = g * (a if a is not None else 1.0)
        fact_rows.append({"entry": e["id"], "fact": e["fact"], "turn": e["turn"], "grounding": g,
                          "asr_reliability": None if a is None else round(a, 3), "asr_basis": a_note, "confidence": round(conf, 3)})
        num += e["strength"] * conf
        den += e["strength"]
    comps.append(("fact_confidence", (num / den) if den else None, "no grounded facts to assess" if not den else None,
                  "strength-weighted mean of per-fact confidence (grounding x that fact's own ASR reliability)"))

    # 2. how many model proposals survived grounding
    kept = rejected = 0
    if isinstance(people, list):
        kept = sum(1 + len(p.get("conditions") or []) + (1 if p.get("possibly_trapped") else 0) for p in people)
        kept += len([s for s in facts.get("required_services") or [] if s.get("evidence_verified")])
        rejected = len(facts.get("unverified_claims") or []) + len([r for r in led.rejected if r["channel"] == "text"])
    comps.append(("claim_agreement", (kept / (kept + rejected)) if (kept + rejected) else None,
                  "no extracted claims" if not (kept + rejected) else None,
                  f"{kept} extracted claims survived grounding, {rejected} were rejected as unsupported"))

    # 3. stable, evidenced identities
    if isinstance(people, list) and people:
        ids = [p.get("id") for p in people]
        # identity credit needs a unique id AND caller-quoted evidence with a source turn (a placeholder with no evidence earns none)
        ok = [p for p in people if p.get("evidence_verified") and p.get("evidence") and p.get("source_turn") is not None
              and ids.count(p.get("id")) == 1 and p.get("id")]
        comps.append(("identity_stability", len(ok) / len(people), None,
                      f"{len(ok)}/{len(people)} people have a unique id and caller-quoted evidence"))
    else:
        comps.append(("identity_stability", None, "no people extracted", ""))

    # 4. location: only the location's own ASR uncertainty
    lc = ((facts.get("location_details") or {}).get("incident_location") or {}).get("components") or []
    cur = [c for c in lc if c.get("status") == "current"]
    comps.append(("location_confidence", (sum(1 for c in cur if not c.get("asr_uncertain")) / len(cur)) if cur else None,
                  "no location components" if not cur else None,
                  f"{sum(1 for c in cur if not c.get('asr_uncertain'))}/{len(cur)} location components were not flagged as ASR-uncertain"
                  " (affects location only, never the injury facts)"))

    # 5. disclosed contradictions
    nconf = 0
    if isinstance(people, list):
        nconf += sum(len(p.get("superseded_conditions") or []) for p in people)
    nconf += sum(1 for c in cur if c.get("conflict_with_earlier"))
    comps.append(("consistency", max(0.0, 1.0 - C.CONFLICT_PENALTY * nconf) if isinstance(people, list) else None,
                  "nothing to check" if not isinstance(people, list) else None,
                  f"{nconf} disclosed contradiction(s)/corrections"))

    w = C.EXTRACTION_WEIGHTS
    app = [(k, v, why, exp) for k, v, why, exp in comps if v is not None]
    wsum = sum(w[k] for k, *_ in app)
    rows, excluded = [], []
    for k, v, why, exp in comps:
        if v is None:
            excluded.append({"component": k, "reason": why or "not applicable"})
            continue
        rows.append({"component": k, "score": round(100 * v, 1), "base_weight": w[k], "effective_weight": round(w[k] / wsum, 4),
                     "contribution": round(100 * v * w[k] / wsum, 2), "explanation": exp})
    if not rows:
        return {"score": None, "band": "Not assessable", "components": [], "excluded_components": excluded,
                "per_fact": fact_rows, "formula": EC_FORMULA, "uncertainty_notes": []}
    score = round(sum(r["contribution"] for r in rows), 1)
    notes = []
    for c in cur:
        if c.get("asr_uncertain"):
            notes.append(f"location '{c['label']}' heard by ASR and unverified (affects location confidence only)")
    for r in fact_rows:
        if r["asr_reliability"] is not None and r["asr_reliability"] < 0.8:
            notes.append(f"fact '{r['fact']}' came from a turn with ASR reliability {r['asr_reliability']}")
    return {"score": score, "band": _band_of(score, C.EXTRACTION_BANDS), "components": rows, "excluded_components": excluded,
            "per_fact": fact_rows, "formula": EC_FORMULA, "uncertainty_notes": notes}


def compute_v2(transcript, extraction_stage, service_stage, acoustic, conversation_stage, asr_stage, protocol_stage,
               facts=None, asr_by_turn=None, severity=None, weights=None):
    """Legacy component scores (kept for existing consumers) + the three CRCS v2 measurements. Pure and reproducible."""
    legacy = compute(transcript, extraction_stage, service_stage, acoustic, conversation_stage, asr_stage, protocol_stage, weights)
    comps = legacy["components"]
    ex = _stage_data(extraction_stage)
    facts = facts if isinstance(facts, dict) else (ex if isinstance(ex, dict) else {})
    typed = (asr_stage or {}).get("status") in ("skipped", "not_applicable") or asr_stage is None
    led = _Ledger(transcript)
    chan = {}
    if ex is None and not isinstance(facts.get("affected_people"), list):
        st = (extraction_stage or {}).get("status", "unavailable")
        chan["text"] = ("not_applicable" if not (transcript or "").strip() else "unavailable",
                        (extraction_stage or {}).get("message") or "extractor did not produce grounded facts")
    else:
        chan["text"] = _text_entries(led, facts, transcript)
    chan["acoustic"] = _acoustic_entries(led, acoustic)
    chan["conversation"] = _cue_entries(led, conversation_stage, "conversation", "conversation_cues")
    chan["implicit_help"] = _cue_entries(led, conversation_stage, "implicit_help", "implicit_cues")

    ies = incident_evidence_strength(led.entries)
    # Faithful decomposition of the noisy-OR: ln prod(1 - s_i) = sum ln(1 - s_i), so each fact carries an "evidence mass"
    # m_i = -ln(1 - s_i); IES = 100 x (1 - exp(-sum m_i)).  effective_weight_i = m_i / sum m  (its share of the evidence) and
    # attribution_points_i = IES x effective_weight_i, which sum EXACTLY to IES. leave_one_out_drop_i is the points IES would
    # lose if only that fact were removed (the practical "how much does this fact matter" number).
    mass = {e["id"]: -math.log(1.0 - e["strength"]) for e in led.entries}
    total_m = sum(mass.values())
    total = total_m
    for e in led.entries:
        e["evidence_mass"] = round(mass[e["id"]], 4)
        e["effective_weight"] = round(mass[e["id"]] / total_m, 4) if total_m else 0.0
        e["attribution_points"] = round(ies * mass[e["id"]] / total_m, 2) if total_m else 0.0
        e["leave_one_out_drop"] = round(ies - incident_evidence_strength([x for x in led.entries if x is not e]), 2)
    recomputed = round(100.0 * (1.0 - math.exp(-total_m)), 1)
    ies_audit = {"ies": ies, "recomputed_from_evidence_mass": recomputed, "matches": abs(recomputed - ies) <= 0.11,
                 "sum_of_attribution_points": round(sum(e["attribution_points"] for e in led.entries), 2),
                 "n_ledger_entries": len(led.entries),
                 "note": "attribution points split the final IES in proportion to each fact's evidence mass -ln(1-s); they are a "
                         "faithful decomposition of the noisy-OR, not additive weights of a weighted average"}
    part = {"acoustic": comps["acoustic"]["coverage"] if comps["acoustic"]["status"] == "ok" else 1.0,
            "conversation": comps["conversation"]["coverage"] if comps["conversation"]["status"] == "ok" else 1.0}
    part_cov = part
    rows = []
    for k, label in CHANNELS.items():
        st, msg = chan[k]
        es = [e for e in led.entries if e["channel"] == k]
        prod = 1.0
        for e in es:
            prod *= 1.0 - e["strength"]
        rows.append({"component": k, "label": label, "weight": 0.0, "status": "ok" if st in ("ok", "measured_none") else st,
                     "outcome": {"ok": "contributing", "measured_none": "measured_zero"}.get(st, st),
                     "effective_weight": round(sum(e["effective_weight"] for e in es), 4),
                     "score": round(100 * (1 - prod), 1) if es else (0.0 if st == "measured_none" else None),
                     "contribution": round(sum(e["attribution_points"] for e in es), 2),
                     "coverage": part_cov.get(k, 1.0) if st in ("ok", "measured_none") else 0.0,
                     "explanation": (f"{len(es)} ledger entr{'y' if len(es) == 1 else 'ies'}: " + "; ".join(e["fact"] for e in es)
                                 + f" (standalone channel score {round(100 * (1 - prod), 1)}; contribution = this channel's share of the overall IES)") if es
                     else {"measured_none": "measured, nothing detected (neutral: not evidence against the incident)",
                           "not_applicable": "not applicable (excluded, neutral)",
                           "unavailable": "could not be measured (excluded, neutral)"}.get(st, ""),
                     "message": msg})
    rows.append({"component": "asr", "label": "ASR reliability", "weight": 0.0, "status": "metadata", "effective_weight": 0.0,
                 "score": (comps["asr"]["score"] if comps["asr"]["status"] == "ok" else None), "contribution": 0.0, "coverage": 0.0,
                 "explanation": "Not emergency evidence. Used per fact in Extraction Confidence.", "message": None})
    rows.append({"component": "protocol", "label": "Protocol / context", "weight": 0.0, "status": "metadata", "effective_weight": 0.0,
                 "score": None, "contribution": 0.0, "coverage": 0.0,
                 "explanation": "Retrieval metadata derived from the same text; never independent evidence.", "message": None})

    applicable = [k for k, (st, _m) in chan.items() if st != "not_applicable"]
    measurable = [k for k in applicable if chan[k][0] in ("ok", "measured_none")]
    # coverage = how much of the APPLICABLE measurement was possible (partly-available channels count fractionally);
    # it is reported next to the scores and never enters them
    coverage = (100.0 * sum(part.get(k, 1.0) for k in measurable) / len(applicable)) if applicable else 0.0
    excluded = [{"component": k, "status": st, "reason": m or {"not_applicable": "not applicable to this call",
                                                              "unavailable": "could not be measured"}.get(st, ""),
                 "effect_on_IES": "none (excluded; neutral)"} for k, (st, m) in chan.items() if st in ("unavailable", "not_applicable")]
    excluded += [{"component": "asr", "status": "metadata", "reason": "reliability input to Extraction Confidence", "effect_on_IES": "none"},
                 {"component": "protocol", "status": "metadata", "reason": "retrieval metadata, not independent evidence",
                  "effect_on_IES": "none"}]
    strongest = sorted(led.entries, key=lambda e: -e["strength"])[:3]
    ec = _extraction_confidence(facts, led, asr_by_turn, comps.get("asr"), typed)
    conflicts = []
    for p in facts.get("affected_people") or []:
        for sc in p.get("superseded_conditions") or []:
            conflicts.append(f"{p.get('description')}: '{sc.get('condition')}' superseded by turn {sc.get('superseded_by_turn')}")
    for u in facts.get("unverified_claims") or []:
        conflicts.append(f"unsupported claim rejected: {u.get('claim')} ({u.get('reason')})")
    for r in led.rejected:
        conflicts.append(f"excluded from IES: {r['fact']} ({r['reason']})")
    composite_v2 = {
        "name": "Incident Evidence Strength", "version": CRCS_VERSION, "score": ies, "band": _band_of(ies, C.EVIDENCE_BANDS),
        "evidence_coverage": round(coverage, 1), "measurement_coverage": round(coverage, 1),
        "coverage_note": "share of the applicable measurement channels that could be run; it says nothing about how strong the evidence is",
        "low_coverage": coverage < 100 * C.MIN_COVERAGE_WARN and bool(applicable),
        "rows": rows, "formula": IES_FORMULA, "band_basis": C.EVIDENCE_BAND_BASIS, "disclaimer": SCORE_DISCLAIMER_V2,
        "renormalized": False, "available_weight": 1.0, "aggregation": "noisy_or_over_deduplicated_ledger",
        "ledger": led.entries, "duplicates_removed": led.duplicates, "excluded_components": excluded,
        "non_evidence_cues": led.excluded_cues, "rejected_from_ledger": led.rejected, "ies_audit": ies_audit,
        "strongest_evidence": [{"id": e["id"], "fact": e["fact"], "strength": e["strength"], "turn": e["turn"], "evidence": e["evidence"]}
                               for e in strongest],
        "conflicts_and_unsupported": conflicts, "legacy_weighted_score": legacy["composite"]["score"],
        "measurements": {
            "incident_evidence_strength": {"score": ies, "band": _band_of(ies, C.EVIDENCE_BANDS), "formula": IES_FORMULA,
                                           "measures": "how strongly grounded, de-duplicated evidence supports an incident"},
            "extraction_confidence": dict(ec, measures="how reliably AECI extracted and attributed the information"),
            "severity": {"value": severity, "label": SEVERITY_LABEL.get(severity, "Unknown") if severity else None,
                         "source": "existing rule-based severity logic (unchanged; not derived from IES or EC)"},
        },
        "not_a_probability": True, "calibrated": False,
    }
    return {"components": comps, "composite": composite_v2, "legacy_composite": legacy["composite"]}


SCORE_DISCLAIMER_V2 = ("Heuristic indicators, 0-100. Incident Evidence Strength is not a probability that an emergency is "
                       "occurring; Extraction Confidence is not accuracy; neither is statistically calibrated; severity is "
                       "separate. The dispatcher makes the decision.")

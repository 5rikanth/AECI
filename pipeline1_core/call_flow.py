"""
call_flow.py - a call-stage checklist modelled on the structure of a real, public 911 ambulance call
(eval_data/real_call_transcripts/calgary_ladder_fall_911.txt):

  2 Address, read back to verify   4 What happened   5 Triage questions   6 Dispatch announced, stay on the line
  7 Pre-arrival instructions       8 Scene preparation   9 Closure

For each stage: done / next / pending, plus a DRAFT line the dispatcher may say. Rule based, deterministic, never raises.
Decision support only: nothing is spoken or sent. Stage 7 shows ONLY the agency protocol cards AECI already retrieved from its
knowledge base (their own dispatcher actions); AECI writes no new medical or fire instructions here. Wording is a draft that
the deploying agency must review against its own protocol.
"""
import re

STATUS = ("Draft call-stage checklist modelled on one public 911 call. Suggestions for the dispatcher only; nothing is spoken or "
          "sent automatically. Pre-arrival instructions come only from the retrieved protocol cards, not from AECI.")

_ADDR_READBACK = re.compile(r"\b(?:repeat|read\s+(?:that\s+)?back|verif\w+|confirm\w*|double[- ]check|spell)\b", re.I)
_DISPATCHED = re.compile(r"\b(?:on\s+(?:the|its|their)\s+way|sending|dispatch\w*|stay\s+on\s+the\s+line|help\s+is\s+coming)\b", re.I)
_CLOSURE = re.compile(r"\b(?:call\s+(?:us\s+)?back|if\s+(?:he|she|they|it)\s+(?:gets?|becomes?)\s+worse|anything\s+changes)\b", re.I)
_SCENE = {
    "meet_crew": re.compile(r"\b(?:someone|anyone|somebody)\b.{0,30}\b(?:meet|watch\s+for|wait\s+for|guide)\b|\bmeet\s+the\b", re.I),
    "access": re.compile(r"\b(?:unlock|gate|door|access|entrance)\b", re.I),
    "pets": re.compile(r"\b(?:pets?|dogs?)\b", re.I),
    "medications": re.compile(r"\b(?:medications?|medicines?|prescriptions?)\b", re.I),
    "light": re.compile(r"\b(?:outside\s+light|porch\s+light|turn\s+on\s+(?:a|the|your)\s+light)\b", re.I),
}
_SCENE_Q = {
    "meet_crew": "Is there someone who can watch for the crew and show them in?",
    "access": "Can you unlock the gate or front door so the crew can reach the person?",
    "pets": "Are there any pets that need to be put away before the crew arrives?",
    "medications": "Can someone gather the person's medications and any medical papers?",
    "light": "Can you turn on the outside light so the crew can find the house?",
}
_ORDER = ["address", "what_happened", "triage", "dispatch", "pre_arrival", "scene_prep", "closure"]
_NUM = {"address": 2, "what_happened": 4, "triage": 5, "dispatch": 6, "pre_arrival": 7, "scene_prep": 8, "closure": 9}
_TITLE = {"address": "Address and read-back", "what_happened": "What happened", "triage": "Triage questions",
          "dispatch": "Dispatch announced, stay on the line", "pre_arrival": "Pre-arrival instructions (protocol cards)",
          "scene_prep": "Scene preparation", "closure": "Closure"}


_QUESTION_OPENER = re.compile(r"^\s*(?:would|do|does|did|can|could|shall|should|may|are|is|will|want)\b", re.I)


def _statements(text):
    """Drop questions: 'Would you like me to stay on the line with you?' offers something, it does not announce dispatch."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        if sent.strip().endswith("?") or _QUESTION_OPENER.match(sent):
            continue
        out.append(sent)
    return " ".join(out)


def _dtext(turns):
    return [(t.get("text") or "") for t in turns or [] if str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent"))]


def _loc(final):
    return (final.get("location") or "").strip() if isinstance(final.get("location"), str) else ""


def _readback_loc(final):
    """Address for a read-back question: the caller's own quoted components (as the question planner does), not the long summary
    that carries '(as heard by ASR, unverified)' annotations. Falls back to the summary."""
    comps = ((((final or {}).get("location_details") or {}).get("incident_location") or {}).get("components")) or []
    heard = ", ".join(str(c.get("raw_text") or c.get("label")) for c in comps
                      if isinstance(c, dict) and c.get("status") != "rejected" and (c.get("raw_text") or c.get("label")))
    return heard or _loc(final)


def stages(final, turns, plan=None):
    """-> {"status":"ok","stages":[{n,key,title,status,suggest,note}], "disclaimer":...}. status: done | next | pending."""
    try:
        final = final or {}
        d = _dtext(turns)
        dj = " ".join(d)
        called = bool(turns)
        loc = _loc(final)
        plan = plan or final.get("next_questions") or {}
        tri_open = [q for q in (plan.get("next") or []) + (plan.get("later") or [])
                    if q.get("slot") not in ("location", "location_confirm", "location_verify", "callback", "what_happened",
                                              "emergency_check", "free_to_talk")]
        has_type = bool(plan.get("scenario"))
        dispatched = bool(_DISPATCHED.search(" ".join(_statements(x) for x in d)))
        out = {}
        # When the caller may not be able to speak freely (moderate/strong covert-help flag, or a yes with an ordinary request), every
        # suggested line must be answerable with a yes or a no, exactly as in the next-questions panel.
        ha = final.get("help_assessment") or {}
        closed = ((final.get("followup") or {}).get("level") in ("moderate", "strong")
                  or ha.get("classification") == "possible_ambiguous_request" or bool(ha.get("dispatcher_review_warranted")))

        readback = bool(loc) and bool(_ADDR_READBACK.search(dj))
        out["address"] = ("done" if readback else "next" if called else "pending",
                          f"Is this the right address: {_readback_loc(final)}? A yes or a no is fine." if (closed and loc) else
                          f"You said it is {loc}. Can you repeat that for verification?" if loc else "What is the address of the emergency?",
                          None if readback else "Address is heard but has not been read back." if loc else "No usable address yet.")
        out["what_happened"] = ("done" if has_type else "next" if called else "pending",
                                "Do you need help right now? A yes or a no is enough." if closed else "Tell me exactly what happened.",
                                None if has_type else "No incident described yet." + (" Closed wording only: the caller may not be able to speak freely." if closed else ""))
        out["triage"] = ("done" if has_type and not tri_open else "next" if has_type else "pending",
                         tri_open[0]["text"] if tri_open else None,
                         f"{len(tri_open)} triage fact(s) still unknown." if tri_open else None)
        out["dispatch"] = ("done" if dispatched else "next" if has_type and loc else "pending",
                           "Help is on the way. Stay on the line with me and I will tell you what to do.",
                           None if dispatched else "Say this once the dispatcher has decided to send help.")
        cards = [m for m in (final.get("protocol_matches") or [])[:2] if m.get("dispatcher_actions")]
        out["pre_arrival"] = ("next" if cards and dispatched else "pending",
                              None, "; ".join(f'{m.get("protocol_id")}: {m["dispatcher_actions"][0]}' for m in cards)
                              if cards else "No matching protocol card retrieved. Follow your agency protocol.")
        missing = [k for k, rx in _SCENE.items() if not rx.search(dj)]
        out["scene_prep"] = ("done" if dispatched and not missing else "next" if dispatched else "pending",
                             _SCENE_Q[missing[0]] if missing else None,
                             "Not yet covered: " + ", ".join(m.replace("_", " ") for m in missing) if missing else None)
        closed = bool(_CLOSURE.search(dj))
        out["closure"] = ("done" if closed else "next" if dispatched and not missing else "pending",
                          "If anything gets worse, call us back immediately.", None)
        res, found_next = [], False
        for k in _ORDER:
            st, sg, nt = out[k]
            if st == "next":
                if found_next:
                    st = "pending"
                found_next = True
            res.append({"n": _NUM[k], "key": k, "title": _TITLE[k], "status": st, "suggest": sg, "note": nt})
        return {"status": "ok", "stages": res, "disclaimer": STATUS}
    except Exception:  # noqa: BLE001
        return {"status": "error", "stages": [], "disclaimer": STATUS}

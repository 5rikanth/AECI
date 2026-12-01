"""
question_planner.py - which question should the call-taker ask NEXT?

Reads what AECI has already established from the caller's own words (location, people, consciousness, breathing, fire status,
trapped persons, ...) and the dispatcher questions already asked, and lists the essential facts that are still UNKNOWN, as
ready-to-ask questions in priority order (life-safety first). Rule-based; no model; deterministic; never raises.

DECISION SUPPORT ONLY (same standard as followup_support.py):
  * Nothing is spoken to the caller or sent anywhere. The dispatcher chooses, edits and asks.
  * It never changes severity, CRCS, emergency type or the recommended service.
  * Wording is a DRAFT for the deploying agency to review against its own protocol. It gives no medical or fire-safety
    instructions (no CPR coaching, no "go back in"); pre-arrival instructions belong to the agency's protocol cards.
  * When the implicit-help detector (a caller who may not be able to speak freely) is at moderate/strong, only
    closed yes/no wording is offered, never open or probing questions.
"""
import re

from implicit_help_agent import classify_dispatcher_question

QUESTIONS_STATUS = ("Draft question wording, not yet reviewed by a deploying agency. Suggestions for the dispatcher only; "
                    "nothing is spoken to the caller automatically.")
MAX_NEXT = 3

# ------------------------------------------------------------------ which slot has a dispatcher question already covered
_ASKED = {
    "location": r"\b(where|address|location|street|landmark|which\s+(?:road|area|floor|building)|kahan|kaha|pata|पता|कहाँ|कहां)\b",
    "what_happened": r"\bwhat(?:'s|\s+is|\s+has)?\s+(?:happened|happening|the\s+emergency|wrong)\b|kya\s+hua|क्या\s*हुआ|something\s+you\s+would\s+like\s+help\s+with|how\s+can\s+i\s+help|what\s+do\s+you\s+need",
    "emergency_check": r"\b(?:is\s+there\s+an?\s+emergency|are\s+you\s+in\s+(?:any\s+)?danger|do\s+you\s+need\s+(?:help|police|an?\s+ambulance)|koi\s+emergency|something\s+you\s+would\s+like\s+help\s+with)",
    "service_police": r"\bneed\s+(?:the\s+)?police|police\s+chahiye",
    "service_medical": r"\bneed\s+an?\s+ambulance|\banyone\s+(?:hurt|injured)|ambulance\s+chahiye",
    "free_to_talk": r"\b(?:talk|speak)\s+freely|freely\s+(?:talk|speak)|safe\s+to\s+(?:talk|speak)|khul\s*ke\s+baat",
    "callback": r"\b(?:phone|mobile|contact|call.?back)\s+number|number\s+(?:you\s+are|you're)\s+calling|\bnumber\s+kya\b",
    "caller_safe": r"\b(?:are\s+you|you)\s+(?:safe|outside|out\s+of|able\s+to\s+(?:leave|get\s+out))|\bsafe\s+place\b|bahar\s+(?:ho|hain)",
    "conscious": r"\b(?:conscious|awake|responding|respond|wake|open\s+(?:his|her|their)\s+eyes|hosh|होश)\b",
    "breathing": r"\bbreath\w*|saans|सांस|साँस",
    "people_count": r"\banyone\s+else\b|\bhow\s+many\b|kitne\s+(?:log|logo|aadmi)|कितने",
    "trapped": r"\b(?:trapped|stuck|inside|get\s+out|exit|phans\w*|andar)\b",
    "fire_spread": r"\b(?:spread\w*|big|small|which\s+floor|how\s+(?:big|large)|flames?|smoke|burning|aag)\b",
    "fire_hazard": r"\b(?:gas|cylinder|lpg|electric\w*|chemical|petrol|explosi\w*)\b",
    "bleeding": r"\bbleed\w*|blood|khoon|खून",
    "age": r"\bhow\s+old|\bage\b|\bumar\b|उम्र",
    "medical_history": r"\b(?:medic\w+|history|condition|allerg\w+|diabet\w+|heart)\b",
    "injuries": r"\b(?:injur\w*|hurt|pain|chot|चोट)\b",
    "vehicles": r"\bhow\s+many\s+(?:vehicles|cars)|which\s+vehicles?|\b(?:car|truck|bike|bus)s?\b.{0,20}\binvolved",
    "road_hazard": r"\b(?:blocking|block\w*|traffic|fuel|petrol|leak\w*)\b",
    "weapon": r"\b(?:weapon|gun|knife|armed)\b",
    "suspect": r"\b(?:still\s+(?:there|inside|nearby|with)|suspect|attacker|left|gone|description)\b",
    "caller_where": r"\b(?:which\s+(?:room|floor)|way\s+out|door)\b|kaunse\s+kamre|कमरे",
    "caller_breathing": r"\b(?:smoke\s+where|trouble\s+breathing|dikkat)\b|\bbreath\w*|saans|सांस",
    "caller_smoke": r"\bsmoke\b|dhuan|धुआं",
    "caller_with_person": r"\b(?:with\s+(?:him|her|them)|next\s+to|beside)\b",
    "last_seen": r"\blast\s+seen|when\s+did\s+you\s+(?:last|see)|kab\s+dekha\b",
    "description": r"\b(?:wearing|look\s+like|describe|description)\b",
}
_ASKED_RX = {k: re.compile(v, re.I) for k, v in _ASKED.items()}

# ------------------------------------------------------------------ question bank
# text: open wording. closed: yes/no or one-word wording used when the caller may not be able to speak freely (None = never
# offered in that mode). hinglish: same question in Hinglish.
Q = {
    "emergency_check": dict(text="Is there an emergency, or are you in any danger right now? Do you need the police, an ambulance or the fire service?",
                            hinglish="Kya koi emergency hai, ya aap kisi khatre mein hain? Kya aapko police, ambulance ya fire brigade chahiye?",
                            closed="Are you in danger or do you need help right now? A yes or a no is enough."),
    "service_police": dict(text="Do you need the police? A yes or a no is fine.", hinglish="Kya aapko police chahiye? Bas haan ya na kahiye.",
                           closed="Do you need the police? A yes or a no is fine."),
    "service_medical": dict(text="Is anyone hurt, or do you need an ambulance? A yes or a no is fine.",
                            hinglish="Kya koi ghayal hai, ya aapko ambulance chahiye? Bas haan ya na kahiye.",
                            closed="Is anyone hurt or do you need an ambulance? A yes or a no is fine."),
    "free_to_talk": dict(text="Can you talk freely right now? If someone is near you, a yes or a no is enough.",
                         hinglish="Kya aap abhi khul kar baat kar sakte hain? Agar koi paas hai to bas haan ya na kahiye.",
                         closed="Can you talk freely right now? A yes or a no is enough."),
    "what_happened": dict(text="Tell me exactly what happened.", hinglish="Bataiye, kya hua hai?",
                          closed="Is there something you need help with right now? A yes or a no is fine."),
    "location": dict(text="What is the address or the nearest landmark? Include the building, floor and any gate or entrance.",
                     hinglish="Aap kahan hain? Address ya paas ka landmark bataiye, building aur floor bhi.",
                     closed="Can you give me just a street name or a landmark near you? One word is fine."),
    "location_confirm": dict(text="You said it is at {loc}. Which exact address and floor is that? Is it the same place you are calling from?",
                             hinglish="Aapne {loc} bataya. Exact address aur floor kya hai? Kya aap wahin se call kar rahe hain?", closed=None),
    "caller_safe": dict(text="Are you in a safe place right now, away from the danger?",
                        hinglish="Kya aap abhi surakshit jagah par hain, khatre se door?",
                        closed="Are you safe right now? A yes or a no is enough."),
    "conscious": dict(text="Is {who} awake and responding when you speak to them?",
                      hinglish="Kya {who_hi} hosh mein hain aur aapki baat ka jawab de rahe hain?",
                      closed="Is {who} awake? A yes or a no is fine."),
    "breathing": dict(text="Is {who} breathing? Is the breathing normal?",
                      hinglish="Kya {who_hi} saans le rahe hain? Saans normal hai?",
                      closed="Is {who} breathing? A yes or a no is fine."),
    "people_count": dict(text="How many people are hurt or in danger?",
                         hinglish="Kitne log ghayal ya khatre mein hain?",
                         closed="Is more than one person in danger? A yes or a no is fine."),
    "trapped": dict(text="Is anyone still inside? Can they get out by themselves?",
                    hinglish="Kya koi abhi andar hai? Kya woh khud bahar nikal sakte hain?",
                    closed="Is anyone still inside? A yes or a no is fine."),
    "trapped_where": dict(text="Where inside the building are they, which floor or room? Can you hear or see them?",
                          hinglish="Woh building mein kahan hain, kaunsi manzil ya kamre mein? Kya aap unhe sun ya dekh sakte hain?",
                          closed=None),
    "fire_spread": dict(text="Where is the fire, which floor or room, and is it spreading? Is there heavy smoke?",
                        hinglish="Aag kahan lagi hai, kaunsi manzil ya kamre mein, aur kya phail rahi hai? Kya bahut dhuan hai?",
                        closed="Is the fire still burning? A yes or a no is fine."),
    "fire_hazard": dict(text="Is there anything dangerous nearby, such as gas cylinders, electrical equipment or fuel?",
                        hinglish="Kya paas mein koi khatarnaak cheez hai, jaise gas cylinder, bijli ka saaman ya petrol?",
                        closed="Are there gas cylinders or fuel nearby? A yes or a no is fine."),
    "location_verify": dict(text="I want to be sure I have it right. Please repeat the area name and house number, or tell me a landmark nearby.",
                            hinglish="Main pakka karna chahta hoon. Kripya area ka naam aur ghar ka number dobara bataiye, ya paas ka koi landmark.",
                            closed="Is this the right address: {loc}? A yes or a no is fine."),
    "caller_where": dict(text="Which room or floor are you in right now? Is the door or the way out blocked?",
                         hinglish="Aap abhi kaunse kamre ya manzil mein hain? Kya darwaza ya bahar ka rasta band hai?",
                         closed="Is the way out blocked? A yes or a no is fine."),
    "caller_breathing_only": dict(text="Are you having any trouble breathing?", hinglish="Kya aapko saans lene mein koi dikkat ho rahi hai?",
                                  closed="Are you having trouble breathing? A yes or a no is fine."),
    "caller_smoke_only": dict(text="Is there smoke where you are?", hinglish="Kya aapke paas dhuan hai?",
                              closed="Is there smoke where you are? A yes or a no is fine."),
    "others_inside": dict(text="Is anyone else in the house or building with you?", hinglish="Kya ghar ya building mein aapke saath koi aur hai?",
                          closed="Is anyone else with you? A yes or a no is fine."),
    "caller_breathing": dict(text="Is there smoke where you are, and are you having trouble breathing?",
                             hinglish="Kya aapke paas dhuan hai, aur kya aapko saans lene mein dikkat ho rahi hai?",
                             closed="Are you having trouble breathing? A yes or a no is fine."),
    "caller_with_person": dict(text="Are you with {who} right now?", hinglish="Kya aap abhi unke saath hain?",
                               closed="Are you with {who}? A yes or a no is fine."),
    "bleeding": dict(text="Is {who} bleeding? Where from, and is it heavy?",
                     hinglish="Kya unhe khoon beh raha hai? Kahan se, aur kitna?",
                     closed="Is {who} bleeding? A yes or a no is fine."),
    "injuries": dict(text="Is anyone hurt? What kind of injuries can you see?",
                     hinglish="Kya kisi ko chot lagi hai? Kaisi chot dikh rahi hai?",
                     closed="Is anyone hurt? A yes or a no is fine."),
    "age": dict(text="About how old is {who}?", hinglish="Unki umar kitni hogi?", closed=None),
    "medical_history": dict(text="Does {who} have any medical condition, take regular medicines, or have allergies?",
                            hinglish="Kya unhe koi bimari hai, koi dawai chal rahi hai, ya allergy hai?", closed=None),
    "vehicles": dict(text="How many vehicles are involved, and what type?", hinglish="Kitni gaadiyan shamil hain, aur kis tarah ki?",
                     closed=None),
    "road_hazard": dict(text="Is the road blocked, and is there any fuel leak, smoke or fire from the vehicles?",
                        hinglish="Kya road band hai, aur gaadiyon se petrol leak, dhuan ya aag hai?",
                        closed="Is there any fire or fuel leak? A yes or a no is fine."),
    "suspect": dict(text="Is the person who is threatening or hurting you still there? Where are they now?",
                    hinglish="Kya dhamki dene ya maarne wala abhi wahin hai? Woh ab kahan hai?",
                    closed="Is that person still there? A yes or a no is fine."),
    "weapon": dict(text="Does the person have a weapon?", hinglish="Kya uske paas koi hathiyar hai?",
                   closed="Does the person have a weapon? A yes or a no is fine."),
    "description": dict(text="Can you describe the person: height, clothing, anything you noticed?",
                        hinglish="Kya aap us vyakti ka hulia bata sakte hain: kad, kapde, jo bhi dikha?", closed=None),
    "last_seen": dict(text="When and where was the person last seen, and what were they wearing?",
                      hinglish="Unhe aakhri baar kab aur kahan dekha gaya, aur kapde kaise the?", closed=None),
    "callback": dict(text="What phone number are you calling from, in case we get disconnected?",
                     hinglish="Aap kis number se call kar rahe hain? Agar line kat jaye to hum wapas call kar sakein.", closed=None),
}

SCENARIO_WORDS = (
    ("fire", r"\b(?:fire|aag|jal\s*(?:raha|rahi)|burn\w*|smoke|dhuan\w*|dhuaan|flames?|blaze|gas\s+leak|cylinder)\b|आग|धुआं|धुआ|जल\s*रह"),
    ("accident", r"\b(?:accident|crash\w*|collision|collided|hit\s+by|overturned|tak+ar|hadsa)\b|एक्सीडेंट|टक्कर|हादसा"),
    ("personal_safety", r"\b(?:attack\w*|threat\w*|hitting|beating|assault\w*|knife|gun|stalk\w*|follow(?:ing|s)\s+me|follow\s+kar|peecha|pichha|break(?:ing|s)?\s+in(?:to)?|"
                        r"robb\w*|chori|kidnap\w*|abuse\w*|maar\s*(?:raha|rahe|rahi)|dhamki)\b|चोरी|हमला|धमकी|पीछा"),
    ("missing_person", r"\b(?:missing|lost\s+(?:child|kid|boy|girl)|can't\s+find|gum\s+ho|laapata)\b"),
    ("medical_emergency", r"\b(?:unconscious|behosh|collapse\w*|not\s+breathing|heart\s+attack|chest\s+pain|seizure|fainted|"
                          r"stroke|overdose|bleeding|gir\s+gay\w+|saans\s+nahi)\b|बेहोश|सांस\s*नहीं"),
)
TYPE_TO_SCENARIO = {"fire": "fire", "accident": "accident", "medical_emergency": "medical_emergency",
                    "personal_safety": "personal_safety", "police_security": "personal_safety",
                    "missing_person": "missing_person", "trapped_person": "trapped"}
_CLOSED_FRIENDLY = ("Offered because the caller may not be able to speak freely: closed yes/no wording only.")


# ------------------------------------------------------------------ helpers
def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


def _turns(turns):
    return [t for t in (turns or []) if isinstance(t, dict)]


def _caller_text(turns):
    return " ".join(t.get("text") or "" for t in _turns(turns) if t.get("speaker") == "caller")


def asked_counts(turns):
    """{slot: how many times the dispatcher asked it AND the caller replied}."""
    n = {}
    ts = _turns(turns)
    for i, t in enumerate(ts):
        if t.get("speaker") != "dispatcher":
            continue
        replied = any(u.get("speaker") == "caller" and (u.get("text") or "").strip() for u in ts[i + 1:i + 2])
        if not replied:
            continue
        for slot, rx in _ASKED_RX.items():
            if rx.search(t.get("text") or ""):
                n[slot] = n.get(slot, 0) + 1
    return n


def asked_slots(turns):
    """Slots the dispatcher has ALREADY asked about and the caller has since replied to (so asking again would loop)."""
    return set(asked_counts(turns))


_SAID = {
    "conscious": r"\b(?:unconscious|conscious|awake|responsive|unresponsive|behosh|hosh)\b|बेहोश|होश",
    "breathing": r"\b(?:breath\w*|saans)\b|सांस|साँस",
    "smoke": r"\b(?:smoke|smoky|dhuan\w*|dhuaan)\b|धुआं|धुआ|स्मोक",
    "trapped": r"\b(?:trapped|stuck|phas\w*|andar\s+(?:hai|hain|phas)|cannot\s+(?:get\s+out|exit))\b|फंस|फस",
}


def said_in_words(turns):
    """Facts the caller already stated, read straight from the words (a safety net if extraction missed them)."""
    text = _caller_text(turns)
    return {k for k, rx in _SAID.items() if re.search(rx, text, re.I)}


def scenario_of(final, turns):
    sc = TYPE_TO_SCENARIO.get((final or {}).get("emergency_type"))
    ppl = (final or {}).get("affected_people") or []
    if any(p.get("possibly_trapped") for p in ppl) and sc in (None, "fire", "accident"):
        return "trapped" if sc is None else sc
    if sc:
        return sc
    if _get(final, "hazard_status", "fire_status") in ("confirmed", "unconfirmed"):
        return "fire"
    text = _caller_text(turns)
    for name, rx in SCENARIO_WORDS:                       # works even when the extraction model is off or unsure
        if re.search(rx, text, re.I):
            return name
    return None


def _location_known(final):
    if (final or {}).get("location"):
        loc = str(final["location"]).strip().lower()
        if loc not in ("home", "house", "ghar", "my home", "my house", "here", "yahan"):
            return True
    comps = _get(final, "location_details", "incident_location", "components", default=[]) or []
    return any(c.get("label") for c in comps if c.get("status") != "rejected")


def _bare_location(final):
    loc = str((final or {}).get("location") or "").strip()
    return loc if loc.lower() in ("home", "house", "ghar", "my home", "my house", "here", "yahan") else None


def _person_label(p):
    d = (p.get("description") or "").strip()
    if not d or d.lower() in ("person", "the person", "someone", "somebody", "caller"):
        return "the person"
    d = re.sub(r"^(?:the\s+)?caller(?:'s|\u2019s)\s+", "your ", d, flags=re.I)         # "the caller's father" -> "your father"
    return d if d.lower().startswith(("the ", "your ", "his ", "her ")) else "the " + d


def _primary_patient(final):
    """The affected person most in need of a status check: reported unconscious/trapped/injured first, else the first
    non-caller person. -> dict or None."""
    ppl = [p for p in (final or {}).get("affected_people") or [] if not p.get("is_caller")]
    if not ppl:
        return None

    def rank(p):
        conds = " ".join(str(c.get("condition") or "") for c in p.get("conditions") or []).lower()
        return (0 if re.search(r"unconscious|behosh|not\s+breath|collaps|no\s+pulse", conds) or (_get(p, "consciousness", "status") in
                                                                                                     ("unconscious", "unresponsive")) else
                1 if p.get("possibly_trapped") else 2 if conds else 3)
    return sorted(ppl, key=rank)[0]


def _status_known(p, key, words):
    if p.get(key):
        return True
    conds = " ".join(str(c.get("condition") or "") for c in p.get("conditions") or []).lower()
    return bool(re.search(words, conds))


# ------------------------------------------------------------------ planner
def _add(out, slot, priority, why, tpl=None, **fmt):
    q = dict(Q[slot if tpl is None else tpl])
    for k in ("text", "hinglish", "closed"):
        if q.get(k) and fmt:
            q[k] = q[k].format(**dict(fmt, who_hi="woh"))
    out.append({"slot": slot, "priority": priority, "why": why, **q})


def plan(final, turns, max_next=MAX_NEXT):
    """-> {"status","scenario","mode","next":[question dicts],"later":[question dicts],"known":[str],"notes":[str],"reminder"}.
    Never raises; on any failure returns status 'unavailable'."""
    try:
        return _plan(final or {}, turns, max_next)
    except Exception as e:  # noqa: BLE001  - decision support must never break the call
        return {"status": "unavailable", "message": f"question planner failed: {e}", "next": [], "later": [], "known": [],
                "notes": [], "scenario": None, "mode": "normal", "reminder": QUESTIONS_STATUS}


def _plan(final, turns, max_next):
    ts = _turns(turns)
    caller_turns = [t for t in ts if t.get("speaker") == "caller" and (t.get("text") or "").strip()]
    if not caller_turns:
        return {"status": "no_caller_input", "scenario": None, "mode": "normal", "next": [], "later": [], "known": [], "notes": [],
                "reminder": QUESTIONS_STATUS}
    sc = scenario_of(final, ts)
    out, known, notes = [], [], []
    ppl = [p for p in final.get("affected_people") or []]
    fire_status = _get(final, "hazard_status", "fire_status", default="none")
    trapped = any(p.get("possibly_trapped") for p in ppl)
    patient = _primary_patient(final)
    who = _person_label(patient) if patient else "the person"
    caller_pos = _get(final, "location_details", "caller_position", "relation", default="unknown")

    # --- 1. life-safety / scene facts, in the order a call-taker needs them ------------------------------------------
    nloc = asked_counts(ts).get("location", 0)
    if not _location_known(final):
        bare = _bare_location(final)
        if bare:
            _add(out, "location", 1, f'"{bare}" is not an address the crew can use.', tpl="location_confirm", loc=bare)
        else:
            _add(out, "location", 1, "No usable incident location yet.")
    else:
        known.append("location: " + str(final.get("location") or "stated components"))
        unc = _get(final, "location_details", "incident_location", "uncertain_components", default=[]) or []
        if unc and nloc < 2:
            comps = _get(final, "location_details", "incident_location", "components", default=[]) or []
            heard = ", ".join(str(c.get("raw_text") or c.get("label")) for c in comps if c.get("status") != "rejected" and (c.get("raw_text") or c.get("label")))
            _add(out, "location_verify", 1, "The address was heard by speech recognition and is unverified ("
                 + "; ".join(str(u) for u in unc[:2]) + "), so the crew could go to the wrong place.", loc=heard or str(final.get("location") or "the address you gave"))
    if sc is None and final.get("emergency_type") in (None, "unknown", "other"):
        help_said = bool(((final.get("help_assessment") or {}).get("direct_help_affirmation") or {}).get("present"))
        if help_said:
            # the caller already said yes to 'do you need help?': do not ask it again, find out which service is needed
            _add(out, "service_police", 1, "The caller asked for help but has not said what kind; this tells you which service to send.")
            _add(out, "service_medical", 2, "The caller asked for help but has not said whether anyone is hurt.")
            _add(out, "free_to_talk", 3, "The caller may not be able to speak openly; a yes/no answer is enough.")
        else:
            _add(out, "emergency_check", 0, "The caller has not described an emergency. On an emergency line this can be a wrong number "
                 "or a call from someone who cannot speak openly, so check first before the routine questions.")
            _add(out, "free_to_talk", 0, "The caller may not be able to speak openly; a yes/no answer is enough.")
            _add(out, "what_happened", 1, "Nature of the emergency is not established.")
    if sc in ("fire", "trapped", "personal_safety") and caller_pos in ("unknown", None) and not any(
            p.get("is_caller") and p.get("possibly_trapped") for p in ppl):
        _add(out, "caller_safe", 2, "Caller's own safety is not established.")

    # --- 2. scenario-specific --------------------------------------------------------------------------------------------
    caller_trapped = any(p.get("is_caller") and p.get("possibly_trapped") for p in ppl)
    if sc in ("fire", "trapped"):
        if caller_trapped:
            known.append("the caller says they cannot get out")
            _add(out, "caller_where", 1, "The caller cannot get out; which room / floor they are in and whether the exit is blocked is not known.")
            if sc == "fire":
                said = said_in_words(ts)
                cond_text = " ".join(str(c.get("condition") or "") for p in ppl if p.get("is_caller") for c in p.get("conditions") or []).lower()
                med = " ".join(_get(final, "emergency_validation", "grounded_evidence", "medical", default=[]) or []).lower()
                smoke_known = bool(_get(final, "hazard_status", "smoke")) or "smoke" in said or "smoke" in cond_text
                breath_known = "breathing" in said or "breath" in cond_text or "breath" in med
                if breath_known:
                    known.append("the caller reports smoke / breathing difficulty" if smoke_known else "the caller reports breathing difficulty")
                elif smoke_known:
                    _add(out, "caller_breathing", 1, "The caller reported smoke; whether it is affecting their breathing is not known.",
                         tpl="caller_breathing_only")
                else:
                    _add(out, "caller_breathing", 1, "The caller is trapped in a fire; smoke and breathing difficulty are not known.")
            if not final.get("occupant_count"):
                _add(out, "people_count", 2, "Whether anyone else is inside with the caller is not known.", tpl="others_inside")
        elif not trapped and not final.get("occupant_count") and "trapped" not in said_in_words(ts):
            _add(out, "trapped", 2, "Not yet known whether anyone is still inside.")
        elif trapped:
            known.append("someone possibly trapped")
            if not any(p.get("entrapment_status") not in (None, "not_reported") and p.get("entrapment_reason") for p in ppl):
                _add(out, "trapped_where", 2, "Someone is reported trapped; where inside is not known.")
        if fire_status in ("none", "unconfirmed") or not final.get("hazard_status"):
            _add(out, "fire_spread", 3, "Fire status / spread is not confirmed.")
        else:
            known.append(f"fire status: {fire_status}")
        _add(out, "fire_hazard", 4, "Nearby hazards (gas, electrical, fuel) not asked yet.")
    elif sc == "accident":
        if not final.get("injuries") and not ppl:
            _add(out, "injuries", 2, "Injuries are not established.")
        if not final.get("vehicle_details"):
            _add(out, "vehicles", 3, "Vehicles involved are not established.")
        _add(out, "road_hazard", 3, "Road blockage / fuel leak / fire not asked yet.")
    elif sc == "personal_safety":
        _add(out, "suspect", 2, "Whether the threat is still present is not established.")
        _add(out, "weapon", 3, "Weapon presence is not established.")
        _add(out, "description", 5, "No description of the person yet.")
    elif sc == "missing_person":
        _add(out, "last_seen", 2, "Last-seen time / place not established.")
        _add(out, "description", 3, "No description yet.")
        _add(out, "age", 3, "Age of the missing person is not known.", who="the missing person")
    elif sc == "medical_emergency" and not ppl:
        _add(out, "conscious", 2, "Patient's responsiveness is not known.", who="the patient")
        _add(out, "breathing", 2, "Patient's breathing is not known.", who="the patient")

    # --- 3. the person who needs a status check (works for fire, accident, medical, crime) ----------------------------------
    if patient and sc not in ("missing_person",):
        if not _status_known(patient, "consciousness", r"unconscious|conscious|awake|responsive|behosh"):
            _add(out, "conscious", 1, f"Whether {who} is awake / responding is not known.", who=who)
        else:
            known.append(f"{who}: consciousness stated")
        med_ev = " ".join(_get(final, "emergency_validation", "grounded_evidence", "medical", default=[]) or []).lower()
        one_patient = len([p for p in ppl if not p.get("is_caller")]) == 1
        if not _status_known(patient, "breathing", r"breath|saans|not\s+breathing") and not (
                one_patient and ("breathing" in said_in_words(ts) or "breath" in med_ev)):
            _add(out, "breathing", 1, f"Whether {who} is breathing is not known.", who=who)
        else:
            known.append(f"{who}: breathing stated")
        if sc in ("medical_emergency", "accident") and not patient.get("visible_injury") and not _status_known(
                patient, "visible_injury", r"bleed|blood|fracture|wound|cut"):
            _add(out, "bleeding", 3, f"Bleeding for {who} not established.", who=who)
        if not patient.get("age_group"):
            _add(out, "age", 4, f"Age group of {who} is not known.", who=who)
        if sc == "medical_emergency" and not patient.get("medical_history"):
            _add(out, "medical_history", 5, f"Medical history of {who} not asked yet.", who=who)
        if not any(p.get("is_caller") for p in ppl) and caller_pos in ("unknown", None) and sc in ("medical_emergency", "accident"):
            _add(out, "caller_with_person", 4, "Whether the caller is with the patient is not established.", who=who)
    if len([p for p in ppl if not p.get("is_caller")]) <= 1 and not final.get("occupant_count") and not final.get("people_involved") \
            and sc in ("fire", "accident", "trapped", "medical_emergency") and not any(q["slot"] == "people_count" for q in out):
        _add(out, "people_count", 3, "Number of people affected is not established.")

    _add(out, "callback", 9, "No call-back number captured; needed if the line drops.")

    # --- 4. drop what was already asked and answered, sort, de-duplicate ------------------------------------------------
    done = asked_slots(ts) | said_in_words(ts)
    ha = final.get("help_assessment") or {}
    if (final.get("followup") or {}).get("level") in ("moderate", "strong") or ha.get("classification") == "possible_ambiguous_request" \
            or ha.get("dispatcher_review_warranted"):
        mode = "closed_only"
    else:
        mode = "normal"
    seen, picked = set(), []
    for q in sorted(out, key=lambda x: x["priority"]):
        base = "location" if q["slot"] == "location" else q["slot"]
        key = (base, q["text"])
        if base in done or key in seen:
            continue
        seen.add(key)
        if mode == "closed_only":
            if not q.get("closed"):
                continue
            q = dict(q, text=q["closed"], hinglish=None, why=q["why"] + " " + _CLOSED_FRIENDLY)
        picked.append(q)
    if mode == "closed_only":
        notes.append("The caller may not be able to speak freely (see the implicit-help follow-up). Only short yes/no questions "
                     "are offered; ask one at a time and do not press for detail.")
    if sc is None and final.get("emergency_type") in (None, "unknown", "other"):
        # nothing that needs an emergency response has been described: only the safety check comes first. Address, call-back number
        # etc. are not related to anything yet, so they wait until the caller says there is an emergency.
        core = [q for q in picked if q["slot"] in ("emergency_check", "free_to_talk", "what_happened", "service_police", "service_medical", "location_verify", "location_confirm")]
        picked = core + [q for q in picked if q not in core]
        shown, later = core[:max_next], picked[len(core[:max_next]):]
        notes.append("No emergency has been described yet, so only the safety check is suggested first. Location and other routine "
                     "questions follow once the caller confirms an emergency.")
    else:
        shown, later = picked[:max_next], picked[max_next:]
    if not picked:
        notes.append("No essential question is outstanding from what the caller has said. Confirm the address and keep the "
                     "caller on the line according to your protocol.")
    return {"status": "ok", "scenario": sc, "mode": mode, "next": shown, "later": later, "known": known, "notes": notes,
            "reminder": QUESTIONS_STATUS}

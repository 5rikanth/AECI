"""
incident_facts.py

Transcript-grounded incident facts for AECI (pure Python, no torch / model imports, fully unit-testable).

WHY: the extraction LLM may *propose* people, conditions, entrapment and services, but nothing it proposes may
reach the dispatcher as a fact unless it is grounded in what the CALLER said. This module is the single place
that decides that. It also replaces the description-string merge that produced six overlapping victim records
for a three-person car.

  parse_transcript / normalise_turns   conversation turns (1-based over ALL turns, same numbering as the session)
  ground_quote                         is a quoted span really inside ONE caller turn? (dispatcher/model text never counts)
  concepts_in / condition_supported    bilingual meaning check: evidence must mean what the condition label says
  reconcile_incident                   rebuilds affected_people (stable ids, roles, per-claim provenance),
                                       vehicle_details, occupant_count, verified services, assessment prompts,
                                       hazard_status, location
  aggregate_location                   location components across turns, ASR-heard proper nouns kept verbatim + flagged
  hazard_status / incident_setting     smoke / fire status and vehicle-vs-structure setting from caller words

Rules (all covered by tests/test_incident_facts.py):
  * Unknown stays unknown. Being in a damaged car, trapped, or a child in the back seat implies no injury.
  * Vehicles never become people. A head-count ("two people", "total three") creates no duplicate people.
  * A claim without caller-grounded, meaning-matching evidence is moved to `unverified_claims`, never shown as fact.
  * Smoke / "cannot confirm fire" is a hazard to ASSESS, not a confirmed fire.
"""
import copy
import difflib
import re
import unicodedata

DEV = "ऀ-ॿ"
_TOKEN_RX = re.compile(rf"[A-Za-z0-9_']+|[{DEV}]+|[\w']+")      # Latin / Devanagari runs are separate tokens (ASR glues them)
_W = rf"[\w{DEV}]*"


# ------------------------------------------------------------------ normalisation
def ntext(text):
    """Matching-only normal form: NFKD, lower, nukta removed, chandrabindu -> anusvara (साँस == सांस)."""
    s = unicodedata.normalize("NFKD", text or "").lower()
    return s.replace("़", "").replace("ँ", "ं").replace("’", "'")


def tokens(text):
    """[(normalised token, start, end)] with offsets into the ORIGINAL text so spans can be quoted verbatim."""
    out = []
    for m in _TOKEN_RX.finditer(text or ""):
        tok = ntext(m.group(0)).strip("'")
        if tok.endswith("'s") and len(tok) > 3:      # possessive: "passenger's" is the token "passenger"
            tok = tok[:-2]
        if tok:
            out.append((tok, m.start(), m.end()))
    return out


def _tok_match(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.84


def _nt(text):
    return " ".join(t for t, _, _ in tokens(text))


def _rx(alts):
    return re.compile(r"(?:^| )(?:%s)(?= |$)" % "|".join(ntext(a) for a in alts))


# ------------------------------------------------------------------ turns
_TURN_RX = re.compile(r"^\s*(dispatcher|operator|caller|d|c|o)\s*[:\-]\s*(.*)$", re.I)


def parse_transcript(text):
    turns = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        m = _TURN_RX.match(line)
        if m:
            sp = "dispatcher" if m.group(1).lower() in ("dispatcher", "operator", "d", "o") else "caller"
            turns.append({"turn": len(turns) + 1, "speaker": sp, "text": m.group(2).strip()})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line.strip()).strip()
        else:
            turns.append({"turn": 1, "speaker": "caller", "text": line.strip()})
    return turns


def normalise_turns(turns):
    out = []
    for i, t in enumerate(turns or [], 1):
        sp = str(t.get("speaker", "caller")).lower()
        out.append({"turn": t.get("turn", i), "speaker": "dispatcher" if sp.startswith(("disp", "oper")) else "caller",
                    "text": (t.get("text") or "").strip(), "input_mode": t.get("input_mode")})
    return out


# ---- a short yes/no answer to ONE specific, neutral, closed question confirms exactly that fact for exactly that person ----
_YES_RX = re.compile(r"^\W*(?:yes|yeah|yep|yup|haan|han|haa|ha|ji haan|ji|हाँ|हां|हा|जी हाँ|जी हां|जी|bilkul|बिल्कुल|correct|sahi|सही)\W*$", re.I)
_NO_RX = re.compile(r"^\W*(?:no|nope|nahi|nahin|nhi|na|नहीं|नही|ना|जी नहीं|ji nahi)\W*$", re.I)
# a neutral closed question STARTS with an interrogative auxiliary ("Is / Are / Does / Do / Has / Can / Was" , "kya / क्या")
_Q_START = re.compile(r"^\W*(?:(?:is|are|was|were|does|do|did|has|have|can|kya)\b|क्या(?=\s|\W|$))", re.I)
# leading / suggestive wording: tag questions, asking for agreement, assumptions, and statements dressed up as questions
_LEADING_RX = re.compile(
    r"\b(?:right|correct|isn't it|aren't|doesn't|didn't|don't you|wasn't|you agree|agree|you confirm|confirm|you sure|are you sure|you said|you mentioned|"
    r"i assume|assuming|i guess|i think|you think|you believe|obviously|surely|of course|must be|so he|so she|so they|so the|just to confirm|"
    r"hai na|hai na\?|na\?|sahi hai|theek hai|lagta hai|maan(?:te|ta)|"
    r"you do|you did)\b|है ना|सही है|ठीक है|लगता है|मानते|सही\?|ना\?", re.I)
_HYPOTHETICAL_RX = re.compile(r"\b(?:would|could|should|might|may|if|suppose|supposing|what if|in case|in future|agar|अगर|मान लो|मान लीजिए|maan lo|kabhi)\b|अगर|मान लो|यदि", re.I)
_COMPOUND_RX = re.compile(r"\b(?:and|or|aur|ya|also|plus|as well|both|either|neither|nor|but|while|then)\b|(?<![\u0900-\u097F])(?:और|या|तथा|लेकिन)(?![\u0900-\u097F])|[,;&/]|\?.*\?", re.I)
_QUESTION_RX = _Q_START      # kept for older callers
_ALT_RX = _COMPOUND_RX       # kept for older callers
# only these facts can be confirmed by a bare yes/no; "Do you need help?" / "Is anyone hurt?" are too generic to establish anything
#   kind "state": "<subject> is <pos>"   kind "has": "<subject> has ..."   kind "scene": no subject
CONFIRMABLE = {
    "conscious": ("state", "conscious", "not conscious"), "unconscious": ("state", "unconscious", "not unconscious"),
    "breathing": ("state", "breathing", "not breathing"), "bleeding": ("state", "bleeding", "not bleeding"),
    "breathing_difficulty": ("state", "having difficulty breathing", "not having difficulty breathing"),
    "chest_pain": ("has", "has chest pain", "has no chest pain"), "fire": ("scene", "there is a fire", "there is no fire"),
    "smoke": ("scene", "there is smoke", "there is no smoke"), "trapped": ("state", "trapped", "not trapped"),
}
_VALUE_FALSE = {"conscious": "conscious", "unconscious": "unconscious"}


def _question_subject(question):
    """-> ("one", {"role","descriptor","text"}) | ("none", None) | ("many", None).  Named role words in the dispatcher's question."""
    ms = role_mentions(question)
    keys = []
    for k, *_r in ms:
        if k not in keys:
            keys.append(k)
    keys = [k for k in keys if k not in ("witness",)]
    # "front" + "passenger" / "rear" + "passenger" merge in role_mentions; two DIFFERENT merged roles are two subjects
    slots = []
    for k in keys:
        sl, role, age = slot_for(k)
        if sl not in [x[0] for x in slots]:
            slots.append((sl, role, age, k))
    if len(slots) > 1:
        return "many", None
    if not slots:
        pm = re.search(r"\b(man|woman|lady|gentleman|uncle|aunty|boy|girl|patient|victim|person)\b|आदमी|महिला|औरत|मरीज़|मरीज|बुजुर्ग", question, re.I)
        if pm:
            return "one", {"role": "patient" if pm.group(0).lower() in ("patient", "मरीज़", "मरीज") else None, "descriptor": pm.group(0), "slot": None}
        return "none", None
    sl, role, age, k = slots[0]
    tx = next(question[a0:b0] for kk, _i, _j, a0, b0 in ms if kk == k) if ms else k
    return "one", {"role": role, "slot": sl, "age_group": age, "descriptor": role.replace("_", " "), "text": tx}


def answer_confirmation(question, answer):
    """A bare yes/no to ONE neutral, closed question about ONE confirmable fact of ONE person.
    -> {"concept","polarity","value","subject","question","answer"} or None.
    Rejected: leading / suggestive ("He is conscious, right?", "You agree ..."), compound ("A and B", "A or B", lists), hypothetical
    ("Would he ... if"), negated, statement-form ("He is conscious?"), several people in one question, generic questions
    ("Do you need help?"), and answers that are not a bare yes / no."""
    if not question or not answer:
        return None
    pol = "yes" if _YES_RX.match(answer) else "no" if _NO_RX.match(answer) else None
    if not pol or not _Q_START.search(question) or _LEADING_RX.search(question) or _HYPOTHETICAL_RX.search(question) \
            or _COMPOUND_RX.search(question):
        return None
    hits = [(c, p) for c, p, *_ in concept_matches_ex(question) if c in CONFIRMABLE]
    cs = {c for c, _ in hits}
    if cs == {"conscious", "unconscious"}:        # "unconscious" can also match the "conscious" wording: prefer the specific one
        cs = {"unconscious"}
        hits = [h for h in hits if h[0] == "unconscious"]
    if len(cs) != 1 or any(p != "present" for _c, p in hits):
        return None
    kind, subj = _question_subject(question)
    if kind == "many":
        return None
    c = next(iter(cs))
    return {"concept": c, "polarity": pol, "value": pol == "yes", "subject": subj, "question": question, "answer": answer}


def _fact_phrase(conf):
    kind, pos, neg = CONFIRMABLE[conf["concept"]]
    base = pos if conf["value"] else neg
    subj = conf.get("subject")
    if kind == "scene" or not subj:
        return base
    who = "the " + (subj.get("descriptor") or subj.get("text") or "person").strip()
    return f"{who} {base}" if kind == "has" else f"{who} is {base}"


def _with_confirmations(turns):
    """Replace a bare yes/no that answers a specific dispatcher question with the fact it confirms; the original words are kept.
    The fact carries WHO it is about (the subject named in the question), the exact question, the exact answer and both turn indices.
    A question that names no person, asked after the caller already described several people, is recorded but NOT attached to any
    person (attribution "ambiguous_multiple_people")."""
    out = []
    seen_roles = set()
    for i, t in enumerate(turns):
        if t["speaker"] == "caller":
            for k, *_r in role_mentions(t["text"]):
                seen_roles.add(slot_for(k)[0])
        if t["speaker"] == "caller" and i > 0 and turns[i - 1]["speaker"] == "dispatcher" and t["text"]:
            conf = answer_confirmation(turns[i - 1]["text"], t["text"])
            if conf:
                subj = conf["subject"]
                ambiguous = subj is None and len(seen_roles - {"witness", "caller"}) >= 2 and CONFIRMABLE[conf["concept"]][0] != "scene"
                fact = _fact_phrase(conf)
                rec = {"concept": conf["concept"], "polarity": conf["polarity"], "value": conf["value"], "fact": fact,
                       "subject": subj, "attributed_to": (subj or {}).get("slot") or (subj or {}).get("role"),
                       "attribution": "ambiguous_multiple_people" if ambiguous else ("named_subject" if subj else "unspecified_single_context"),
                       "evidence": t["text"], "context": conf["question"], "question": conf["question"], "answer": conf["answer"],
                       "source_turn": t["turn"], "question_turn": turns[i - 1]["turn"],
                       "provenance": "caller_" + ("affirmation" if conf["value"] else "denial") + "_to_dispatcher_question"}
                t = dict(t, raw_text=t["text"], answered_question=conf["question"], confirmed_fact=rec)
                if not ambiguous:
                    t["text"] = f'{t["raw_text"]}. ({fact})'
        out.append(t)
    return out


def caller_turns(turns):
    return [t for t in _with_confirmations(normalise_turns(turns)) if t["speaker"] == "caller" and t["text"]]


def confirmed_facts(turns):
    """Facts confirmed by a bare yes/no to a specific dispatcher question (audit list for the GUI / JSON)."""
    return [t["confirmed_fact"] for t in caller_turns(turns) if t.get("confirmed_fact")]


# ------------------------------------------------------------------ evidence grounding
MAX_GAP = 4


def ground_quote(quote, turns):
    """Is `quote` inside ONE caller turn? Tokens in order, <= MAX_GAP unmatched tokens apart, exact or fuzzy
    (ASR spelling noise). Dispatcher turns are never searched.
    -> {"verified", "turn", "source_text", "matched_text"}"""
    q = [t for t, _, _ in tokens(quote if isinstance(quote, str) else "")]
    miss = {"verified": False, "turn": None, "source_text": None, "matched_text": None, "span": None}
    if not q:
        return miss
    for turn in caller_turns(turns):
        tt = tokens(turn["text"])
        for s in range(len(tt)):
            if not _tok_match(q[0], tt[s][0]):
                continue
            last, ok = s, True
            for qi in q[1:]:
                nxt = next((k for k in range(last + 1, min(len(tt), last + 2 + MAX_GAP)) if _tok_match(qi, tt[k][0])), None)
                if nxt is None:
                    ok = False
                    break
                last = nxt
            if ok:
                return {"verified": True, "turn": turn["turn"], "source_text": turn["text"],
                        "matched_text": turn["text"][tt[s][1]:tt[last][2]], "span": (tt[s][1], tt[last][2]),
                        "input_mode": turn.get("input_mode")}
    return miss


# ------------------------------------------------------------------ meaning (concepts)
CONCEPT_PATTERNS = {
    "unconscious": ["unconscious(?:ness)?", "unresponsive", "not responding", "passed out", "fainted", f"बेहोश{_W}",
                    f"behosh{_W}", "hosh nahi", "होश नहीं", "अनकॉन्शस", "अनकांशस", "अनकॉन्शियस"],
    "conscious": ["conscious", "awake", "होश में", "hosh mein", "कॉन्शस", "कॉन्शियस", "कांशस", "कांशियस"],
    "talking": ["talking", "speaking", "responding", f"बात कर{_W}", f"baat kar{_W}", "बोल रहा", "बोल रही", "bol raha", "bol rahi"],
    "bleeding": [f"bleed{_W}", "blood", "bloody", "khoon", "खून", "ब्लीडिंग", f"ब्लीड{_W}", "रक्त", "rakt"],
    "injured": [f"injur{_W}", "hurt", "chot", "चोट", "ghayal", "घायल", f"wound{_W}", f"zakhm{_W}", f"जख्म{_W}", "घाव"],
    "pain": [f"pain{_W}", "dard", "दर्द"],
    "breathing_difficulty": [r"(?:can't|cannot|can not|unable to|cant) breathe", f"breathless{_W}", "difficulty breathing",
                             "trouble breathing", "breathing difficult\\w*", "breathing problem\\w*", "difficulty in breathing", "short(?:ness)? of breath",
                             "सांस लेने में (?:तकलीफ|दिक्कत|परेशानी)", "saans lene mein (?:takleef|dikkat|pareshani)", "सांस फूल", "saans nahi", "सांस नहीं", "सांस लेने में", "saans lene mein", f"gasp{_W}"],
    "burn": ["burn(?:t|ed|s|ing)?", "jal gaya", "jal gaye", "jal gayi", "जल गया", "जल गए", "जल गये", "जल गई", "जल गयी", "जला", "jala"],
    "fracture": [f"fractur{_W}", "broken", "toot gaya", "टूट गया", "हड्डी"],
    "trapped": ["trapped", "stuck", "pinned", f"phas{_W}", f"phans{_W}", f"फंस{_W}", f"फस{_W}", "पसा", r"door (?:is )?jam\w*",
                f"दरवाज\\w* जाम", "डोर जाम", "डोर जैम", r"door nahi khul\w*", r"(?:can't|cannot|can not|cant) (?:get|come) out",
                f"बाहर नहीं निकल{_W}", f"bahar nahi nikal{_W}", "निकल नहीं", "nikal nahi", "jam hua", "jam hai", "jammed",
                "jam ho gaya", "जाम हुआ", "जैम हुआ",
                # ASR variants of "bahar nahi nikal paa raha" ("बहर", "बहार", "bahar") and English phrasings
                r"(?:बाहर|बहर|बहार|बाहिर|bahar|baahar|bahaar|bhar) (?:नहीं|नही|nahi|nahin|nhi) (?:निकल|nikal)\w*",
                r"(?:andar|अंदर|अन्दर) (?:phas|phans|फंस|फस)\w*",
                r"(?:unable|not able|cannot|can't|cant|can not) (?:to )?(?:exit|get out|come out|leave the car|escape)",
                r"door (?:is |has )?(?:stuck|jammed|not opening|won't open|wont open|locked)", r"(?:stuck|trapped) inside",
                "खुल नहीं रहा", "khul nahi raha"],
    "door_jam": [r"door jam\w*", "jammed", "डोर जाम", "डोर जैम", f"दरवाज\\w* जाम", r"door nahi khul\w*", "jam hua", "jam hai",
                 "jam ho gaya", "जाम हुआ", "जैम हुआ"],
    "fire": [r"fire(?! (?:brigade|station|engine|department|service|truck|wale))", "आग", "aag", "jal raha", "जल रहा",
             "burning", "जलने"],
    "flame": [f"flame{_W}", f"लपट{_W}", "lapat", "ज्वाला", "jwala", "लौ"],
    "explosion": ["explosion", f"explod{_W}", "blast", "blasted", "धमाका", "धमाके", "ब्लास्ट", "विस्फोट", "dhamaka"],
    "inhalation": [r"inhal\w*", "smoke inhalation", "धुएं से सांस", "धुएँ से सांस", "dhuen se saans", "धुआं निगल"],
    "smoke": [f"smok{_W}", f"dhuan{_W}", f"dhua{_W}", "धुआं", "धुंआ", "धुआ", "धुएं"],
    # ---- medical (non-injury) findings: kept as DISTINCT concepts, never folded into "injured" or generic "pain" ----
    "chest_pain": ["chest pain", "chest pains", "pain in (?:his |her |the |my )?chest", "chest (?:mein |me |main )?(?:dard|pain)",
                   "chest tightness", "chest discomfort", "chest pressure", "tightness in (?:his |her |the |my )?chest",
                   "सीने में(?: [\\w" + DEV + "]+){0,2} दर्द", "सीने का दर्द", "छाती में(?: [\\w" + DEV + "]+){0,2} दर्द",
                   "seene (?:mein|me|main)(?: \\w+){0,2} dard", "seene ka dard", "chhati (?:mein|me|main)(?: \\w+){0,2} dard",
                   "chaati (?:mein|me|main)(?: \\w+){0,2} dard", "सीने में दर्द",
                   # mixed-script / Devanagari postposition with a Latin noun: "chest में pain", "chest में दर्द", "chest मे pain"
                   "chest (?:में|मे|मैं) (?:[\\w" + DEV + "]+ ){0,2}(?:pain|dard|दर्द|तकलीफ)", "chest (?:pain|दर्द) (?:हो|है|हो रहा)",
                   "(?:pain|दर्द) (?:in|के साथ) chest", "chest (?:tight|भारी|जकड़)\\w*",
                   "चेस्ट (?:पेन|पैन|में दर्द|में पेन)", "छाती में(?: [\\w" + DEV + "]+){0,2} pain", "सीने में(?: [\\w" + DEV + "]+){0,2} pain"],
    "sweating": [r"sweat\w*", r"perspir\w*", f"पसीन{_W}", f"पसिन{_W}", "pasin\\w*", "pasine", "pasina"],
    "breathing": [r"breath\w*", "सांस", "saans", "sans"],
    "sitting": ["sitting", "seated", "sits", "sat", r"baith\w*", "बैठा", "बैठी", "बैठे", "बैठ"],
    "lying": ["lying", "laying", "lies", r"let\w*", "लेटा", "लेटी", "लेटे"],
    "fell": ["fell", "fallen", "falls", "falling", "fall", "slipped", "gir gaya", "gir gayi", "gir gaye", "gir pada", "gir padi",
             "gir pade", "गिर गया", "गिर गई", "गिर गयी", "गिर गए", "गिर पड़ा", "गिर पड़ी", "गिर पड़े"],
    "collapsed": [r"collaps\w*", "dhaam se gir\\w*", "dham se gir\\w*", "behosh hokar gir\\w*", "बेहोश होकर गिर\\w*", "धड़ाम से गिर\\w*"],
    "medical_history": ["medical history", "health history", "मेडिकल हिस्ट्री", "medical record", "bimari ki history", "बीमारी का इतिहास",
                        "purani bimari", "पुरानी बीमारी", "pichli bimari", "past illness", "pre existing (?:condition|conditions)",
                        "pre-existing (?:condition|conditions)", "known conditions?", "history of \\w+", "medical background"],
    "no_visible_injury": [r"no (?:visible |obvious |external |apparent )?(?:injur\w*|wound\w*|bleeding|blood)",
                          r"(?:cannot|can't|cant|can not|do not|don't|dont|not|didn't) (?:see|find|notice|observe) (?:any |a )?(?:visible |obvious )?(?:injur\w*|wound\w*|bleeding|blood)",
                          r"koi (?:visible |bahari )?(?:chot|injury|zakhm|khoon)(?: (?!ya )\w+)? (?:nahi|nahin|nhi)",
                          "कोई (?:दिखाई देने वाली )?(?:चोट|खून|जख्म|घाव)(?: (?!या )[\\w" + DEV + "]+)? (?:नहीं|नही)",
                          r"(?:chot|injury) (?:nahi|nahin|nhi) (?:dikh\w*|hai)", "चोट नहीं (?:दिख\\w*|है)"],
    # ---- incident-TYPE evidence (used only to validate an extractor's emergency_type; never a condition, never an injury) ----
    "medical_event": [r"heart attack", r"cardiac", r"stroke", r"seizure\w*", r"epilep\w*", r"overdos\w*", r"poison\w*", r"chok(?:e|ed|ing)",
                      r"faint\w*", r"dizz\w*", r"vomit\w*", r"allerg\w*", r"asthma", r"diabet\w*", r"pregnan\w*", r"labou?r pains?",
                      r"medical emergency", r"ambulance", r"paramedic\w*", r"unwell", r"heart (?:problem|trouble|pain)",
                      "दिल का दौरा", "हार्ट अटैक", "लकवा", "उल्टी", "चक्कर", "बीमार", "तबीयत", "एम्बुलेंस", "एंबुलेंस",
                      r"tabiyat", r"bimar", r"ulti", r"chakkar", r"dil ka daura", r"heart attack aaya"],
    "crash_event": [r"accident\w*", r"crash\w*", r"collision", r"collid\w*", r"hit by", r"ran over", r"run over", r"overturn\w*",
                    r"rolled over", r"skid\w*", "टक्कर", f"टकरा{_W}", "एक्सीडेंट", "एक्सिडेंट", "हादसा", "दुर्घटना", f"पलट{_W}", f"भिड़{_W}",
                    r"takkar", r"takra\w*", r"hadsa", r"ulat\w*", r"bhid\w*", r"thok diya"],
}
# a more specific concept absorbs the generic one it overlaps ("chest pain" is not also generic "pain"; "can't breathe" is not "breathing")
_SUPPRESS = {"pain": "chest_pain", "breathing": "breathing_difficulty"}
_CONCEPT_RX = {k: _rx(v) for k, v in CONCEPT_PATTERNS.items()}
MEDICAL_CONCEPTS = {"unconscious", "conscious", "talking", "bleeding", "injured", "pain", "breathing_difficulty", "burn", "fracture",
                    "inhalation", "chest_pain"}
INJURY_CONCEPTS = {"unconscious", "bleeding", "injured", "pain", "breathing_difficulty", "burn", "fracture", "inhalation"}
NEUTRAL_CONCEPTS = {"conscious", "talking"}
# what can justify an AMBULANCE / a "medical claim": injuries AND symptoms. A symptom (chest pain) is NOT an injury, so it is
# kept out of INJURY_CONCEPTS and handled through this wider set wherever the question is "does a caller statement support
# this medical claim?"
CLAIM_CONCEPTS = INJURY_CONCEPTS | {"chest_pain"}
# evidence that an incident of a given TYPE was described by the caller (validation of the extractor's label only)
MEDICAL_EVIDENCE_CONCEPTS = CLAIM_CONCEPTS | {"medical_event", "collapsed", "sweating"}
HAZARD_EVIDENCE_CONCEPTS = {"fire", "flame", "explosion", "smoke", "trapped"}
INCIDENT_EVIDENCE_CONCEPTS = MEDICAL_EVIDENCE_CONCEPTS | HAZARD_EVIDENCE_CONCEPTS | {"crash_event"}
_NEGATORS = {"nahi", "nahin", "nhi", "नहीं", "नही", "not", "no", "never", "without", "isn't", "wasn't", "don't", "doesn't",
             "didn't", "na", "nobody", "neither"}
_BOUNDARY = {"और", "लेकिन", "पर", "मगर", "but", "and", "while", "क्योंकि", "because", "though", "जबकि"}
# a HEDGE says "possibly": the fact may hold. An UNKNOWN says "I do not know whether": the fact is NOT stated at all.
_HEDGE_PH = ["maybe", "might", "could be", "shayad", "शायद", "possibly", "may be", "लगता है", "lagta hai", "शक", r"suspect\w*", "perhaps", "probably"]
_UNKNOWN_PH = ["पता नहीं", "नहीं पता", "pata nahi", "nahi pata", "pta nahi", "not sure", "don't know", "dont know", "do not know",
               "cannot confirm", "can't confirm", "cant confirm", "confirm nahi", "unsure", "no idea", "malum nahi", "nahi malum",
               "मालूम नहीं", "नहीं मालूम", "can't tell", "cannot tell", "cant tell", "unknown"]
_WHETHER_PH = ["या नहीं", "ya nahi", "ya nhi", "ya nahin", "or not"]
_HEDGE = _rx(_HEDGE_PH)
_UNKNOWN_LEAD = _rx(_UNKNOWN_PH)
_WHETHER_TAIL = _rx(_WHETHER_PH)
_UNCERTAIN = _rx(_HEDGE_PH + _UNKNOWN_PH + _WHETHER_PH)
_CONNECT = {"ki", "कि", "if", "whether", "ke", "kya", "क्या", "about"}
_COORD = {"ya", "या", "or", "nor"}
_DET = {"any", "koi", "कोई", "kisi", "किसी", "a", "the", "visible", "kuch", "कुछ"}


UNCERTAIN_BEFORE, UNCERTAIN_AFTER = 3, 6   # tokens around a concept in which a hedge applies to it


def _clause_bounds(tt, i, sid=None):
    lo = i
    while lo > 0 and tt[lo - 1][0] not in _BOUNDARY and (sid is None or sid[lo - 1] == sid[i]):
        lo -= 1
    hi = i
    while hi + 1 < len(tt) and tt[hi + 1][0] not in _BOUNDARY and (sid is None or sid[hi + 1] == sid[i]):
        hi += 1
    return lo, hi


def _sentence_ids(text, tt):
    ids, sid, prev = [], 0, 0
    for _t, a0, b0 in tt:
        if re.search(r"[.!?\u0964;\n]", text[prev:a0]):
            sid += 1
        ids.append(sid)
        prev = b0
    return ids


def _tok_spans(nt, starts, rx):
    out = []
    for m in rx.finditer(nt):
        ms = m.start() + (1 if nt[m.start():m.start() + 1] == " " else 0)
        ti = max(i for i, s0 in enumerate(starts) if s0 <= ms)
        tj = max(i for i, s0 in enumerate(starts) if s0 < m.end())
        out.append((ti, tj))
    return out


def concept_matches_ex(text):
    """[(concept, polarity, tok_i, tok_j, char_start, char_end, kind)].
    polarity: present | negated | uncertain.   kind (only for uncertain): "hedge" (maybe / shayad / lagta hai: the fact may hold)
    or "unknown" (the caller says they do NOT know whether it holds: "mujhe nahi pata ki usko chot lagi hai ya nahi")."""
    tt = tokens(text)
    nt = " ".join(t for t, _, _ in tt)
    starts, pos = [], 0
    for t, _, _ in tt:
        starts.append(pos)
        pos += len(t) + 1
    sid = _sentence_ids(text, tt)
    mu = medical_unknown_span(text)     # "uska medical condition nahi pata" is not a hedge on any other concept
    leads = _tok_spans(nt, starts, _UNKNOWN_LEAD)
    lead_tok = {k for a0, b0 in leads for k in range(a0, b0 + 1)}
    tails = _tok_spans(nt, starts, _WHETHER_TAIL)
    tail_tok = {k for a0, b0 in tails for k in range(a0, b0 + 1)}
    res = []
    for concept, rx in _CONCEPT_RX.items():
        for m in rx.finditer(nt):
            ms = m.start() + (1 if nt[m.start():m.start() + 1] == " " else 0)
            ti = max(i for i, s in enumerate(starts) if s <= ms)
            tj = max(i for i, s in enumerate(starts) if s < m.end())
            inside = {t for t, _, _ in tt[ti:tj + 1]}
            lo, hi = _clause_bounds(tt, ti, sid)
            # negators belonging to an "I do not know" phrase negate the KNOWLEDGE, not the concept
            def _negs(rng):
                return {tt[k][0] for k in rng if 0 <= k < len(tt) and sid[k] == sid[ti] and k not in lead_tok and k not in tail_tok
                        and tt[k][0] in _NEGATORS}
            i0 = ti
            for _ in range(2):                       # "didn't see ANY flames", "koi chot nahi": skip determiners
                if i0 > 0 and tt[i0 - 1][0] in _DET:
                    i0 -= 1
            neg = bool(_negs(list(range(max(0, i0 - 2), ti)) + list(range(tj + 1, tj + 3))))
            if not neg and tj + 1 < len(tt) and tt[tj + 1][0] in _COORD and sid[tj + 1] == sid[ti]:
                # "koi flames YA aag nahi dekhi": a negator after a disjunction distributes over the earlier item
                # (but "chot lagi hai ya nahi" is a whether-question, not a negation: the negator must not follow at once)
                if tj + 3 < len(tt) and tt[tj + 2][0] not in _NEGATORS:
                    neg = bool(_negs(range(tj + 3, tj + 5)))
            if not neg and ti > 0 and tt[ti - 1][0] in _COORD and sid[ti - 1] == sid[ti]:
                # "didn't see any flames OR fire": the earlier negator also covers the item after the disjunction
                neg = bool(_negs(range(max(0, ti - 6), ti - 1)))
            # hedging counts only NEAR the concept (and inside its sentence)
            wlo, whi = max(lo, ti - (6 if concept == "medical_history" else UNCERTAIN_BEFORE)), min(hi, tj + UNCERTAIN_AFTER)
            local = " ".join(t for k, (t, a0, _b0) in enumerate(tt[wlo:whi + 1], wlo)
                             if not (mu and concept != "medical_history" and mu[0] <= a0 < mu[1]))
            kind = None
            if not inside & _NEGATORS and neg:
                pol = "negated"
            elif _UNCERTAIN.search(local) or _lead_frame(tt, sid, leads, tails, ti, tj):
                pol, kind = "uncertain", None
                frame = _lead_frame(tt, sid, leads, tails, ti, tj)
                if frame or (_UNKNOWN_LEAD.search(local) and not _HEDGE.search(local) and _adjacent_unknown(leads, tails, ti, tj, sid)):
                    kind = "unknown"
                elif _HEDGE.search(local):
                    kind = "hedge"
                else:
                    kind = "hedge" if not _WHETHER_TAIL.search(local) else "unknown"
            else:
                pol = "present"
            res.append((concept, pol, ti, tj, tt[ti][1], tt[tj][2], kind))
    if res:
        res = [r for r in res if not any(o[0] == _SUPPRESS.get(r[0]) and o[2] <= r[3] and r[2] <= o[3] for o in res)]
    return res


def _lead_frame(tt, sid, leads, tails, ti, tj):
    """Is the concept inside a "do not know whether ..." frame?  (a) 'mujhe nahi pata ki <...concept...>' / "I don't know if
    <...>" earlier in the same sentence, or (b) '<concept ...> hai ya nahi' / '... or not' right after it."""
    for a0, b0 in leads:
        if b0 < ti and sid[b0] == sid[ti] and ti - b0 <= 14 and any(tt[k][0] in _CONNECT for k in range(b0 + 1, min(b0 + 3, len(tt)))) \
                and not any(tt[k][0] in _BOUNDARY for k in range(b0 + 1, ti)):
            return True
    for a0, b0 in tails:
        if a0 > tj and sid[a0] == sid[tj] and a0 - tj <= 6 and not any(tt[k][0] in _BOUNDARY for k in range(tj + 1, a0)):
            return True
    return False


def _adjacent_unknown(leads, tails, ti, tj, sid):
    """'chot ka pata nahi' / 'not sure injured': the not-knowing phrase touches the concept (<=3 tokens after, <=2 before)."""
    return any((a0 > tj and a0 - tj <= 3) or (b0 < ti and ti - b0 <= 2) for a0, b0 in leads)


def concept_matches(text):
    """[(concept, polarity, tok_i, tok_j, char_start, char_end)]; polarity present | negated | uncertain."""
    return [r[:6] for r in concept_matches_ex(text)]


def concepts_in(text):
    rank = {"present": 3, "uncertain": 2, "negated": 1}
    out = {}
    for c, pol, *_ in concept_matches(text):
        if rank[pol] > rank.get(out.get(c), 0):
            out[c] = pol
    return out


_COUNTISH = re.compile(r"\b(?:people|persons?|passengers?|occupants?|adults?|car|vehicle|van|truck|bike|lok|log|one|two|three|"
                       r"four|total|damaged)\b|लोग|कार|गाड़ी|दो|तीन|चार", re.I)


def _ctx_polarity(evidence, source_text=None, span=None):
    """concept -> present | uncertain (hedge) | unknown | negated, for the EVIDENCE.  A quote the model cut short
    ("usko koi chot") is read in the caller's FULL sentence ("...nahi pata ki usko koi chot lagi hai ya nahi"), so a
    truncated quote can never turn a not-known statement into a stated fact."""
    rank = {"present": 4, "uncertain": 3, "unknown": 2, "negated": 1}
    if source_text and span:
        ms = [m for m in concept_matches_ex(source_text) if m[4] < span[1] and m[5] > span[0]]
    else:
        ms = concept_matches_ex(evidence or "")
    out = {}
    for c, pol, *_x, kind in ms:
        p = "unknown" if (pol == "uncertain" and kind == "unknown") else pol
        if rank[p] > rank.get(out.get(c), 0):
            out[c] = p
    return out


def condition_supported(condition, evidence, source_text=None, span=None):
    """Does the EVIDENCE mean what the CONDITION says? -> (ok, attribution, reason).
    Label concepts must appear (present, or hedged -> attribution 'uncertain') in the evidence; a negated, not-known or
    absent concept fails. A label with no recognised concept must be a verbatim restatement and not a count/vehicle phrase.
    With `source_text`/`span` (the caller sentence the quote sits in) the polarity is read in that full sentence."""
    label = condition if isinstance(condition, str) else ""
    ev = evidence if isinstance(evidence, str) else ""
    lc = {c for c in concepts_in(label) if c in MEDICAL_CONCEPTS}
    ec = _ctx_polarity(ev, source_text, span)
    if lc:
        attrib, missing, unknown = "stated", [], []
        for c in lc:
            pol = ec.get(c)
            if pol == "present":
                continue
            if pol == "uncertain":
                attrib = "uncertain"
                continue
            (unknown if pol == "unknown" else missing).append(c)
        if unknown:
            return False, None, f"caller said they do not know whether this holds: {', '.join(sorted(unknown))}"
        if missing:
            return False, None, f"evidence does not support: {', '.join(sorted(missing))}"
        return True, attrib, "meaning supported"
    lt = [t for t, _, _ in tokens(label)]
    et = [t for t, _, _ in tokens(ev)]
    if not lt or _COUNTISH.search(label):
        return False, None, "label is not a condition (count / vehicle phrase)"
    if all(any(_tok_match(a, b) for b in et) for a in lt):
        return True, "stated", "verbatim restatement"
    return False, None, "label not found in evidence"


_LABEL_NOISE = {"one", "ek", "two", "the", "a", "an", "driver", "passenger", "child", "person", "man", "woman", "car", "is", "are",
                "was", "his", "her", "of", "एक", "है"}


def canonical_condition(label):
    """'one driver conscious' -> ('conscious', 'conscious'). The key de-duplicates the same fact stated twice."""
    toks = [t for t, _, _ in tokens(label) if t not in _LABEL_NOISE]
    concepts = [c for c in concepts_in(label) if c in MEDICAL_CONCEPTS]
    return (" ".join(toks) if toks else (concepts[0] if concepts else label)), (concepts[0] if len(concepts) == 1 else None)


# ------------------------------------------------------------------ roles / vehicles
_ROLE_RX = {
    "driver": _rx(["driver", "ड्राइवर", "ड्रायवर", "ड्राईवर", "chalak", "चालक"]),
    "front": _rx(["front passenger", "front seat", "फ्रंट पैसेंजर", "फ्रंट सीट", "आगे वाली सीट", "aage wali seat", "co driver", "codriver"]),
    "rear": _rx(["back seat", "backseat", "rear seat", "back mein", "पिछली सीट", "पीछे की सीट", "बैकसीट", "बैक सीट",
                 f"पीछे बैठ{_W}", f"peeche baith{_W}"]),
    "rearw": _rx(["rear", "behind", "पीछे", "peeche", "peechhe", "back"]),     # weak: only with a child / passenger
    "child": _rx(["child", "children", "kid", "kids", "baby", "toddler", "infant", "bachcha", "bachche", "bacha", "बच्चा",
                  "बच्चे", "बच्ची", "बालक"]),
    "passenger": _rx(["passengers?", "पैसेंजर", "पैसेन्जर", "सवारी", "occupants?", "सवार"]),
    "witness": _rx(["witness", "passerby", "passer by", "bystander", "राहगीर", "गवाह"]),
}
VEHICLE_WORDS = {
    "car": ["car", "कार", "gaadi", "गाड़ी", "गाडी", "gadi"], "van": ["van", "वैन", "वान", "वाना"],
    "truck": ["truck", "ट्रक", "lorry", "लॉरी"], "bus": ["bus", "बस"],
    "motorcycle": ["bike", "बाइक", "motorcycle", "motorbike", "scooter", "स्कूटर", "scooty", "स्कूटी"],
    "auto": ["auto", "ऑटो", "rickshaw", "रिक्शा", "tempo", "टेंपो"], "taxi": ["taxi", "cab", "कैब", "टैक्सी"],
    "jeep": ["jeep", "जीप", "suv"], "tractor": ["tractor", "ट्रैक्टर"],
}
_VEH_RX = {k: _rx(v) for k, v in VEHICLE_WORDS.items()}
_PERSON_WORDS = _rx(["people", "person", "persons", "passenger", "passengers", "occupant", "occupants", "driver", "child",
                     "children", "kid", "baby", "man", "men", "woman", "women", "boy", "girl", "adult", "adults", "lady", "rider",
                     "pedestrian", "caller", "aadmi", "आदमी", "औरत", "महिला", "लोग", "log", "बच्चा", "बच्चे", "लड़का", "लड़की",
                     "व्यक्ति", "ड्राइवर", "पैसेंजर", "सवारी", "father", "mother", "brother", "sister", "friend", "wife", "husband",
                     "son", "daughter", "uncle", "aunty", "grandfather", "grandmother"])
_NUM = {"one": 1, "ek": 1, "एक": 1, "1": 1, "two": 2, "do": 2, "दो": 2, "2": 2, "three": 3, "teen": 3, "तीन": 3, "3": 3,
        "four": 4, "char": 4, "चार": 4, "4": 4, "five": 5, "paanch": 5, "panch": 5, "पांच": 5, "5": 5, "six": 6, "6": 6, "छह": 6}
_PLURAL = _rx(["people", "persons", "passengers", "occupants", "adults", "children", "kids", "men", "women", "lok", "log", "लोग", "बच्चे"])
_COUNT_RX = re.compile(r"(?:^| )(one|ek|एक|two|do|दो|three|teen|तीन|four|char|चार|five|paanch|panch|पांच|\d)"
                       r"(?: [\w" + DEV + r"']+){0,2} (?:people|persons|passengers|occupants|adults|lok|log|लोग|सवार|सवारी|पैसेंजर|passenger)(?= |$)")
_TOTAL = _rx(["total", "कुल", "in total", "altogether", "सब मिलाकर", "all together"])
_ANOTHER = _rx(["ek aur", "एक और", "another", "one more", "additional", "aur ek", "और एक"])


def role_mentions(text):
    """[(role_key, tok_i, tok_j, char_start, char_end)]; adjacent seat+child / front+passenger words merge."""
    tt = tokens(text)
    nt = " ".join(t for t, _, _ in tt)
    starts, pos = [], 0
    for t, _, _ in tt:
        starts.append(pos)
        pos += len(t) + 1
    found = []
    for role, rx in _ROLE_RX.items():
        for m in rx.finditer(nt):
            ms = m.start() + (1 if nt[m.start():m.start() + 1] == " " else 0)
            ti = max(i for i, s in enumerate(starts) if s <= ms)
            tj = max(i for i, s in enumerate(starts) if s < m.end())
            found.append([role, ti, tj])
    found.sort(key=lambda x: (x[1], x[2]))
    pairs = ({"rear", "child"}, {"front", "passenger"}, {"front", "child"}, {"rear", "passenger"},
             {"rearw", "child"}, {"rearw", "passenger"}, {"rearw", "rear"})
    merged = []
    for f in found:
        if merged and f[1] <= merged[-1][2] + 4 and {f[0], merged[-1][0]} in pairs:
            prev = merged[-1]
            prev[0] = "+".join(sorted({*prev[0].split("+"), f[0]}))
            prev[2] = max(prev[2], f[2])
        elif merged and f[0] == merged[-1][0] and f[1] <= merged[-1][2] + 1:
            merged[-1][2] = max(merged[-1][2], f[2])
        else:
            merged.append(f)
    # a weak rear word alone ("rear-ended", "peeche se takkar") is not a person
    merged = [m for m in merged if m[0] != "rearw"]
    return [(r.replace("rearw", "rear"), ti, tj, tt[ti][1], tt[tj][2]) for r, ti, tj in merged]


def slot_for(role_key):
    """role_key -> (slot, role, age_group)"""
    parts = set(role_key.split("+"))
    if "witness" in parts:
        return "witness", "witness", None
    if "front" in parts and "child" in parts:
        return "child", "front_passenger", "child"
    if "child" in parts and "rear" in parts:
        return "rear_passenger", "rear_passenger", "child"
    if "child" in parts:
        return "child", "child", "child"
    if "front" in parts:
        return "front_passenger", "front_passenger", None
    if "driver" in parts:
        return "driver", "driver", None
    if "rear" in parts:
        return "rear_passenger", "rear_passenger", None
    if "passenger" in parts:
        return "passenger", "passenger", None
    return None, None, None


def vehicle_type_in(text):
    nt = _nt(text)
    for k, rx in _VEH_RX.items():
        if rx.search(nt):
            return k
    return None


def classify_entry(description):
    """affected_people description -> ('vehicle'|'group'|'person', count). A human word wins over a vehicle word."""
    nt = _nt(description)
    if not nt:
        return "person", None
    if not _PERSON_WORDS.search(nt) and vehicle_type_in(description):
        return "vehicle", None
    m = _COUNT_RX.search(nt)
    big = [n for n in (_NUM[w] for w in nt.split() if w in _NUM) if n >= 2]
    singular = bool(re.search(r"(?:^| )(?:driver|child|kid|baby|passenger|ड्राइवर|बच्चा|पैसेंजर)(?= |$)", nt))
    if big and not singular:
        return "group", max(big)
    if _PLURAL.search(nt) and not singular:
        return "group", (_NUM[m.group(1)] if m else None)
    return "person", None


def _pretext_hits(text):
    """Benign-errand words (pizza, taxi, groceries ...), shared with the contextual help detector so both agree on them."""
    try:
        from implicit_help_agent import pretext_hits
        return pretext_hits(text)
    except Exception:  # noqa: BLE001 -- the detector is optional here; no pretext knowledge -> no filtering
        return []


def caller_concepts(ct):
    """{concept: [(turn, text)]} for concepts the CALLER affirmed (present or hedged; never negated / not-known)."""
    out = {}
    for t in ct:
        for c, pol, _i, _j, a0, b0, kind in concept_matches_ex(t["text"]):
            if pol == "present" or (pol == "uncertain" and kind == "hedge"):
                out.setdefault(c, []).append((t["turn"], t["text"][a0:b0]))
    return out


def benign_quantity_turn(turn):
    """A caller turn that is an ordinary errand ("two pizzas", "a taxi for 3 people") and states no incident concept.
    Numbers in it are quantities of the errand, never an occupant count."""
    if not _pretext_hits(turn["text"]):
        return False
    return not (set(caller_concepts([turn])) & INCIDENT_EVIDENCE_CONCEPTS)


def without_errand_sentences(text):
    """The caller's words minus sentences that are plain errands ("I ordered pizza for two people"): a quantity there is
    the errand's, never a head-count, even when another sentence of the same turn does describe an incident."""
    parts = re.split(r"(?<=[.!?\u0964\n])\s*", text or "")
    keep = [x for x in parts if x.strip() and not (_pretext_hits(x) and not (set(caller_concepts([{"turn": 0, "text": x}])) & INCIDENT_EVIDENCE_CONCEPTS))]
    return " ".join(keep)


def occupant_context(ct, people):
    """May a head-count in the caller's words be read as people involved in an INCIDENT? Needs caller-grounded incident
    context: a vehicle role / patient already identified, an affirmed injury / medical / crash / hazard concept, or a
    vehicle mentioned outside an errand. A bare number of people ("do logon ke liye") never qualifies."""
    if any(p["role"] in ("driver", "front_passenger", "rear_passenger", "child", "patient") for p in people.values()):
        return True, "identified vehicle occupant / patient"
    used = [t for t in ct if not benign_quantity_turn(t)]
    found = set(caller_concepts(used)) & INCIDENT_EVIDENCE_CONCEPTS
    if found:
        return True, "caller-stated " + ", ".join(sorted(found))
    for t in used:
        if vehicle_type_in(t["text"]):
            return True, "vehicle mentioned by the caller"
    return False, "no caller-stated incident, injury, hazard or vehicle"


_HOME_ONLY = {"home", "house", "my home", "my house", "at home", "ghar", "mere ghar", "apne ghar", "घर", "मेरे घर", "अपने घर", "घर पर", "घर पे"}


def _generic_home(loc):
    return isinstance(loc, str) and ntext(loc) in {ntext(x) for x in _HOME_ONLY}


def incident_evidence(ct, final, svc_out, veh_out, hz):
    """What the CALLER said that supports each kind of incident -> {"medical": [...], "crash": [...], "hazard": [...], "other": [...]}.
    Lists hold short human-readable strings; empty lists mean 'nothing stated'. Pure; no model output is trusted here."""
    cc = caller_concepts(ct)
    med = [f'{c}: "{e}"' for c in sorted(MEDICAL_EVIDENCE_CONCEPTS & set(cc)) for _t, e in cc[c][:1]]
    for p in final:
        if p.get("symptoms") or p.get("signs"):
            med.append(f'{p.get("description")}: symptom/sign stated')
        elif any(set(concepts_in(c["condition"])) & CLAIM_CONCEPTS for c in p.get("conditions") or []):
            med.append(f'{p.get("description")}: condition stated')
    if any(s.get("service") == "ambulance" and s.get("evidence_verified") for s in svc_out):
        med.append("ambulance need stated with caller evidence")
    crash = [f'{c}: "{e}"' for c in ("crash_event",) for _t, e in cc.get(c, [])[:1]]
    haz = [f'{c}: "{e}"' for c in sorted(HAZARD_EVIDENCE_CONCEPTS & set(cc)) for _t, e in cc[c][:1]]
    if hz and hz.get("fire_status") not in (None, "none"):
        haz.append(f'fire status: {hz.get("fire_status")}')
    other = []
    if any(v.get("evidence_verified") and v.get("category") != "delivery_vehicle_unclear" for v in veh_out):
        other.append("vehicle stated by the caller")
    if any(p["role"] in ("driver", "front_passenger", "rear_passenger", "child") for p in final):
        other.append("vehicle occupant role stated by the caller")
    return {"medical": med, "crash": crash, "hazard": haz, "other": other}


_CRIME_RX = re.compile(
    r"chori|चोरी|चोर\b|theft|thie[fv]|robb\w*|burglar\w*|break\w*\s+in(?:to)?|broke\s+in(?:to)?|broken\s+in(?:to)?|intruder|trespass\w*|attack\w*|हमला|hamla|threat\w*|धमकी|dhamki|dhamkaa|weapon|gun\b|knife|"
    r"चाकू|chaku|गोली|goli|follow\w*\s+(?:me|kar)|stalk\w*|पीछा|peecha|assault\w*|kidnap\w*|अपहरण|apharan|violen\w*|मारपीट|marpeet|"
    r"hitting|beating|beat\s+(?:me|him|her)|maar\s*(?:raha|rahe|rahi|pit)|मार\s*(?:रहा|रहे|रही|पीट)|harass\w*|mugg\w*|snatch\w*|murder|खून\s*कर|"
    r"domestic|abus\w*|molest\w*|rape|eve.?teas\w*|dacoit\w*|डकैती|lutera|लुटेरा|loot\w*|लूट", re.I)


def crime_stated(text):
    """Did the caller describe a crime or a threat? (rule vocabulary; used only to VALIDATE a police / personal-safety label.)"""
    return bool(_CRIME_RX.search(ntext(text or "")) or _CRIME_RX.search(text or ""))


def validate_incident_claims(out, ct, final, svc_out, veh_out, hz):
    """Validate the EXTRACTOR's emergency_type / severity against caller-grounded evidence (in place on `out`).

    medical_emergency needs a stated symptom / injury / medical event / ambulance request; accident and fire need some
    caller-stated incident evidence; other labels are not validated here. When a label is NOT supported the model's proposal is
    kept in `model_proposal` (audit), emergency_type and severity become "unknown" and `incident_established` is False.
    A bare "yes" to a dispatcher question, a quantity, an adapter score or a food order is never incident evidence.
    Severity RULES are untouched: this only decides whether there is an established incident to apply them to."""
    ev = incident_evidence(ct, final, svc_out, veh_out, hz)
    et = out.get("emergency_type") or "unknown"
    anything = any(ev.values())
    if et == "medical_emergency":
        supported = bool(ev["medical"]) or (anything and not ev["medical"])      # other incident evidence: label kept, but flagged
        confirmed = bool(ev["medical"])
        reason = None if anything else "no symptom, injury, medical event or ambulance request was stated by the caller"
    elif et in ("accident", "fire"):
        supported = confirmed = anything
        reason = None if anything else f"no {et}-related statement by the caller (no vehicle, crash, injury, hazard or fire)"
    elif et in ("unknown", "other", "unknown_other", None):
        supported, confirmed, reason = False, anything, None
    elif et in ("personal_safety", "police_security"):
        caller_said = " ".join(t.get("text") or "" for t in ct)
        # Only second-guessed when the caller DID describe something else (a medical problem, a hazard, a crash) and no crime:
        # a vague "someone is outside, please help" stays as before (that is implicit-help territory, not a wrong label).
        alt = bool(ev["medical"] or ev["hazard"] or ev["crash"])
        supported = confirmed = crime_stated(caller_said) or not alt
        reason = None if supported else "the caller described no crime or threat, but did describe something else"
    else:
        supported = confirmed = True                    # label not validated here (no vocabulary to check it against)
        reason = None
    status = "supported" if confirmed else ("not_confirmed_by_medical_facts" if supported else "rejected")
    val = {"status": status, "model_emergency_type": et, "model_severity": out.get("severity"),
           "grounded_evidence": ev, "reason": reason,
           "note": "The extractor's label is accepted only when the caller's own words support it."}
    if et in ("unknown", "other", "unknown_other", None):
        out["incident_established"] = anything
        val["status"] = "no_type_claimed"
        out["emergency_validation"] = val
        return
    if supported:
        out["incident_established"] = True
        out["emergency_validation"] = val
        return
    out["model_proposal"] = {"emergency_type": et, "severity": out.get("severity"), "required_service": out.get("required_service"),
                             "status": "REJECTED - not supported by anything the caller said; kept for audit only"}
    if et in ("personal_safety", "police_security") and (ev["medical"] or ev["hazard"] or ev["crash"]):
        # the model's label is wrong but the caller DID describe something else: use what the caller's words show
        new_type = "medical_emergency" if ev["medical"] else "fire" if ev["hazard"] else "accident"
        out["emergency_type"] = new_type
        out["type_corrected"] = {"from": et, "to": new_type, "basis": "the caller described no crime or threat, but did describe "
                                 + ("a medical problem" if ev["medical"] else "a hazard" if ev["hazard"] else "a crash"),
                                 "evidence": (ev["medical"] or ev["hazard"] or ev["crash"])[:2]}
        if out.get("required_service") in ("police",):
            out["required_service"] = "unknown"          # the model's police need rested on the wrong type
        out["incident_established"] = True
        val["status"] = "type_corrected"
        out["emergency_validation"] = val
        return
    out["emergency_type"] = "unknown"
    out["severity"] = "unknown"
    out["incident_established"] = False
    out["emergency_validation"] = val


def occupant_count(turns):
    """Head-count from CALLER turns. 'total ... three' fixes it; 'ek aur / another' adds one; otherwise the largest
    number stated so far. -> {"count", "evidence"}"""
    count, ev = None, []
    for turn in caller_turns(turns):
        nt = _nt(turn["text"])
        mentions = [_NUM[m.group(1)] for m in _COUNT_RX.finditer(nt)]
        if _TOTAL.search(nt) and mentions:
            count = mentions[-1]
            ev.append({"turn": turn["turn"], "text": turn["text"], "stated": count, "total": True})
        elif _ANOTHER.search(nt) and count is not None:
            count += 1
            ev.append({"turn": turn["turn"], "text": turn["text"], "stated": "+1", "total": False})
        elif mentions:
            count = mentions[-1] if count is None else max(count, mentions[-1])
            ev.append({"turn": turn["turn"], "text": turn["text"], "stated": mentions[-1], "total": False})
    return {"count": count, "evidence": ev}


# ------------------------------------------------------------------ clause-bound conditions
_BODY = {"forehead": ["forehead", "माथे", "माथा", "maathe", "mathe", "maatha", "matha"], "head": ["head", "sar", "सर", "सिर"], "face": ["face", "चेहरे", "चेहरा"],
         "leg": ["leg", "पैर", "टांग"], "arm": ["arm", "hand", "हाथ"], "chest": ["chest", "सीने", "सीना"], "stomach": ["stomach", "पेट"],
         "nose": ["nose", "नाक"], "mouth": ["mouth", "मुंह"]}
_BODY_RX = {k: _rx(v) for k, v in _BODY.items()}


# states that cannot hold together: the later statement about the same person wins
_EXCLUSIVE = {"unconscious": {"conscious", "talking"}, "conscious": {"unconscious"}, "talking": {"unconscious"}}


_MED_WORD = _rx(["condition", "कंडीशन", "कन्डीशन", "halat", "हालत", "medical", "मेडिकल", "injur\\w*", "चोट", "chot", "health"])
_UNKNOWN_RX = _rx(["नहीं पता", "पता नहीं", "pata nahi", "nahi pata", "don't know", "dont know", "do not know", "not sure", "unknown",
                   "no idea", "नहीं मालूम", "malum nahi", "can't tell", "cannot tell", "नहीं बता"])


def medical_unknown_span(text):
    """Char span (start, end) of a statement like "uska medical condition mujhe nahi pata" / "I don't know his condition":
    the caller explicitly says the person's medical state is NOT known. Not an injury, not an entrapment claim."""
    tt = tokens(text)
    sid = _sentence_ids(text, tt)
    for i, (t, a, b) in enumerate(tt):
        if _MED_WORD.search(t):
            lo = i
            while lo > 0 and i - lo < 3 and sid[lo - 1] == sid[i]:
                lo -= 1
            hi = i
            while hi + 1 < len(tt) and hi - i < 6 and sid[hi + 1] == sid[i]:     # a statement ends with its sentence
                hi += 1
            window = " ".join(x for x, _, _ in tt[lo:hi + 1])
            m = _UNKNOWN_RX.search(window)
            if m:
                # extend left to include the owner ("uska", "बच्चे की") and right through the unknown phrase
                j = hi
                while j > i and not _UNKNOWN_RX.search(" ".join(x for x, _, _ in tt[i:j + 1])):
                    j -= 1
                j = min(len(tt) - 1, hi) if not _UNKNOWN_RX.search(" ".join(x for x, _, _ in tt[i:j + 1])) else j
                # shrink j to just past the unknown phrase
                while j > i and _UNKNOWN_RX.search(" ".join(x for x, _, _ in tt[i:j])):
                    j -= 1
                j = min(len(tt) - 1, j + 1)
                k = i
                while k > lo and tt[k - 1][0] in {"उसका", "उसकी", "uska", "uski", "its", "his", "her", "their", "की", "ka", "ki", "का",
                                                    "बच्चे", "बच्चा", "बच्ची", "bachche", "bachcha", "भी", "the", "उनकी", "unki"}:
                    k -= 1
                return tt[k][1], tt[j][2]
    return None


# "no OTHER visible injury is confirmed" / "kisi aur ki injury" talks about people nobody has been identified as; it is not a
# statement about the person named in the same sentence ("driver ke alawa" = everyone EXCEPT the driver)
_OTHERS_RX = re.compile(r"kisi\s+(?:aur|or|dusre|doosre)|किसी\s+(?:और|दूसरे)|anyone\s+else|anybody\s+else|\bothers\b|\bbaaki\b|\bbaki\b|बाकी|"
                        r"other\s+(?:people|persons|passengers|occupants)|other\s+than|ke\s+alawa|के\s+अलावा|apart\s+from|\bexcept\b|\bbesides\b", re.I)


def _sentence_text_at(text, tt, sid, k):
    ids = [i for i in range(len(tt)) if sid[i] == sid[k]]
    return text[tt[ids[0]][1]:tt[ids[-1]][2]]


def unknown_frame_spans(text):
    """Char spans of caller statements that say a medical state is NOT known ('uski condition mujhe nahi pata',
    'mujhe nahi pata ki usko chot lagi hai ya nahi', "I don't know if he is hurt"). Nothing inside them is a stated fact."""
    spans = []
    mu = medical_unknown_span(text)
    if mu:
        spans.append(mu)
    tt = tokens(text)
    if not tt:
        return spans
    sid = _sentence_ids(text, tt)
    for concept, pol, ti, tj, c0, c1, kind in concept_matches_ex(text):
        if pol == "uncertain" and kind == "unknown" and concept in MEDICAL_CONCEPTS \
                and not _OTHERS_RX.search(_sentence_text_at(text, tt, sid, ti)):
            ids = [k for k in range(len(tt)) if sid[k] == sid[ti]]
            spans.append((tt[ids[0]][1], tt[ids[-1]][2]))
    return spans


def clause_conditions(turn):
    """Conditions the caller stated, bound to the role mentioned just before them (a role owns the text up to the
    next role mention in the same turn). Concepts before any role mention are attached to nobody."""
    text, tt = turn["text"], tokens(turn["text"])
    mentions = [m for m in role_mentions(text) if "witness" not in m[0]]
    if not mentions or not tt:
        return []
    cm = [c for c in concept_matches_ex(text) if c[0] in MEDICAL_CONCEPTS | {"trapped", "door_jam"}]
    out = []
    mu = medical_unknown_span(text)
    if mu:
        # concepts INSIDE the "condition unknown" statement are not conditions ("medical condition" is not "injury")
        cm = [c for c in cm if not (mu[0] <= c[4] and c[5] <= mu[1])]
    skip_spans = unknown_frame_spans(text)
    sid = _sentence_ids(text, tt)
    for idx, (role, ti, tj, cs, ce) in enumerate(mentions):
        seg_end = mentions[idx + 1][1] if idx + 1 < len(mentions) else len(tt)
        if mu:
            owner = next((i for i, (_, a, b) in enumerate(tt) if a >= mu[0]), None)
            if owner is not None and ti <= owner < seg_end:
                out.append({"role_key": role, "condition": "medical condition unknown", "concept": "medical_unknown",
                            "evidence": text[mu[0]:mu[1]], "attribution": "stated", "turn": turn["turn"], "source_text": text})
        for concept, pol, a, b, c0, c1, kind in cm:
            if not (ti <= a < seg_end):
                continue
            if pol == "uncertain" and kind == "unknown":
                # "mujhe nahi pata ki usko chot lagi hai ya nahi": the state is NOT KNOWN. It is not an injury, not a
                # hedged injury - a medical-unknown statement for this person (entrapment / hazards are untouched).
                if concept in MEDICAL_CONCEPTS and not _OTHERS_RX.search(_sentence_text_at(text, tt, sid, a)):
                    ids = [k for k in range(len(tt)) if sid[k] == sid[a]]
                    out.append({"role_key": role, "condition": "medical condition unknown", "concept": "medical_unknown",
                                "evidence": text[tt[ids[0]][1]:tt[ids[-1]][2]], "attribution": "stated",
                                "turn": turn["turn"], "source_text": text, "unknown_about": concept})
                continue
            if pol == "negated":
                if concept in ("unconscious", "conscious", "talking", "bleeding", "injured"):
                    out.append({"role_key": role, "condition": concept, "concept": concept, "evidence": text[tt[max(0, a - 2)][1]:tt[b + 2 if b + 2 < len(tt) else b][2]],
                                "attribution": "stated", "turn": turn["turn"], "source_text": text, "negated": True})
                continue
            lo, hi = _clause_bounds(tt, a)
            if concept in ("trapped", "door_jam"):
                end_i = min(hi, seg_end - 1)
                # stop before any "...uska medical condition / usko chot ... nahi pata": a separate statement
                while end_i > a and any(sp[0] <= tt[end_i][1] < sp[1] for sp in skip_spans):
                    end_i -= 1
                ev = text[tt[lo][1]:tt[max(end_i, b)][2]]
                label = {"trapped": "trapped", "door_jam": "door jammed"}[concept]
            else:
                ev = text[tt[max(lo, a - 2)][1]:tt[b][2]]
                label = "chest pain" if concept == "chest_pain" else concept
                if concept in ("bleeding", "injured", "burn", "fracture", "pain"):
                    window = " ".join(t for t, _, _ in tt[max(lo, a - 3):min(hi, b + 4) + 1])
                    part = next((k for k, rx in _BODY_RX.items() if rx.search(window)), None)
                    label = f"{concept} {part}" if part else concept
            out.append({"role_key": role, "condition": label, "concept": concept, "evidence": ev,
                        "attribution": "uncertain" if pol == "uncertain" else "stated", "turn": turn["turn"],
                        "source_text": text})
    return out


# ------------------------------------------------------------------ setting / hazards
_STRUCTURE_RX = _rx(["building", "बिल्डिंग", "basement", "बेसमेंट", "floor", "फ्लोर", "flat", "फ्लैट", "apartment", "अपार्टमेंट",
                     "house", "ghar", "घर", "makan", "मकान", "factory", "फैक्ट्री", "godown", "गोदाम", "dukaan", "दुकान", "shop",
                     "office", "ऑफिस", "mall", "school", "स्कूल", "hospital", "अस्पताल", "room", "कमरा", "kitchen", "रसोई", "hotel",
                     "होटल", "इमारत", "warehouse", "lift", "लिफ्ट", "elevator", "tower", "टावर", "hostel", "हॉस्टल"])
_ROAD_RX = _rx(["accident", "एक्सीडेंट", "एक्सिडेंट", "collision", "takkar", "टक्कर", "highway", "हाईवे", "flyover", "फ्लाईओवर",
                "road", "रोड", "signal", "traffic", "bonnet", "सड़क", "sadak", "crash", "hadsa", "हादसा"])


def _road_affirmed(nt):
    """Is a road / accident word stated as TRUE?  "There was no accident" / "accident nahi hua" does not describe a road incident."""
    toks = nt.split()
    starts, pos = [], 0
    for w in toks:
        starts.append(pos)
        pos += len(w) + 1
    for m in _ROAD_RX.finditer(nt):
        ms = m.start() + (1 if nt[m.start():m.start() + 1] == " " else 0)
        ti = max(i for i, s in enumerate(starts) if s <= ms)
        tj = max(i for i, s in enumerate(starts) if s < m.end())
        if not (negated_near(toks, ti, tj)):
            return True
    return False


def negated_near(toks, ti, tj, before=3, after=3):
    """A negator within `before` tokens ahead of / `after` tokens behind the span [ti, tj] (normalised tokens)."""
    win = list(range(max(0, ti - before), ti)) + list(range(tj + 1, min(len(toks), tj + 1 + after)))
    return any(toks[k] in _NEGATORS for k in win)


def incident_setting(text):
    """'vehicle' | 'structure' | 'both' | 'unknown' from caller words only."""
    nt = _nt(text)
    veh = vehicle_type_in(text) is not None or _road_affirmed(nt)
    struct = bool(_STRUCTURE_RX.search(nt))
    return "both" if veh and struct else "vehicle" if veh else "structure" if struct else "unknown"


_KNOWN_SMOKE_SRC = {"bonnet": re.compile(r"bonnet|bonet|बोनट|बॉनेट|बोनेट", re.I), "engine": re.compile(r"engine|इंजन", re.I),
                    "tyre": re.compile(r"tyre|tire|टायर", re.I)}
# words that say WHERE ON the vehicle smoke is seen ("front side"), not WHAT is producing it
_POSITION_WORDS = {"front", "back", "rear", "side", "left", "right", "top", "bottom", "under", "aage", "peeche", "niche", "neeche",
                   "upar", "andar", "bahar", "saamne", "samne", "taraf", "hissa", "part", "ek", "the", "of", "wale", "wali",
                   "आगे", "पीछे", "नीचे", "ऊपर", "अंदर", "बाहर", "साइड", "फ्रंट", "बैक", "लेफ्ट", "राइट", "सामने", "तरफ", "हिस्से", "से", "ek"}
_POSTPOS = {"ke", "ki", "ka", "के", "की", "का", "mein", "में", "par", "पर", "se", "से"}
_SMOKE_W = r"(?:smoke|धुआं|धुंआ|धुआ|dhuan|dhua|dhuaan)"
_SMOKE_FROM = re.compile(r"((?:[\w" + DEV + r"']+\s+){0,3}?[\w" + DEV + r"']+)\s+(?:में से|मे से|mein se|se|से|में|mein)\s+(?:\S+\s+){0,2}?" + _SMOKE_W, re.I)
_CAUSE_Q = re.compile(r"(?:kis|kya|kaun\w*|क्या|किस)\s+(?:wajah|vajah|karan|reason|cause|वजह|कारण)|\b(?:wajah|vajah|karan|cause|source)\b|"
                      r"kahan\s+se|kidhar\s+se|कहाँ\s+से|कहां\s+से|\bwhy\b|what(?:'s| is) causing|where (?:it|the smoke) (?:is )?coming", re.I)


def smoke_source(text, asr=True):
    """What the caller said about the smoke's origin. Two different things are kept apart:
      * where it is SEEN ("front side se smoke") -> `emerges_from`, a position, never a cause;
      * what CAUSES it ("smoke kis wajah se aa raha hai mujhe nahi pata") -> `cause_status` "unknown".
    A cause word we do not recognise (e.g. ASR 'बार्नेट') is kept verbatim; `asr_uncertain` is set ONLY when the text came
    from ASR (typed text has no ASR uncertainty). Nothing is silently corrected to 'bonnet'."""
    nt_all = _nt(text)
    cause_unknown = False
    cause_ev = None
    for sent in re.split(r"(?<=[.!?\u0964])\s+", text):
        if re.search(_SMOKE_W, sent, re.I) and _CAUSE_Q.search(sent) and _UNKNOWN_LEAD.search(_nt(sent)):
            cause_unknown, cause_ev = True, sent.strip()
            break
    m = _SMOKE_FROM.search(text)
    res = None
    if m:
        chunk = m.group(1).split()
        while chunk and chunk[0].lower() in _FILLER | _POSTPOS | _NOT_PLACE:
            chunk.pop(0)
        cut = max([i for i, w in enumerate(chunk) if w.lower() in _POSTPOS] + [-1])
        chunk = chunk[cut + 1:]
        raw = " ".join(chunk)
        if raw and raw.lower() not in _FILLER and raw.lower() not in _NOT_PLACE:
            known = next((k for k, rx in _KNOWN_SMOKE_SRC.items() if rx.search(raw)), None)
            if known:
                res = {"raw_text": raw, "source": known, "asr_uncertain": False, "cause_status": "stated"}
            elif all(w.lower() in _POSITION_WORDS or w.lower().rstrip("s") in _POSITION_WORDS for w in chunk):
                res = {"raw_text": raw, "source": None, "asr_uncertain": False, "emerges_from": raw,
                       "cause_status": "unknown" if cause_unknown else "not_stated"}
            else:
                res = {"raw_text": raw, "source": None, "asr_uncertain": bool(asr), "cause_status": "unrecognised_wording"}
    if res is None and cause_unknown:
        res = {"raw_text": None, "source": None, "asr_uncertain": False, "cause_status": "unknown"}
    if res is not None and cause_unknown and res["cause_status"] in ("not_stated", "unrecognised_wording"):
        res["cause_status"] = "unknown"
    if res is not None and cause_unknown:
        res["cause_evidence"] = cause_ev
    del nt_all
    return res


def hazard_status(ct):
    """Fire/smoke status from CALLER words.
      fire_status:        none | unconfirmed | confirmed      ('unconfirmed' = smoke and/or a suspected or not-known fire)
      fire_status_detail: none | smoke_only | uncertain | suspected | confirmed
    'No flame seen' and 'cannot tell whether it is on fire' never become a confirmed fire; smoke alone is not a fire."""
    best = {"fire_status": "none", "smoke": False, "flame_observed": None, "evidence": None, "source_turn": None,
            "summary": None, "setting": incident_setting(" ".join(t["text"] for t in ct))}
    rank = {"none": 0, "smoke_only": 1, "uncertain": 2, "suspected": 3, "confirmed": 4}
    detail = "none"
    for turn in ct:
        cs = concept_matches_ex(turn["text"])
        smoke = [c for c in cs if c[0] == "smoke" and c[1] != "negated"]
        fire = [c for c in cs if c[0] in ("fire", "flame", "explosion")]
        present = [c for c in fire if c[1] == "present"]
        unc = [c for c in fire if c[1] == "uncertain"]
        neg = [c for c in fire if c[1] == "negated"]
        status = ("confirmed" if present else "suspected" if any(c[6] == "hedge" for c in unc) else "uncertain" if unc
                  else "smoke_only" if smoke else "none")
        best["smoke"] = best["smoke"] or bool(smoke)
        if neg and not present:
            best["flame_observed"] = False
        if present:
            best["flame_observed"] = True
        if smoke and not best.get("smoke_source"):
            src = smoke_source(turn["text"], asr=turn.get("input_mode") != "typed")
            if src:
                best["smoke_source"] = dict(src, source_turn=turn["turn"])
        if rank[status] > rank[detail]:
            st = incident_setting(turn["text"])
            detail = status
            best.update(evidence=turn["text"], source_turn=turn["turn"], setting=st if st != "unknown" else best["setting"])
    best["fire_status_detail"] = detail
    best["fire_status"] = "unconfirmed" if detail in ("smoke_only", "uncertain", "suspected") else detail
    if detail == "confirmed":
        best["summary"] = "Fire reported by caller."
    elif detail in ("uncertain", "smoke_only", "suspected"):
        why = ("no flames or fire seen by the caller" if best["flame_observed"] is False
               else "caller suspects fire but has not confirmed it" if detail == "suspected" else "caller unsure whether there is fire")
        best["summary"] = ("Smoke reported; " if best["smoke"] else "Possible fire reported; ") + why \
            + "; fire not confirmed - hazard to be assessed by the dispatcher."
    return best


# ------------------------------------------------------------------ location
# Bengaluru-style addresses are spoken with word ordinals: "first main road, second cross, <area>"
_ORD_WORDS = r"(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth)"
# the area name spoken right after a cross / main road: "second cross jayanagara"
# "main" alone is the Hindi word for "I" ("main ghar par hoon"), so it anchors only as "main road" or after an ordinal ("3rd main")
_LOCALITY_ANCHOR = re.compile(r"\bcross\b|\bmain\s*road\b|(?:\b\d+(?:st|nd|rd|th)|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth))\s+main\b", re.I)
_LOCALITY_NEXT = re.compile(r"[,\s]+([A-Za-z][A-Za-z'-]{3,}(?:\s+[A-Za-z][A-Za-z'-]{3,})?)")
_LOCALITY_STOP = {"near", "opposite", "behind", "there", "please", "and", "but", "road", "street", "here", "hospital", "also", "which", "where",
                  "that", "this", "from", "with", "hai", "hain", "paas", "pass", "next", "just", "beside", "before", "after", "then", "yes",
                  "thank", "thanks", "okay", "help", "police", "ambulance", "fire", "urgent", "quickly", "hurry", "number", "house", "flat",
                  "cross", "main", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                  "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth"}
_LOC = [
    ("metro_pillar", re.compile(r"(?:metro\s*pillar|मेट्रो\s*पिलर|मैट्रो\s*पिलर)\s*(?:number|no\.?|नंबर|#)?\s*(\d+)", re.I), "Metro pillar {}"),
    ("service_road", re.compile(r"service\s*road|सर्विस\s*रोड", re.I), "service road"),
    ("flyover", re.compile(r"(?:\b(?!(?:the|a|this|that|near|opposite|on|at|under|over|of|paas|pass|ke|ka|ki|par|se|mein|neeche|niche|upar)\b)"
                           r"([A-Za-z][A-Za-z'-]{2,}(?:\s+[A-Za-z][A-Za-z'-]{2,})?)\s+)?"
                           r"(?:fly\s*over|फ्लाई\s*ओवर|फ्लाइ\s*ओवर|overbridge|ओवरब्रिज)", re.I), "{} flyover"),
    ("house_number", re.compile(r"(?:house|building|flat|plot|मकान|घर)\s*(?:number|no\.?|नंबर|#)\s*(\d+\w?)", re.I), "House/building number {}"),
    ("sector", re.compile(r"sector\s*(\d+)|सेक्टर\s*(\d+)", re.I), "Sector {}"),
    ("main", re.compile(r"(\d+)(?:st|nd|rd|th)\s*main\b|(\d+)\s*main\s*road\b|\b" + _ORD_WORDS + r"\s+main\b", re.I), "{} main road"),
    ("cross", re.compile(r"(\d+)(?:st|nd|rd|th)?\s*cross\b|\b" + _ORD_WORDS + r"\s+cross\b", re.I), "{} cross"),
    ("gate", re.compile(r"gate\s*(?:number|no\.?)?\s*(\d+)|गेट\s*(?:नंबर)?\s*(\d+)", re.I), "Gate {}"),
    ("desk", re.compile(r"\b((?:information|info|help|reception|enquiry|inquiry|security|service|ticket)\s*(?:desk|counter|booth|point))\b|"
                        r"(इन्फॉर्मेशन\s*डेस्क|इनफॉर्मेशन\s*डेस्क|हेल्प\s*डेस्क|रिसेप्शन)", re.I), "{}"),
]
# "We are at <name>" / "<name> mein hain": a place the caller NAMES without a landmark word. Whatever follows is kept as heard.
_AT_FRAME = re.compile(r"(?:\b(?:we are|we're|i am|i'm|he is|she is|they are|it is|located|happening|happened)\s+(?:at|in|inside|outside)\s+(?:the\s+)?)"
                       r"((?:[\w" + DEV + r"'-]+\s*?){1,4})(?=[.,;!?\u0964\n]|$|\s+(?:and|but|aur|और|near|opposite)\b)", re.I)
_AT_FRAME_HI = re.compile(r"\b(?:hum|हम|ye|yeh|ये)\s+((?:[\w" + DEV + r"'-]+\s+){1,4}?)(?:mein|में|par|पर)\s+(?:hain|hai|हैं|है)\b", re.I)
_PLACE_STOP = {"home", "house", "ghar", "घर", "here", "there", "yahan", "यहाँ", "यहां", "front", "side", "back", "floor", "ground", "road",
               "work", "office", "hospital", "station", "flat", "room", "shop", "market", "right", "left", "middle", "corner", "street"}
_FUNCTION_WORDS = {"लेकिन", "और", "पर", "मगर", "but", "and", "or", "को", "का", "की", "के", "से", "में", "है", "हैं", "तो", "भी", "ya", "aur", "lekin"}
_DIST = re.compile(r"(\d+(?:\.\d+)?)\s*(m\b|metre|metres|meter|meters|mtr|mtrs|मीटर|feet|foot|ft\b|फीट)", re.I)
_NAMED_ROAD = re.compile(r"\b((?:[A-Z][\w'-]+\s+)+(?:Road|Rd|Marg|Street|Highway|Nagar|Circle|Chowk|Junction|Bridge|Lane))\b")
_NEAR = re.compile(r"((?:[\w" + DEV + r"'-]+\s+){1,4}?)(?:के पास|ke paas|ke pass|near)\b", re.I)
_REL = [("opposite", re.compile(r"opposite|के सामने|ke saamne|ke samne", re.I)), ("near", re.compile(r"near|के पास|ke paas", re.I)),
        ("behind", re.compile(r"behind|के पीछे|ke peeche", re.I))]
_CORRECT = re.compile(r"(?:^|\s)(?:nahi|नहीं|sorry|actually|galat|गलत|correction|मतलब)(?:\s|$)", re.I)
_NOT_PLACE = {"मैं", "main", "mai", "i", "हम", "hum", "यहाँ", "यहां", "yahan", "अभी", "abhi", "बस", "सिर्फ"}
_HERE = re.compile(r"यहाँ|यहां|yahan|yaha|here|इधर", re.I)
_THERE = re.compile(r"वहाँ|वहां|wahan|waha|there|उधर", re.I)
_AWAY = re.compile(r"दूर|(?<!the )(?<!my )(?<!ka )door\b(?!\s+(?:is|was|jam\w*|lock\w*|band|khul\w*|nahi|nhi|bandh|नहीं|खुल|बंद|बन्द|लॉक|[\u0900-\u097F]))|dur\b|far from|away from|कुछ दूरी|thodi dur|thoda dur", re.I)
_SLIGHT = re.compile(r"थोड़ा|थोड़ी|thoda|thodi|thodā|slightly|a (?:bit|little)|कुछ", re.I)
_CRASH = re.compile(r"accident|हादसा|टक्कर|takkar|crash|collision|एक्सीडेंट|एक्सिडेंट", re.I)


_FILLER = {"hua", "hai", "huaa", "हुआ", "है", "hoon", "hun", "हूँ", "हूं", "par", "पर", "mein", "में", "aur", "और", "accident", "एक्सीडेंट",
           "एक्सिडेंट", "wahan", "yahan", "वहाँ", "वहां", "यहाँ", "यहां", "ka", "ki", "ke", "का", "की", "के", "se", "से", "ko", "को",
           "the", "a", "is", "was", "at", "it", "happened", "i", "am", "we", "are", "ho", "gaya", "गया", "हो", "सिर्फ", "बस"}


def _strip_leading_filler(words):
    ws = list(words)
    while ws and ws[0].lower() in _FILLER:
        ws.pop(0)
    return ws


_SELF = re.compile(r"(?:^|\s)(?:main|mai|मैं|मै|i|hum|हम|we)\s|\bI'm\b|\bmeri\b|मेरी|\bmy\b", re.I)
_STAND = re.compile(r"\bkhad[aeiī]\b|खड़[ाेी]|खड़े|\bstanding\b|\bstand\b|\bstood\b|\bbaith\w*|बैठ\w*|\bwaiting\b|"
                    r"\bhoon\b|\bhun\b|हूं|हूँ|\bI am\b|\bI'm\b", re.I)
_OPPOSITE_SIDE = re.compile(r"doosri\s+taraf|dusri\s+taraf|दूसरी\s+तरफ|दूसरी\s+ओर|doosri\s+side|other\s+side|opposite\s+side|"
                            r"road\s+ke\s+saamne|ke\s+saamne", re.I)
_ROAD_WORD = re.compile(r"\broad\b|\bsadak\b|सड़क|रोड|\bstreet\b|highway|हाईवे", re.I)


def _sentence_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"[^.!?\u0964\n]+[.!?\u0964]*", text) if m.group().strip()]


def _caller_sentence_spans(text):
    """Sentences in which the CALLER places THEMSELVES ('main ... khada hoon', 'I am standing near ...'): the places named
    there are where the caller is, not where the incident is."""
    return [(a, b) for a, b in _sentence_spans(text)
            if _SELF.search(text[a:b]) and _STAND.search(text[a:b])
            and not re.search(r"\b(?:accident|crash|collision|gaadi|car|vehicle|truck|bus|bike)\s+(?:wali|wala|ki|ka|ke|is|was|hua|hui)\b", text[a:b], re.I)
            # a sentence that STATES the incident ("... accident hua hai") describes the scene, whoever is standing where
            and not re.search(r"(?:accident|एक्सीडेंट|एक्सिडेंट|हादसा|टक्कर|crash|collision)\s+(?:\S+\s+){0,2}?(?:hua|hui|हुआ|हुई|हो गया|ho gaya|happened|occurred)", text[a:b], re.I)]


def _crash_stated(text):
    """A crash / accident word that the caller does NOT negate ("There was no accident" is not a crash)."""
    for a, b in _sentence_spans(text):
        s = text[a:b]
        if _CRASH.search(s) and not any(tok in _NEGATORS for tok in _nt(s).split()):
            return True
    return False


# ---- venue hierarchy: "<venue name> <floor> <area/entrance>" (e.g. "Umall ground floor footcourt entrance") ----
_TOK = re.compile(r"[\w" + DEV + r"'-]+")
_FLOOR_WORDS = {"floor", "basement", "mezzanine", "terrace", "rooftop", "roof", "फ्लोर", "बेसमेंट", "छत", "मंज़िल", "मंजिल", "manzil", "manjil", "tal", "तल"}
_FLOOR_ORD = {"ground", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "top", "upper", "lower", "1st", "2nd", "3rd",
              "4th", "5th", "6th", "ग्राउंड", "ग्राऊंड", "फर्स्ट", "सेकंड", "सेकेंड", "थर्ड", "फोर्थ", "टॉप", "पहली", "दूसरी", "तीसरी", "पहला", "दूसरा", "तीसरा"}
_AREA_WORDS = {"entrance", "exit", "foodcourt", "footcourt", "lobby", "atrium", "parking", "escalator", "lift", "elevator", "stairs", "staircase",
               "corridor", "ward", "wing", "block", "tower", "counter", "canteen", "platform", "washroom", "restroom",
               "एंट्रेंस", "एन्ट्रेंस", "एग्जिट", "फुटकोर्ट", "फूडकोर्ट", "लॉबी", "पार्किंग", "लिफ्ट", "एस्केलेटर", "वार्ड", "विंग", "ब्लॉक", "टावर", "काउंटर",
               "कैंटीन", "प्लेटफॉर्म"}
_VENUE_CONNECT = {"of", "the", "at", "in", "ke", "ka", "ki", "par", "pe", "mein", "me", "main", "के", "का", "की", "पर", "पे", "में", "मे", "side", "wale", "wali"}
_VENUE_LEFT_STOP = {"hum", "हम", "we", "are", "is", "am", "i", "main", "mai", "मैं", "ye", "yeh", "ये", "यह", "वो", "wo", "vo", "he", "she", "they", "it",
                    "at", "in", "inside", "outside", "the", "a", "an", "and", "aur", "और", "but", "or", "near", "opposite", "now", "abhi", "अभी", "bas",
                    "बस", "yahan", "यहाँ", "यहां", "वहाँ", "वहां", "wahan", "से", "को", "ko", "se", "ka", "ki", "ke", "का", "की", "के", "hain", "hai",
                    "हैं", "है", "ho", "hoon", "to", "तो", "bhi", "भी", "that", "this", "there", "here", "ghar", "home", "mere", "mera", "meri", "my",
                    "uske", "उसके", "uski", "unke", "please", "plz", "sir", "madam", "yes", "no", "haan", "nahi", "नहीं", "हाँ", "ji", "जी", "sorry",
                    "actually", "location", "address", "place", "building", "बिल्डिंग", "apartment", "अपार्टमेंट", "flat", "फ्लैट", "office", "ऑफिस",
                    "society", "सोसाइटी", "house", "मकान", "घर", "complex", "campus", "site", "jagah", "जगह", "pe", "par", "पर", "पे", "mein", "में", "me", "ok", "okay", "ambulance"}


def _norm_venue_tok(w):
    t = ntext(w)
    return {"food": "food", "court": "court"}.get(t, t)


def venue_phrases(text):
    """Runs of floor/area words with up to two preceding name words -> [{"start","end","venue","floor","area"}].
    A run needs an area word or a name word (a bare floor alone is not a place); a stray area word alone ("near the lift") is
    kept as a venue only when it is the whole run.  Floor words refine the run."""
    toks = [(m.group(0), m.start(), m.end()) for m in _TOK.finditer(text)]
    low = [ntext(t[0]) for t in toks]
    kind = []
    for i, w in enumerate(low):
        if w in _FLOOR_WORDS:
            kind.append("floor")
        elif w in _FLOOR_ORD and i + 1 < len(low) and low[i + 1] in _FLOOR_WORDS:
            kind.append("floor")
        elif w in _AREA_WORDS:
            kind.append("area")
        elif w in ("food", "foot") and i + 1 < len(low) and low[i + 1] in ("court", "kort", "कोर्ट"):
            kind.append("area")
        elif w in ("court", "kort", "कोर्ट") and i > 0 and low[i - 1] in ("food", "foot"):
            kind.append("area")
        else:
            kind.append(None)
    out, i = [], 0
    while i < len(toks):
        if kind[i] is None:
            i += 1
            continue
        j = i
        k = i + 1
        while k < len(toks):                                   # extend over keywords, allowing short connectors between them
            if kind[k]:
                j = k
                k += 1
            elif low[k] in _VENUE_CONNECT and k + 1 < len(toks) and kind[k + 1]:
                k += 1
            else:
                break
        a = i
        name = []
        if a > 0 and kind[a - 1] is None and low[a - 1] in ("ke", "ka", "ki", "के", "का", "की", "of") and a > 1:
            a -= 1                                   # "Umall ke ground floor": skip the genitive between the name and the floor
        start_a = a
        while a > 0 and len(name) < 2 and kind[a - 1] is None and low[a - 1] not in _VENUE_LEFT_STOP \
                and not low[a - 1].isdigit() and not re.fullmatch(r"\d+(?:st|nd|rd|th)", low[a - 1]):
            a -= 1
            name.insert(0, toks[a][0])
        if not name:
            a = i
        floor_t = [toks[x][0] for x in range(i, j + 1) if kind[x] == "floor" or (x + 1 <= j and kind[x] is None and False)]
        # ordinal words belong to the floor part
        floor_idx = [x for x in range(i, j + 1) if kind[x] == "floor"]
        floor_txt = ""
        if floor_idx:
            f0 = floor_idx[0]
            if f0 > 0 and low[f0 - 1] in _FLOOR_ORD and f0 - 1 >= i:
                f0 -= 1
            floor_txt = " ".join(toks[x][0] for x in range(f0, floor_idx[-1] + 1) if low[x] not in _VENUE_CONNECT)
        area_txt = " ".join(toks[x][0] for x in range(i, j + 1) if kind[x] == "area" and
                            not (low[x] in ("court", "kort", "कोर्ट") and x > 0 and kind[x - 1] == "area" and low[x - 1] in ("food", "foot")) or
                            (kind[x] == "area" and low[x] in ("food", "foot")))
        n_kw = sum(1 for x in range(i, j + 1) if kind[x])
        # name-less stray area word: leave to landmark patterns
        n_area = sum(1 for x in range(i, j + 1) if kind[x] == "area")
        if (name and (area_txt or floor_txt)) or (floor_txt and area_txt) or n_area >= 2:               # a bare floor ("on the second floor") is a position inside something, not a place
            out.append({"start": toks[a][1], "end": toks[j][2], "venue": " ".join(name) or None, "floor": floor_txt or None,
                        "area": area_txt or None})
        i = j + 1
    return out



def aggregate_location(turns, llm_location=None):
    """Location components across ALL caller turns. Earlier landmarks are never dropped by later ones; an explicit
    correction of a single-valued component supersedes (and keeps) the old value; ASR-heard proper nouns are kept
    verbatim and flagged unverified. -> {"summary", "details"}"""
    comps, caller_pos = [], {"relation": "unknown", "evidence": None, "source_turn": None}
    caller_own = []                              # places named in sentences where the caller places THEMSELVES
    for turn in caller_turns(turns):
        text = turn["text"]
        asr = turn.get("input_mode") != "typed"      # typed text has NO ASR uncertainty; unknown provenance stays conservative
        corr = bool(_CORRECT.search(text))
        found, claimed = [], set()
        for ctype, rx, fmt in _LOC:
            for m in rx.finditer(text):
                val = next((g for g in m.groups() if g), None) if m.groups() else None
                s, e = m.start(), m.end()
                # a relation word belongs to ONE component: the one it directly follows ("X ke opposite"), else the one
                # it directly precedes ("opposite X"). It is never shared with the next landmark.
                post = next(((n, e + mm.start(), e + mm.end()) for n, r in _REL for mm in [r.search(text[e:e + 14])] if mm), None)
                pre = next(((n, max(0, s - 16) + mm.start(), max(0, s - 16) + mm.end()) for n, r in _REL
                            for mm in [r.search(text[max(0, s - 16):s])] if mm), None)
                rel = None
                if post and post[1:] not in claimed:
                    rel = post[0]
                    claimed.add(post[1:])
                elif pre and pre[1:] not in claimed:
                    rel = pre[0]
                    claimed.add(pre[1:])
                if "{}" in fmt and ctype == "flyover":
                    label = fmt.format(val) if val else "flyover"
                else:
                    label = fmt.format(val) if "{}" in fmt else fmt
                heard = bool(ctype == "flyover" and val and asr)
                found.append({"type": ctype, "value": val, "label": label, "raw_text": text[s:e],
                              "raw_context": text[max(0, s - 24):e + 24].strip(), "relation": rel, "_pos": s,
                              "asr_uncertain": heard, "confidence": "medium" if heard else "high"})
        near = _NEAR.search(text)
        near_words = [w for w in near.group(1).split() if w.lower() not in _NOT_PLACE] if near else []
        near_words = _strip_leading_filler(near_words)
        for m in _NAMED_ROAD.finditer(text):
            raw = m.group(1)
            if near and raw.split()[0] in near_words:
                raw = " ".join(near_words[near_words.index(raw.split()[0]):])       # keep every word the caller said
            garble = bool(re.search(DEV, raw)) and bool(re.search(r"[A-Za-z]", raw))
            found.append({"type": "named_place", "value": raw, "label": raw, "raw_text": raw, "_pos": m.start(),
                          "raw_context": text[max(0, m.start() - 10):m.end() + 24].strip(), "relation": "near" if near else None,
                          "asr_uncertain": bool(asr), "confidence": ("low" if garble else "medium") if asr else "high"})
        for am in _LOCALITY_ANCHOR.finditer(text):
            m = _LOCALITY_NEXT.match(text, am.end())
            if not m:
                continue
            words = m.group(1).split()
            if words[0].lower() in _LOCALITY_STOP:
                continue
            if len(words) > 1 and words[1].lower() in _LOCALITY_STOP:
                words = words[:1]
            raw = " ".join(words)
            if any(raw.split()[0].lower() in (f["raw_text"] or "").lower().split() for f in found if f["type"] == "named_place") \
                    or any(raw.lower() in (f["raw_text"] or "").lower() for f in found):
                continue
            found.append({"type": "named_place", "value": raw, "label": raw, "raw_text": raw, "_pos": m.start(1),
                          "raw_context": text[max(0, m.start() - 10):m.end() + 14].strip(), "relation": None,
                          "asr_uncertain": bool(asr), "confidence": "medium" if asr else "high"})
        for m in list(_AT_FRAME.finditer(text)) + list(_AT_FRAME_HI.finditer(text)):
            raw = m.group(1).strip()
            words = raw.split()
            if not words or words[0].lower() in _PLACE_STOP or any(re.search(r"\d", w) for w in words) \
                    or any(f["_pos"] <= m.start(1) < f["_pos"] + len(f["raw_text"]) for f in found):
                continue
            garbled = bool(re.search(DEV, raw)) and bool(re.search(r"[A-Za-z]", raw))
            fn = any(w in _FUNCTION_WORDS or w.lower() in _FUNCTION_WORDS for w in words)
            found.append({"type": "named_place", "value": raw, "label": raw, "raw_text": raw, "_pos": m.start(1),
                          "raw_context": text[max(0, m.start() - 10):m.end() + 12].strip(), "relation": "at",
                          "asr_uncertain": bool(asr), "confidence": ("low" if (garbled or fn) else "medium") if asr else "high",
                          **({"verify": "contains a common function word; probably a mis-heard proper noun - keep as heard and verify with the caller"}
                             if (fn and asr) else {})})
        for vp in venue_phrases(text):
            raw = text[vp["start"]:vp["end"]]
            # EVERY level of a hierarchy heard through ASR is ASR-uncertain: a mis-heard "ground floor" / "entrance" is as possible as
            # a mis-heard name.  Typed text has no ASR uncertainty.  `raw` keeps the wording exactly as heard.
            hier = [{"level": lv, "text": vp[lv], "raw": vp[lv], "asr_uncertain": bool(asr)} for lv in ("venue", "floor", "area") if vp[lv]]
            label = " > ".join(h["text"] for h in hier)
            found = [f for f in found if not (f["type"] == "named_place" and vp["start"] <= f["_pos"] < vp["end"] and f.get("relation") == "at")]
            found.append({"type": "venue", "value": raw, "label": label, "raw_text": raw, "_pos": vp["start"], "hierarchy": hier,
                          "uncertain_levels": [h["level"] for h in hier if h["asr_uncertain"]],
                          "raw_context": text[max(0, vp["start"] - 10):vp["end"] + 14].strip(), "relation": "at",
                          "asr_uncertain": bool(asr), "confidence": "medium" if asr else "high"})
        known = {ntext(f["label"]) for f in found}
        if near and near_words and ntext(" ".join(near_words)) not in known \
                and not any(re.search(r"\d", w) for w in near_words) \
                and not any(f["type"] in ("named_place", "venue") for f in found) \
                and not re.search(r"metro|pillar|service|मेट्रो|सर्विस|पिलर", " ".join(near_words), re.I):
            raw = " ".join(near_words)
            found.append({"type": "named_place", "value": raw, "label": raw, "raw_text": raw, "_pos": near.start(),
                          "raw_context": text[max(0, near.start() - 6):near.end() + 12].strip(), "relation": "near",
                          "asr_uncertain": bool(asr), "confidence": "low" if asr else "high"})
        # places named in a sentence where the caller places THEMSELVES are the caller's position, not the incident's
        cspans = _caller_sentence_spans(text)
        own = [f for f in found if any(a <= f["_pos"] < b for a, b in cspans)]
        found = [f for f in found if f not in own]
        for f in found + own:
            f.update(source_turn=turn["turn"], source_text=text)
        placed = False
        if cspans:
            sent = " ".join(text[a:b].strip() for a, b in cspans)
            comps_own = [{k: v for k, v in f.items() if k != "_pos"} for f in own]
            for f in comps_own:
                f["status"] = "current"
            caller_own += [dict(f) for f in comps_own]
            opp = bool(_OPPOSITE_SIDE.search(sent))
            here = bool(_HERE.search(text) and _crash_stated(text))
            rel = ("opposite_side_of_road" if opp and _ROAD_WORD.search(sent) else "opposite_side" if opp
                   else "slightly_away_from_incident" if _AWAY.search(sent) and _SLIGHT.search(sent)
                   else "away_from_incident" if _AWAY.search(sent) else "at_incident" if here
                   else "near_landmark" if comps_own else "unknown")
            if rel != "unknown":
                prefix = {"opposite": "opposite ", "behind": "behind ", "near": "near "}
                names = "; ".join(prefix.get(f.get("relation"), "") + f["label"] for f in comps_own)
                caller_pos = {"relation": rel, "relation_to_incident": "across the road from the incident" if opp else None,
                              "components": comps_own, "label": ", ".join(f["label"] for f in comps_own) or None,
                              "summary": (("opposite side of the road" if opp and _ROAD_WORD.search(sent) else "opposite side" if opp else "")
                                          + (", " if opp and names else "") + names) or None,
                              "evidence": sent, "source_turn": turn["turn"], "source_text": text,
                              "asr_uncertain": any(f["asr_uncertain"] for f in comps_own)}
                placed = True
            # a more specific wording of a landmark the incident already has ("flyover" -> "silkboard flyover") names the SAME
            # structure, so it refines that component; every other place in a self-position sentence stays the caller's
            for f in list(own):
                c0 = next((c for c in comps if c["type"] == f["type"] == "flyover" and c["status"] == "current"
                           and ntext(f["label"]).endswith(ntext(c["label"])) and len(f["label"]) > len(c["label"])), None)
                if c0:
                    c0.setdefault("earlier_heard", []).append(c0["raw_context"])
                    c0.update(label=f["label"], value=f["value"], raw_text=f["raw_text"], raw_context=f["raw_context"],
                              asr_uncertain=f["asr_uncertain"], confidence=f["confidence"], source_turn=turn["turn"], source_text=text)
        for f in found:
            f.pop("_pos", None)
        for f in own:
            f.pop("_pos", None)
        for f in found:
            same = [c for c in comps if c["type"] == f["type"] and c["status"] == "current"]
            dup = next((c for c in same if ntext(c["label"]) == ntext(f["label"])
                        or (f["type"] == "flyover" and ntext(c["label"]).endswith(ntext(f["label"])))), None)
            if dup:
                dup["relation"] = dup.get("relation") or f["relation"]
                continue
            less = next((c for c in same if f["type"] == "flyover" and ntext(f["label"]).endswith(ntext(c["label"]))
                         and len(f["label"]) > len(c["label"])), None)
            if less:                                     # "flyover" -> "silkboard flyover": more specific wording wins
                less.setdefault("earlier_heard", []).append(less["raw_context"])
                less.update(label=f["label"], value=f["value"], raw_text=f["raw_text"], raw_context=f["raw_context"],
                            asr_uncertain=f["asr_uncertain"], confidence=f["confidence"], source_turn=turn["turn"], source_text=text,
                            relation=less.get("relation") or f["relation"])
                continue
            if same and f["type"] not in ("named_place", "service_road", "flyover", "venue"):
                if corr:
                    for c in same:
                        c["status"], c["superseded_by_turn"] = "superseded", turn["turn"]
                else:
                    f["conflict_with_earlier"] = [c["label"] for c in same]
            f["status"] = "current"
            comps.append(f)
        for a0, b0 in _sentence_spans(text):
            sent0 = text[a0:b0]
            dm = _DIST.search(sent0)
            if dm and re.search(r"\bme\b|\bmy\b|mujh|मुझ|मेरे|\bmain\b|मैं|from here|yahan se|यहाँ से|यहां से", sent0, re.I) \
                    and re.search(r"\bfrom\b|\bse\b|से|away|door|दूर|\bapart\b", sent0, re.I):
                unit = {"m": "metres", "metre": "metres", "metres": "metres", "meter": "metres", "meters": "metres", "mtr": "metres",
                        "mtrs": "metres", "मीटर": "metres", "feet": "feet", "foot": "feet", "ft": "feet", "फीट": "feet"}[dm.group(2).lower()]
                dist = {"value": float(dm.group(1)) if "." in dm.group(1) else int(dm.group(1)), "unit": unit, "evidence": sent0.strip(),
                        "source_turn": turn["turn"]}
                if placed or caller_pos["relation"] not in ("unknown",):
                    caller_pos = dict(caller_pos, distance_from_incident=dist)
                else:
                    caller_pos = {"relation": "away_from_incident", "evidence": sent0.strip(), "source_turn": turn["turn"],
                                  "distance_from_incident": dist}
                    placed = True
        if placed:
            pass
        elif _AWAY.search(text) and _crash_stated(text):
            caller_pos = {"relation": "slightly_away_from_incident" if _SLIGHT.search(text) else "away_from_incident",
                          "evidence": text, "source_turn": turn["turn"]}
        elif _HERE.search(text) and _crash_stated(text):
            caller_pos = {"relation": "at_incident", "evidence": text, "source_turn": turn["turn"]}
        elif _THERE.search(text) and _crash_stated(text) and caller_pos["relation"] not in ("at_incident", "slightly_away_from_incident", "away_from_incident"):
            caller_pos = {"relation": "different_from_incident", "evidence": text, "source_turn": turn["turn"]}
    proxy = False
    if not comps and caller_own:
        # The caller named NO separate incident place, only where they themselves stand. That is the best location the
        # dispatcher has, so it is kept - but every such component is labelled as the caller's position, not the scene's.
        proxy = True
        for f in caller_own:
            if not any(ntext(c["label"]) == ntext(f["label"]) for c in comps):
                comps.append(dict(f, basis="caller_position_used_as_incident_proxy"))
    current = [c for c in comps if c["status"] == "current"]
    parts = [(f'{c["relation"]} ' if c.get("relation") in ("opposite", "behind") else "") + c["label"] + (" (as heard by ASR, unverified)" if c["asr_uncertain"] else "")
             for c in current]
    summary = "; ".join(parts) or None
    llm_unverified = None
    if llm_location:
        # the model's location is used ONLY if the caller's own words contain it; otherwise it is kept as an unverified suggestion
        # A descriptive phrase ("basement of a building") may be the model's paraphrase of the caller's words and is kept, as
        # before. A PROPER NOUN the caller was never recorded saying ("Lakeview Mall" for ASR text "लेकिन उमाल") is the model
        # silently correcting what was heard: it is not used, and is shown only as an unverified suggestion.
        heard = _nt(" ".join(t0["text"] for t0 in caller_turns(turns))).split()
        unheard_proper = [w for w in re.findall(r"[\w'-]+", str(llm_location))
                          if w[:1].isupper() and len(w) > 1 and not any(_tok_match(ntext(w), h) for h in heard)]
        if unheard_proper or (not summary and _generic_home(llm_location)):
            llm_unverified = str(llm_location)        # a bare "home" is where the caller says they are, not a verified incident location
        else:
            summary = summary or llm_location
    details = {"incident_location": {"components": comps, "summary": summary,
                                     "uncertain_components": [c["label"] for c in current if c["asr_uncertain"]],
                                     **({"basis": "no separate incident place was stated; the caller's own position is shown "
                                                  "as the nearest known location"} if proxy else {})},
               "caller_position": caller_pos,
               **({"model_location_unverified": {"value": llm_unverified,
                                                 "note": "proposed by the extraction model but not found in any caller turn; NOT used as the location"}}
                  if llm_unverified else {}),
               "note": "Components are quoted from caller turns; ASR-heard proper nouns are preserved verbatim, never corrected."}
    return {"summary": summary, "details": details}



# ------------------------------------------------------------------ patients (medical calls) and structured findings
_AGE_EN = _rx(["elderly", "old", "aged", "senior", "senior citizen"])
_AGE_HI = _rx(["bujurg", "buzurg", "burha", "budha", "budhe", "buddha", "बुजुर्ग", "बूढ़ा", "बूढ़े", "बूढ़ी", "बुड्ढा", "बुड्ढे", "बुढ़ा",
               "वृद्ध", "vriddh", "बुजुर्गवार"])
_AGE_FEM = _rx(["बूढ़ी", "budhi", "burhi", "बुढ़िया", "budhiya"])
_NOUN_MALE = _rx(["man", "gentleman", "male", "aadmi", "admi", "आदमी", "uncle", "अंकल", "purush", "पुरुष", "grandfather", "dada", "दादा",
                  "nana", "नाना", "father", "pitaji", "पिताजी"])
_NOUN_FEMALE = _rx(["woman", "lady", "female", "mahila", "महिला", "aurat", "औरत", "aunty", "auntie", "आंटी", "grandmother", "dadi",
                    "दादी", "nani", "नानी", "mother", "mataji", "माताजी"])
_NOUN_ANY = _rx(["person", "patient", "citizen", "individual", "insaan", "इंसान", "vyakti", "व्यक्ति", "mareez", "मरीज", "मरीज़", "victim",
                 "driver", "ड्राइवर", "passenger", "पैसेंजर", "rider", "pedestrian", "chalak", "चालक"])
_PATIENT_ONLY = _rx(["patient", "mareez", "मरीज", "मरीज़"])
_PT_GAP = {"a", "an", "the", "ek", "एक", "ka", "ki", "ke", "का", "की", "के"}
_AGE_DESC = {"male": "Elderly man", "female": "Elderly woman", None: "Elderly person"}


def patient_mentions(text):
    """People the caller identifies by an age word + person noun ("an elderly man", "ek bujurg aadmi", "old woman") or as "the
    patient". -> [{"slot", "role", "sex", "age_group", "desc", "ti", "tj", "cs", "ce"}].  A bare "man" / "person" is NOT a
    patient mention: only an explicit age or patient word creates a record."""
    tt = tokens(text)
    if not tt:
        return []
    nt = " ".join(t for t, _, _ in tt)
    starts, pos = [], 0
    for t, _, _ in tt:
        starts.append(pos)
        pos += len(t) + 1

    def spans(rx):
        return _tok_spans(nt, starts, rx)

    nouns = [(a, b, "male") for a, b in spans(_NOUN_MALE)] + [(a, b, "female") for a, b in spans(_NOUN_FEMALE)] \
        + [(a, b, None) for a, b in spans(_NOUN_ANY)]
    out, used = [], set()
    for rx, hi in ((_AGE_EN, False), (_AGE_HI, True)):
        for a, b in spans(rx):
            noun = next(((na, nb, sx) for na, nb, sx in sorted(nouns) if na > b and na - b <= 3
                         and all(tt[k][0] in _PT_GAP for k in range(b + 1, na))), None)
            if noun is None and not hi:
                continue                                    # "old" alone is not a person
            sex = noun[2] if noun else ("female" if spans(_AGE_FEM) and (a, b) in spans(_AGE_FEM) else None)
            end = noun[1] if noun else b
            if (a, end) in used:
                continue
            used.add((a, end))
            out.append({"slot": f"patient:{sex or 'unspecified'}", "role": "patient", "sex": sex, "age_group": "elderly",
                        "desc": _AGE_DESC[sex], "ti": a, "tj": end, "cs": tt[a][1], "ce": tt[end][2]})
    for a, b in spans(_PATIENT_ONLY):
        if not any(m["ti"] <= a <= m["tj"] for m in out):
            out.append({"slot": "patient:unspecified", "role": "patient", "sex": None, "age_group": None, "desc": "Patient",
                        "ti": a, "tj": b, "cs": tt[a][1], "ce": tt[b][2]})
    out.sort(key=lambda m: m["ti"])
    return out


def resolve_patient_slot(slot, people):
    """Unspecified-sex patient mentions join the one sexed patient (or the one unspecified patient) already recorded."""
    if slot != "patient:unspecified" or slot in people:
        return slot
    others = [s for s in people if s.startswith("patient:")]
    return others[0] if len(others) == 1 else slot


_FINDING_CONCEPTS = {"chest_pain", "sweating", "conscious", "unconscious", "talking", "breathing", "breathing_difficulty", "sitting",
                     "lying", "fell", "collapsed", "medical_history", "no_visible_injury"} | INJURY_CONCEPTS
_FIRST_PERSON_START = re.compile(r"^\s*(?:i|i'm|i am|main|mai|मैं|मै|मुझे|मेरा|मेरी|मेरे|my|mujhe|mera|meri|mere)(?![\w" + DEV + r"])", re.I)
_THIRD_PERSON = {"he", "she", "him", "her", "his", "hers", "patient", "man", "woman", "person", "uncle", "aunty", "father", "mother",
                 "woh", "wo", "वो", "वह", "usne", "usko", "uska", "uski", "unka", "unko", "unhe", "उसे", "उसको", "उसका", "उसकी",
                 "उन्हें", "उनका", "उनकी", "ye", "yeh", "ये", "यह", "inko", "inka", "inki", "इन्हें", "इनको", "इनका", "इनकी", "aadmi", "आदमी"}
_KNOWLEDGE_CONCEPTS = {"medical_history", "no_visible_injury"}
_FLOOR_RX = _rx(["floor", "ground", "फर्श", "farsh", "zameen", "जमीन", "फ्लोर", "pavement", "road", "सड़क"])


def _sentence_at(text, tt, sid, k):
    ids = [i for i in range(len(tt)) if sid[i] == sid[k]]
    return text[tt[ids[0]][1]:tt[ids[-1]][2]], ids


def medical_findings(turn):
    """Sentence-level medical findings from ONE caller turn, each bound to the person it describes:
    the person named in the same sentence, else the person last named earlier in the turn, else None (the caller of
    reconcile may then use the only person on the call). Caller-about-themselves sentences ("I am sweating") are skipped.
    -> [{"concept", "pol", "kind", "evidence", "sentence", "slot", "turn", "ti", "span", "text"}]"""
    text = turn["text"]
    tt = tokens(text)
    if not tt:
        return []
    sid = _sentence_ids(text, tt)
    roles_all = [r for r in role_mentions(text) if "witness" not in r[0]]
    mentions = [(m["ti"], resolve_patient_slot(m["slot"], {}), m) for m in patient_mentions(text)
                if not any(r[1] <= m["tj"] + 3 and m["ti"] - 3 <= r[2] for r in roles_all)]   # "elderly driver" is the driver
    for role, ti, _tj, _a, _b in roles_all:
        if "witness" in role:
            continue
        slot, _r, _age = slot_for(role)
        if slot and slot != "passenger":
            mentions.append((ti, slot, None))
    mentions.sort(key=lambda x: x[0])
    cms = concept_matches_ex(text)
    nvi = [c for c in cms if c[0] == "no_visible_injury" and c[1] == "present"]
    out = []
    for concept, pol, ti, tj, c0, c1, kind in cms:
        if concept not in _FINDING_CONCEPTS:
            continue
        if concept in ("injured", "bleeding", "pain") and any(n[2] <= ti and tj <= n[3] for n in nvi):
            continue            # "I cannot see any visible injuries" is one finding (no_visible_injury), not an injury
        sent, ids = _sentence_at(text, tt, sid, ti)
        same = [m for m in mentions if sid[m[0]] == sid[ti]]
        if same:
            slot = same[0][1]
        else:
            toks_s = {tt[k][0] for k in ids}
            if _FIRST_PERSON_START.search(sent) and not toks_s & _THIRD_PERSON and concept not in _KNOWLEDGE_CONCEPTS:
                continue
            prior = [m for m in mentions if m[0] < ti]
            slot = prior[-1][1] if prior else None
        out.append({"concept": concept, "pol": pol, "kind": kind, "evidence": sent, "sentence": sent, "slot": slot,
                    "turn": turn["turn"], "ti": ti, "span": (c0, c1), "text": text, "tt": tt, "sid": sid})
    return out


def _body_near(text, tt, ti, skip_spans=()):
    """Body part named closest to token `ti` (ignoring parts that are only part of another finding, e.g. 'chest' in 'chest pain')."""
    nt = " ".join(t for t, _, _ in tt)
    starts, pos = [], 0
    for t, _, _ in tt:
        starts.append(pos)
        pos += len(t) + 1
    best = None
    for part, rx in _BODY_RX.items():
        for a, b in _tok_spans(nt, starts, rx):
            if any(s0 <= tt[a][1] and tt[b][2] <= s1 for s0, s1 in skip_spans):
                continue
            d = min(abs(a - ti), abs(b - ti))
            if d <= 6 and (best is None or d < best[0]):
                best = (d, part)
    return best[1] if best else None


def _surface_near(tt, ti):
    nt = " ".join(t for t, _, _ in tt)
    starts, pos = [], 0
    for t, _, _ in tt:
        starts.append(pos)
        pos += len(t) + 1
    hit = [(min(abs(a - ti), abs(b - ti)), tt[a][0]) for a, b in _tok_spans(nt, starts, _FLOOR_RX)]
    hit = [h for h in hit if h[0] <= 5]
    return min(hit)[1] if hit else None

# ------------------------------------------------------------------ reconciliation
def _new_person(slot, role, age, desc, evidence, turn, text, order):
    return {"_slot": slot, "id": None, "role": role, "description": desc, "age_group": age, "evidence": evidence,
            "evidence_verified": bool(evidence) and turn is not None, "source_turn": turn, "source_text": text, "is_caller": False,
            "conditions": [],
            "medical_condition": "unknown", "possibly_trapped": None, "entrapment_status": "not_reported",
            "_order": order, "unverified_claims": []}


def _add_condition(person, cond, concept=None, origin="llm", carried=False):
    label, ckey = canonical_condition(cond["condition"])
    key = concept or ckey or ntext(label)
    cond = dict(cond, condition=label if origin == "llm" else cond["condition"])
    for c in person["conditions"]:
        if c.get("_key") == key:
            if len(cond["condition"]) > len(c["condition"]) and len(cond["condition"].split()) <= 4:
                c["condition"] = cond["condition"]
            return False
    c = dict(cond, _key=key, _origin=origin)
    if carried:
        c["carried_from_earlier_turn"] = True
    person["conditions"].append(c)
    return True


def _describe(role, age):
    return {"driver": "Car driver", "front_passenger": "Front passenger",
            "rear_passenger": "Small child in back seat" if age == "child" else "Rear-seat passenger",
            "child": "Child", "passenger": "Passenger"}.get(role, role)


def summarise_grounded(people):
    names, inj, traps = [], [], []
    for p in people:
        names.append(p["description"] + (" (the caller)" if p.get("is_caller") else ""))
        conds = []
        for c in p["conditions"]:
            cc = set(concepts_in(c["condition"]))
            if cc & NEUTRAL_CONCEPTS and not cc & INJURY_CONCEPTS:
                continue
            if cc == {"chest_pain"}:
                continue            # a symptom, reported separately (see summarise_symptoms); NOT an injury
            conds.append(c["condition"] + (" (attribution uncertain)" if c.get("attribution") == "uncertain" else ""))
        if conds:
            inj.append(f'{p["description"]}: {"; ".join(conds)}')
        if p.get("possibly_trapped") and p["possibly_trapped"].get("evidence"):
            traps.append(f'{p["description"]} (stated: "{p["possibly_trapped"]["evidence"]}")')
    return ("; ".join(names) or None, "; ".join(inj) or None, ("Possible entrapment: " + "; ".join(traps) + ".") if traps else None)


def summarise_symptoms(people):
    """'Elderly man: chest pain; sweating (forehead)' - symptoms and observable signs only (never injuries)."""
    out = []
    for p in people:
        bits = [s["symptom"] + (" (uncertain)" if s.get("attribution") == "uncertain" else "") for s in p.get("symptoms") or []]
        bits += [s["sign"] + (f" ({s['location']})" if s.get("location") else "") for s in p.get("signs") or []]
        if bits:
            out.append(f'{p["description"]}: {"; ".join(bits)}')
    return "; ".join(out) or None


def grounded_events(people):
    """Onset events (fell / collapsed) the caller actually stated for anyone."""
    return {e["event"] for p in people for e in p.get("onset_events") or []}


def posture_summary(people):
    return "; ".join(p["position"]["value"] for p in people if p.get("position"))


_GENERIC_WORDS = {"one", "ek", "एक", "a", "an", "person", "persons", "someone", "somebody", "individual", "victim", "man", "woman",
                  "people", "व्यक्ति", "आदमी", "aadmi", "कोई", "koi", "insaan", "इंसान", "unknown", "unidentified", "other", "another",
                  "injured", "affected", "occupant", "the", "of", "लोग", "log", "lok", "adult", "male", "female", "boy", "girl",
                  "लड़का", "लड़की", "औरत", "महिला", "persons"}
_DELIVERY_RX = re.compile(r"((?:डिलीवरी|डिलिवरी|delivery|डिलीवरि)\s*(?:वाला|वाली|वाले|wala|wali|wale)(?:\s+[\w" + DEV + r"']+)?)", re.I)


def is_generic_person(desc):
    """'one person' / 'ek aadmi' / 'someone': a head-count phrase, not an identified individual."""
    toks = [t for t, _, _ in tokens(desc)]
    return bool(toks) and all(t.lower() in _GENERIC_WORDS for t in toks)


def resolve_slot(slot, people):
    """A seat-less 'child' mention and a rear-seat child are the same small person (never two records)."""
    if slot == "child" and "child" not in people and "rear_passenger" in people:
        return "rear_passenger"
    return slot


def _condition_phrase(label):
    """'bleeding forehead' -> 'forehead bleeding' (natural order for a service reason)."""
    toks = label.split()
    if len(toks) == 2 and toks[0] in {"bleeding", "injured", "burn", "fracture", "pain"} and toks[1] in _BODY:
        return f"{toks[1]} {toks[0]}"
    return label


def service_reason(name, people, hz, setting, cond=None, person=None):
    """Deterministic, evidence-derived reason for a dispatch service. Never copies free model prose."""
    crash = " following a vehicle collision" if setting in ("vehicle", "both") else ""
    if name == "ambulance" and cond is not None:
        return f"Reported {_condition_phrase(cond['condition'])}{crash}"
    if name == "rescue":
        who = next((p["description"] for p in people if p.get("possibly_trapped")), "occupant")
        return f"{who} reported unable to get out" + (" (door jammed)" if any(p.get("entrapment_reason") for p in people) else "")
    if name == "fire_brigade":
        return "Caller reported fire" if hz["fire_status"] == "confirmed" else "Smoke reported in a structure; hazard to be assessed"
    return None


_WITNESS_RX = re.compile(r"पास कर रहा|pass kar raha|passing|गुज़र रहा|gujar raha|guzar raha|मुझे .{0,30}दिख|dikh raha|दिख रहे|दिख रहा|"
                         r"I (?:can )?see|I saw|मैंने देखा|maine dekha|I was passing|walking past|driving past", re.I)
# --- the CALLER says THEY cannot get out (English / Hinglish / Hindi). Clause-level rules, not a model: a first-person subject
# and an entrapment or cannot-leave predicate in the same clause, with no other person as the subject in between.
_ST_SPLIT = re.compile(r"[.!?\u0964\n;,]+|\b(?:but|lekin|par|kyunki|because|since|so)\b|क्योंकि|लेकिन|परंतु", re.I)
_ST_FIRST = re.compile(r"(?<![\w\u0900-\u097F'])(?:i|i'm|i’m|i've|we|we're|we’re|main|mai|hum|मैं|मै|हम|mujhe|mujhse|मुझे|मुझसे)(?![\w\u0900-\u097F])", re.I)
_ST_OTHERS = re.compile(r"(?<![\w\u0900-\u097F])(?:he|she|they|him|her|them|friend|dost|bahan|bahen|sister|brother|son|daughter|bhabhi|nani|nana|dada|dadi|papa|pappa|mummy|mom|dad|maa|mother|father|bhai|behen|didi|wife|"
                        r"husband|patni|pati|beta|beti|bacha|bacchi|bachcha|baccha|bachche|child|kid|baby|uncle|aunty|woh|wo|vo|unka|uska|"
                        r"वो|वह|उसके|उनके|दोस्त|पापा|मम्मी|माँ|मां|भाई|बहन|पत्नी|पति|बेटा|बेटी|बच्चा|बच्चे|बच्ची|आदमी|औरत)(?![\w\u0900-\u097F])", re.I)
_ST_JOIN = re.compile(r"(?<![\w\u0900-\u097F])(?:and|aur|with|saath|और|के साथ)(?![\w\u0900-\u097F])", re.I)
_ST_STUCK = (r"(?:trapped|stuck|locked(?:\s+(?:in|inside|up))?|caught|pinned|phas\w*|phans\w*|fans\w*|fanse|atk\w*|(?:फंस|फस|अटक|क़ैद|कैद)[\w\u0900-\u097F]*|"
             r"(?:kamre|room|andar|अंदर|कमरे)\s+(?:mein\s+|में\s+)?(?:band|बंद)\w*)")
_ST_CANT = (r"(?:(?:can(?:'|’)?t|cannot|can\s+not|couldn(?:'|’)?t|unable\s+to|not\s+able\s+to|won(?:'|’)?t\s+be\s+able\s+to)\s+(?:get\s+|go\s+|come\s+|climb\s+|find\s+(?:a\s+|the\s+|any\s+)?(?:way\s+)?)?"
            r"(?:out|outside|exit|leave|escape|down)"
            r"|(?:bahar|बाहर)\s+(?:nahi|nhi|नहीं)\s+(?:nikal|निकल|nikl|ja|जा|jaa|aa|आ)[\w\u0900-\u097F]*"
            r"|(?:nikal|निकल)[\w\u0900-\u097F]*\s+(?:nahi|nhi|नहीं)\s+(?:pa|पा|sak|सक|paa)[\w\u0900-\u097F]*"
            r"|(?:nikla|निकला)\s+(?:nahi|नहीं)\s+(?:ja|जा)[\w\u0900-\u097F]*"
            r"|no\s+way\s+out|(?:raasta|rasta|रास्ता)\s+(?:band|बंद)\w*)")
_ST_RX = re.compile(r"(?<![\w\u0900-\u097F])(" + _ST_CANT + r"|" + _ST_STUCK + r")(?![\w])", re.I)
_ST_NEG_BEFORE = re.compile(r"(?:\bnot|n['’]t|\bnever|\bnahi|\bnhi|नहीं|\bna)\s+(?:\w+\s+)?$", re.I)
_ST_NEG_AFTER = re.compile(r"^\W*(?:nahi|nhi|नहीं|not)\b", re.I)
_ST_DOOR = re.compile(r"(?:darwaz\w*|door|दरवाज[\w\u0900-\u097F]*|gate|गेट|window|खिड़की)\s+(?:[\w\u0900-\u097F]+\s+){0,3}?"
                      r"(?:(?:nahi|nhi|नहीं|won(?:'|’)?t|wont|will\s+not|not|isn(?:'|’)?t)\s*(?:khul\w*|खुल\w*|open\w*)|"
                      r"(?:jam\w*|lock\w*|stuck|blocked|band|बंद|जाम|लॉक|ताला)|(?:is\s+)?too\s+high)", re.I)
_ST_INSIDE = re.compile(r"(?<![\w\u0900-\u097F])(?:inside|andar|अंदर|in\s+the\s+(?:room|house|bathroom|building|flat|car))(?![\w\u0900-\u097F])", re.I)


def self_trapped_evidence(text):
    """The caller's own words saying THEY cannot get out (a verbatim substring of `text`), or None.
    Negations ('I am not stuck') and entrapment of OTHER people ('papa andar phase hain') do not count. Rule-based: it covers the
    phrasings above, not every possible wording; the extraction model is the other path."""
    text = text or ""
    norm = text.replace("\u0901", "\u0902").replace("\u093c", "")          # chandrabindu -> anusvara, drop nukta (indices shift: map back below)
    if len(norm) != len(text):
        norm = text.replace("\u0901", "\u0902")                              # keep 1:1 so indices stay valid; nukta handled by the patterns
    clauses, pos = [], 0
    for m in list(_ST_SPLIT.finditer(norm)) + [None]:
        end = m.start() if m else len(norm)
        if end > pos:
            clauses.append((pos, end))
        pos = m.end() if m else pos
    door_clause = any(_ST_DOOR.search(norm[a:b]) for a, b in clauses)
    for a, b in clauses:
        c = norm[a:b]
        fm = list(_ST_FIRST.finditer(c))
        if not fm:
            continue
        for pm in _ST_RX.finditer(c):
            first = [f for f in fm if f.end() <= pm.start()]
            if first:
                gap = c[first[-1].end():pm.start()]
                lead = first[-1].start()
            else:                                           # subject after the verb ("... band hoon main")
                after = [f for f in fm if f.start() >= pm.end()]
                if not after or _ST_OTHERS.search(c[:pm.start()]):
                    continue
                gap = c[pm.end():after[0].start()]
                lead = pm.start()
            if _ST_OTHERS.search(gap) and not _ST_JOIN.search(gap):
                continue
            if len(gap.split()) > 9:
                continue
            pred = pm.group(1)
            is_cant = bool(re.match(_ST_CANT, pred, re.I))
            if not is_cant and (_ST_NEG_BEFORE.search(c[:pm.start()]) or _ST_NEG_AFTER.search(c[pm.end():])):
                continue
            return text[a + lead:a + pm.end()].strip()
        # "the door will not open ... I am inside": entrapment stated in two clauses
        if door_clause and _ST_INSIDE.search(c) and fm and not _ST_OTHERS.search(c):
            return text[a:b].strip()
    return None


_VICTIM_SELF = re.compile(r"मैं (?:घायल|फंस)|mujhe chot|मुझे चोट|I am (?:hurt|injured|trapped|stuck)|I'm (?:hurt|injured|trapped|stuck)", re.I)
# a caller who says they are a passer-by / bystander / stranger, or "not a relative" (English, Hindi, Hinglish)
_BYSTANDER_RX = re.compile(
    r"\b(?:i(?:'m| am| was)|main|mai|me)\s+(?:just\s+|only\s+)?(?:a\s+|an\s+)?(?:passer[\s-]?by|passerby|bystander|stranger|witness|onlooker)\b|"
    r"\b(?:passer[\s-]?by|passerby|bystander|onlooker)\b|"
    r"\b(?:not|nahi|nahin|nhi)\s+(?:a\s+|his\s+|her\s+|their\s+|koi\s+)?(?:relative|related|family|rishtedar|rishtedaar)\b|"
    r"\b(?:rishtedaar|rishtedar)\s+(?:nahi|nahin|nhi)\b|"
    r"\b(?:i\s+)?(?:do not|don't|dont)\s+know\s+(?:him|her|them|the\s+(?:man|woman|person|patient))\b|"
    r"\b(?:main|mai|mein)\s+(?:unhe|use|usse|isse|inhe)\s+(?:nahi|nahin|nhi)\s+jaan(?:ta|ti)\b|"
    r"\b(?:ajnabi|ajnabee|rahgir|raahgir|rahgeer|rahagir)\b|"
    r"राहगीर|अजनबी|(?:मैं|में)\s+(?:उन्हें|उसे|इन्हें|इसे)\s+(?:नहीं|नही)\s+जान(?:ता|ती)|"
    r"रिश्तेदार\s+(?:नहीं|नही)|(?:नहीं|नही)\s+(?:कोई\s+)?रिश्तेदार|रिश्तेदार\s+नहीं", re.I)
_REL_SUBJ = r"(?:he|she|they|this|that|him|her|the (?:man|woman|patient|person))"
_FAMILY_WORDS = (r"father|mother|dad|mom|mum|wife|husband|son|daughter|brother|sister|grand\w+|uncle|aunt|aunty|papa|pita|maa|mummy|beta|beti|bhai|"
                 r"behen|behan|patni|pati|dada|dadi|nana|nani|chacha|chachi|mama|mami|bua|fufa|relative|cousin|in-law|family")
_FRIEND_WORDS = r"friend|dost|yaar|saheli|buddy|mate"
_KNOWN_WORDS = (r"neighbou?r|padosi|colleague|coworker|co-worker|boss|teacher|classmate|roommate|landlord|tenant|employee|student|customer|"
                r"acquaintance|client|driver of mine|maid|servant|nokar|naukar")
_FAMILY_RX = re.compile(
    rf"\b{_REL_SUBJ}\s+(?:is|was)\s+my\s+(?:{_FAMILY_WORDS})\b|"
    rf"\b(?:my|meri|mera|mere)\s+(?:{_FAMILY_WORDS})\b|"
    r"(?:मेरे|मेरी|मेरा)\s+(?:पिता|पापा|माँ|मां|मम्मी|पत्नी|पति|बेटा|बेटी|भाई|बहन|दादा|दादी|नाना|नानी|चाचा|चाची|मामा|मामी|बुआ|फूफा|रिश्तेदार)", re.I)
_FRIEND_RX = re.compile(
    rf"\b{_REL_SUBJ}\s+(?:is|was)\s+(?:my|a|an)\s+(?:close\s+|good\s+|best\s+)?(?:{_FRIEND_WORDS})\b|"
    rf"\b(?:my|meri|mera|mere)\s+(?:close\s+|good\s+|best\s+)?(?:{_FRIEND_WORDS})\b|\b(?:woh|wo|ye|yeh)\s+(?:mera|meri)\s+(?:{_FRIEND_WORDS})\b|"
    r"(?:मेरा|मेरी|मेरे)\s+(?:दोस्त|सहेली|यार|मित्र)|(?:वो|वह|ये|यह)\s+(?:मेरा|मेरी)\s+(?:दोस्त|सहेली|मित्र)", re.I)
_KNOWN_RX = re.compile(
    rf"\b{_REL_SUBJ}\s+(?:is|was)\s+(?:my|our|a|an)\s+(?:{_KNOWN_WORDS})\b|"
    rf"\b(?:my|our|meri|mera|mere|hamari|hamara)\s+(?:{_KNOWN_WORDS})\b|\bi\s+know\s+(?:him|her|them)\b|\bi\s+(?:do\s+)?know\s+(?:the\s+)?(?:man|woman|person|patient)\b|"
    r"\b(?:main|mai|mein)\s+(?:unhe|use|usse|inhe|isse)\s+jaan(?:ta|ti)\s+(?:hoon|hun|hu)\b|"
    r"(?:मेरे|मेरा|मेरी|हमारे|हमारा)\s+(?:पड़ोसी|पड़ोसन|सहकर्मी|बॉस|टीचर|शिक्षक|छात्र)|(?:मैं|में)\s+(?:उन्हें|उसे|इन्हें|इसे)\s+जान(?:ता|ती)\s+हूँ", re.I)
_NEGATION_BEFORE = re.compile(r"(?:\bnot|n't|\bnever|\bno|\bnahi|\bnahin|\bnhi|नहीं|नही)\s*(?:a\s+|an\s+|really\s+|exactly\s+|even\s+)?$", re.I)


def _affirmed_relation(rx, text):
    """First match of `rx` in `text` that is not negated ("he is NOT my father", "mera dost nahi hai")."""
    for m in rx.finditer(text):
        before = text[max(0, m.start() - 14):m.start()]
        after = text[m.end():m.end() + 14]
        if _NEGATION_BEFORE.search(before) or re.match(r"\s*(?:nahi|nahin|nhi|नहीं|नही)\b", after, re.I):
            continue
        if re.match(r"\s*(?:'s|\u2019s)\b|\s+(?:ka|ke|ki|का|के|की)\s", after, re.I):
            continue        # "my friend's father": the relation named belongs to a THIRD person, not to the patient
        return m
    return None


def caller_role(ct):
    """The caller's relationship to the patient / incident, from the caller's OWN words only (dispatcher words never count).

    victim_or_involved  the caller says they themselves are hurt / trapped
    witness             passer-by / bystander / stranger / "not a relative" / "don't know him"   (relationship=bystander_or_not_related)
                        or describes seeing the scene from outside                               (relationship=observer)
    family_member       "my father / wife / mere pita ..."                                     (relationship=relative)
    friend              "my friend / mera dost"                                                (relationship=friend)
    known_person        neighbour / colleague / boss / teacher / "I know him"                  (relationship=known_person)
    unknown             nothing said.  A relationship is never forced into a more specific class than the words support."""
    for turn in ct:
        if _VICTIM_SELF.search(turn["text"]):
            return {"role": "victim_or_involved", "relationship": "self", "evidence": turn["text"], "source_turn": turn["turn"]}
    for turn in ct:
        m = _BYSTANDER_RX.search(turn["text"])
        if m:
            return {"role": "witness", "relationship": "bystander_or_not_related", "evidence": turn["text"],
                    "matched": m.group(0), "source_turn": turn["turn"]}
    for role, rel, rx in (("family_member", "relative", _FAMILY_RX), ("friend", "friend", _FRIEND_RX), ("known_person", "known_person", _KNOWN_RX)):
        for turn in ct:
            m = _affirmed_relation(rx, turn["text"])
            if m:
                return {"role": role, "relationship": rel, "evidence": turn["text"], "matched": m.group(0), "source_turn": turn["turn"]}
    for turn in ct:
        m = _WITNESS_RX.search(turn["text"])
        if m:
            return {"role": "witness", "relationship": "observer", "evidence": turn["text"], "source_turn": turn["turn"]}
    return {"role": "unknown", "evidence": None, "source_turn": None}


def _smoke_phrase(src):
    if src.get("source"):
        return f"Smoke source stated by the caller: {src['source']}."
    bits = []
    if src.get("emerges_from"):
        bits.append(f"Smoke seen at the {src['emerges_from']}")
    elif src.get("raw_text"):
        bits.append(f"Smoke origin as {'heard' if src.get('asr_uncertain') else 'worded'}: \"{src['raw_text']}\""
                    + (" (unverified)" if src.get("asr_uncertain") else ""))
    if src.get("cause_status") == "unknown":
        bits.append("cause not known to the caller")
    return ("; ".join(bits) + ".") if bits else ""


_BREATH_TXT = {"breathing": "breathing", "not_breathing": "NOT breathing", "difficulty": "difficulty breathing", "unknown": "breathing not known"}
_CONSC_TXT = {"conscious": "conscious", "unconscious": "unconscious", "not_conscious": "not conscious"}
_RESP_TXT = {"responding": "responding", "talking": "talking", "not_responding": "not responding"}


def _patient_sentence(p):
    """One sentence restating the patient's stored fields, in a fixed order. Every clause is a stored, caller-grounded fact."""
    bits = []
    for s in p.get("symptoms") or []:
        bits.append(s["symptom"] + (" (uncertain)" if s.get("attribution") == "uncertain" else ""))
    for s in p.get("signs") or []:
        bits.append(s["sign"] + (f" ({s['location']})" if s.get("location") else ""))
    if p.get("consciousness"):
        bits.append(_CONSC_TXT.get(p["consciousness"]["status"], p["consciousness"]["status"]))
    if p.get("responsiveness"):
        bits.append(_RESP_TXT.get(p["responsiveness"]["status"], p["responsiveness"]["status"]))
    if p.get("breathing"):
        bits.append(_BREATH_TXT.get(p["breathing"]["status"], p["breathing"]["status"]))
    if p.get("position"):
        bits.append(p["position"]["value"])
    for e in p.get("onset_events") or []:
        bits.append("reported to have " + {"fell": "fallen", "collapsed": "collapsed"}[e["event"]])
    mh = (p.get("medical_history") or {}).get("status")
    if mh == "unknown":
        bits.append("medical history unknown")
    vi = (p.get("visible_injury") or {}).get("status")
    if vi == "none_reported":
        bits.append("no visible injuries reported")
    inj = [c["condition"] for c in p["conditions"] if set(concepts_in(c["condition"])) & INJURY_CONCEPTS - {"breathing_difficulty"}]
    bits += inj
    return f"{p['description']}: " + "; ".join(bits) + "."


def build_narrative(people, hz, loc, count, vehicles, caller):
    """additional_information from canonical facts ONLY. Each sentence is a restatement of a stored fact; nothing about
    severity or service choice is inferred here (those have their own fields)."""
    parts = []
    setting = hz.get("setting")
    medical = any(p.get("symptoms") or p.get("signs") or p.get("medical_history") or p.get("breathing") for p in people)
    if setting == "vehicle" or (setting == "both" and vehicles):      # "both" is the unknown default, not a vehicle incident
        v = next((x for x in vehicles if x["category"] not in ("delivery_vehicle_unclear",)), None)
        parts.append("Road/vehicle incident" + (f" involving a {v['type']}" if v else "") + ".")
    elif medical:
        parts.append("Medical emergency reported by the caller.")
    if count is not None:
        parts.append(f"Caller states {count} occupants in total.")
    for p in people:
        if p.get("symptoms") or p.get("signs") or p.get("medical_history") or p.get("breathing") or p.get("position"):
            parts.append(_patient_sentence(p))
            if p.get("possibly_trapped") is None and not p.get("medical_status_unknown"):
                continue
        bits = []
        for c in p["conditions"]:
            cc = set(concepts_in(c["condition"]))
            if p.get("symptoms") or p.get("signs"):
                break           # already stated, field by field, in the patient sentence
            if cc & NEUTRAL_CONCEPTS and not cc & INJURY_CONCEPTS:
                bits.append(c["condition"])
            else:
                bits.append(c["condition"] + (" (uncertain)" if c.get("attribution") == "uncertain" else ""))
        if p.get("medical_status_unknown"):
            bits.append("medical condition not known to the caller")
        if bits and p["role"] != "occupant":
            parts.append(f"{p['description']}: " + "; ".join(bits) + ".")
    traps = [f'{p["description"]} (stated: "{p["possibly_trapped"]["evidence"]}"'
             + (f'; {p["entrapment_reason"].lower()}' if p.get("entrapment_reason") else "") + ")"
             for p in people if p.get("possibly_trapped") and p["possibly_trapped"].get("evidence")]
    if traps:
        parts.append("Possible entrapment: " + "; ".join(traps) + ".")
    unk = [p for p in people if p["role"] == "occupant"]
    if unk:
        parts.append(f"{len(unk)} occupant(s) not yet identified.")
    if hz.get("summary"):
        parts.append(hz["summary"] + (" " + _smoke_phrase(hz["smoke_source"]) if hz.get("smoke_source") else ""))
    if caller and caller.get("role") == "witness":
        parts.append("Caller appears to be a witness"
                     + (" (says they are a bystander / not related to the patient)" if caller.get("relationship") == "bystander_or_not_related" else "")
                     + ", not an occupant.")
    if caller and caller.get("role") == "family_member":
        parts.append("Caller says the patient is their relative.")
    if caller and caller.get("role") == "friend":
        parts.append("Caller says the patient is their friend.")
    if caller and caller.get("role") == "known_person":
        parts.append("Caller says they know the patient (not a relative).")
    return " ".join(parts)


def validate_narrative(text, facts):
    """Check a free-text narrative (e.g. from the service agent) against the canonical facts.
    -> {"consistent": bool, "problems": [str]}. Never edits; callers decide how to present a failing narrative."""
    problems, t = [], (text or "")
    nt = ntext(t)
    people = facts.get("affected_people") or []
    injured = [p for p in people if any(set(concepts_in(c["condition"])) & INJURY_CONCEPTS for c in p.get("conditions") or [])]
    if re.search(r"multiple (?:injur|casualt|victim)|several injur|many injur", nt) and len(injured) < 2:
        problems.append(f"narrative says multiple injuries but {len(injured)} injured person(s) are grounded")
    sev = facts.get("severity_rule_based") or facts.get("severity")
    m = re.search(r"\b(low|medium|high|critical)\s+severity|severity\s+(?:is\s+)?(low|medium|high|critical)", nt)
    if m and sev and (m.group(1) or m.group(2)) != sev:
        problems.append(f"narrative states {m.group(1) or m.group(2)} severity; rule-based severity is {sev}")
    grounded = {c for p in people for cd in p.get("conditions") or [] for c in concepts_in(cd["condition"])}
    bad = {c for c, pol in concepts_in(t).items() if c in CLAIM_CONCEPTS and pol == "present"} - grounded
    if bad:
        problems.append(f"mentions {', '.join(sorted(bad))} which no caller statement supports")
    said_ev = {c for c, pol in concepts_in(t).items() if c in ("collapsed", "fell") and pol == "present"} - grounded_events(people)
    if said_ev:
        said = posture_summary(people)
        problems.append(f"says the person {', '.join(sorted(said_ev))}, which the caller did not state"
                        + (f" (caller said: {said})" if said else ""))
    hz = facts.get("hazard_status")
    if isinstance(hz, dict):
        said_fire = {c for c, pol in concepts_in(t).items() if c in ("fire", "flame", "explosion") and pol == "present"}
        if said_fire and hz.get("fire_status") != "confirmed":
            problems.append(f"mentions {', '.join(sorted(said_fire))}, but the caller did not confirm a fire "
                            f"(fire status: {hz.get('fire_status')})")
    n_svc = len([x for x in (facts.get("required_services") or []) if isinstance(x, dict)])
    if re.search(r"multiple services|more than one service|several services|multiple agencies|multiple emergency services", nt) and n_svc < 2:
        problems.append(f"narrative says multiple services are required but {n_svc} service(s) are supported by caller evidence")
    if "unsure" in nt and "severity" in nt:
        problems.append("expresses severity uncertainty that is not in the caller transcript")
    return {"consistent": not problems, "problems": problems}



def _surface_word(w):
    return {"floor": "floor", "फर्श": "floor", "farsh": "floor", "फ्लोर": "floor", "ground": "ground", "zameen": "ground",
            "जमीन": "ground", "road": "road", "सड़क": "road", "pavement": "pavement"}.get(w, w)


def _apply_finding(person, f):
    """Store ONE grounded finding on a person as a distinct, typed field (symptom / sign / consciousness / responsiveness /
    breathing / position / history / visible injury). Nothing is merged into a generic 'injury'."""
    c, pol, kind = f["concept"], f["pol"], f["kind"]
    ref = {"evidence": f["evidence"], "evidence_verified": True, "source_turn": f["turn"]}
    base = dict(ref, source_text=f["text"], caller_words=f["evidence"])
    role_person = person["role"] in ("driver", "front_passenger", "rear_passenger", "child")
    hedge, unknown, neg = pol == "uncertain" and kind == "hedge", pol == "uncertain" and kind == "unknown", pol == "negated"
    norm_ev = ntext(f["evidence"])

    def newer(field):
        cur = person.get(field)
        return cur is None or (f["turn"] or 0) >= (cur.get("source_turn") or 0)

    def cond(label, concept, attrib="stated"):
        _add_condition(person, dict(base, condition=label, attribution=attrib), concept=concept, origin="grounded_clause")

    def drop_exclusive(concept):
        for c0 in list(person["conditions"]):
            if c0.get("_key") in _EXCLUSIVE.get(concept, ()) and (c0.get("source_turn") or 0) < (f["turn"] or 0):
                person.setdefault("superseded_conditions", []).append(dict(c0, superseded_by_turn=f["turn"]))
                person["conditions"].remove(c0)

    if c in ("chest_pain", "sweating"):
        name = "chest pain" if c == "chest_pain" else "sweating"
        if neg:
            person.setdefault("denied_symptoms", []).append(dict(ref, symptom=name))
        elif unknown:
            person.setdefault("symptoms_unknown", []).append(dict(ref, symptom=name))
        elif c == "chest_pain":
            if not any(s["symptom"] == name for s in person.setdefault("symptoms", [])):
                person["symptoms"].append(dict(ref, symptom=name, **({"attribution": "uncertain"} if hedge else {})))
            cond("chest pain", "chest_pain", "uncertain" if hedge else "stated")
        else:
            chest = [(a, b) for k, _p, _i, _j, a, b, _kd in concept_matches_ex(f["text"]) if k == "chest_pain"]
            loc = _body_near(f["text"], f["tt"], f["ti"], skip_spans=chest)
            if not any(s["sign"] == name for s in person.setdefault("signs", [])):
                person["signs"].append(dict(ref, sign=name, **({"location": loc} if loc else {}), **({"attribution": "uncertain"} if hedge else {})))
    elif c in ("conscious", "unconscious"):
        if not unknown and newer("consciousness"):
            st = ("unconscious" if c == "unconscious" else "conscious") if not neg else ("not_conscious" if c == "conscious" else "conscious")
            person["consciousness"] = dict(ref, status=st, **({"attribution": "uncertain"} if hedge else {}))
        if not role_person and not unknown and not neg:
            drop_exclusive(c)
            cond(c, c, "uncertain" if hedge else "stated")
    elif c == "talking":
        if not unknown and newer("responsiveness"):
            person["responsiveness"] = dict(ref, status=("not_responding" if neg else "responding" if "respond" in norm_ev else "talking"),
                                            **({"attribution": "uncertain"} if hedge else {}))
        if not role_person and not unknown and not neg:
            drop_exclusive(c)
            cond("talking", "talking", "uncertain" if hedge else "stated")
    elif c in ("breathing", "breathing_difficulty"):
        if newer("breathing"):
            if c == "breathing_difficulty":
                st = "difficulty" if not neg else "breathing"
            else:
                st = "unknown" if unknown else ("not_breathing" if neg else "breathing")
            person["breathing"] = dict(ref, status=st, **({"attribution": "uncertain"} if hedge else {}))
        if c == "breathing" and neg:
            cond("not breathing", "breathing_difficulty")
        elif c == "breathing_difficulty" and not neg and not unknown and not role_person:
            cond("breathing difficulty", "breathing_difficulty", "uncertain" if hedge else "stated")
    elif c in ("sitting", "lying"):
        if not neg and not unknown and newer("position"):
            surf = _surface_near(f["tt"], f["ti"])
            word = "sitting" if c == "sitting" else "lying"
            person["position"] = dict(ref, concept=c, value=word + (f" on {_surface_word(surf)}" if surf else ""))
    elif c in ("fell", "collapsed"):
        if not neg and not unknown and not any(e["event"] == c for e in person.setdefault("onset_events", [])):
            person["onset_events"].append(dict(ref, event=c, **({"attribution": "uncertain"} if hedge else {})))
    elif c == "medical_history":
        if newer("medical_history"):
            person["medical_history"] = dict(ref, status="unknown" if (unknown or neg) else "uncertain" if hedge else "stated")
    elif c == "no_visible_injury":
        if not neg and not unknown and newer("visible_injury"):
            person["visible_injury"] = dict(ref, status="none_reported")
    elif c in INJURY_CONCEPTS:
        if neg:
            if c == "injured" and newer("visible_injury"):
                person["visible_injury"] = dict(ref, status="none_reported")
        elif unknown:
            if not role_person:
                person["medical_status_unknown"] = dict(ref)
        elif not role_person:
            label = c
            if c in ("bleeding", "injured", "burn", "fracture", "pain"):
                part = _body_near(f["text"], f["tt"], f["ti"])
                label = f"{c} {part}" if part else c
            cond(label, c, "uncertain" if hedge else "stated")


def reconcile_incident(extraction, turns, prev=None):
    """Rebuild people / vehicles / services / location of an extraction so everything is grounded in CALLER turns.
    Returns a NEW dict. `prev` (earlier merged assessment) is re-verified against the current turns, never trusted."""
    out = copy.deepcopy(extraction or {})
    nturns = normalise_turns(turns)
    ct = caller_turns(nturns)
    notes = list(out.get("_merge_notes") or [])
    people, unverified, vehicles, groups = {}, [], [], []

    cands = [(e, False) for e in (out.get("affected_people") or []) if isinstance(e, dict)]
    cands += [(e, True) for e in ((prev or {}).get("affected_people") or []) if isinstance(e, dict)]
    for v in (out.get("vehicles") or []):
        if isinstance(v, dict) and v.get("type"):
            cands.append(({"description": v["type"], "evidence": v.get("evidence")}, False))

    # 1. skeleton from the caller's own words
    det = []
    for turn in ct:
        for rm in role_mentions(turn["text"]):
            slot, role, age = slot_for(rm[0])
            if not slot or slot in ("witness", "passenger"):
                continue
            if slot not in people:
                people[slot] = _new_person(slot, role, age, _describe(role, age), turn["text"][rm[3]:rm[4]], turn["turn"],
                                           turn["text"], (turn["turn"], 0, rm[3]))
            elif age == "child":
                people[slot]["age_group"] = "child"
                if role == "rear_passenger":
                    people[slot]["role"], people[slot]["description"] = role, _describe(role, age)
        det += clause_conditions(turn)
        st_ev = self_trapped_evidence(turn["text"])
        st_origin = "rule"
        if not st_ev:
            # language-model judgement (self_state_agent), accepted ONLY when its quote is the caller's own words in THIS turn
            for item in out.get("caller_self_trapped") or []:
                q = (item or {}).get("evidence") if isinstance(item, dict) else None
                if q and item.get("turn") in (turn.get("turn"), None) and q.lower() in turn["text"].lower() and len(q) <= 160:
                    st_ev, st_origin = turn["text"][turn["text"].lower().find(q.lower()):][:len(q)], "model_judgement"
                    break
        if st_ev and "caller" not in people:
            people["caller"] = _new_person("caller", "caller", None, "the caller", st_ev, turn["turn"], turn["text"], (turn["turn"], 0, 0))
            people["caller"]["is_caller"] = True
        if st_ev and people.get("caller") and people["caller"]["possibly_trapped"] is None:
            people["caller"]["possibly_trapped"] = {"evidence": st_ev, "evidence_verified": True,
                                                    **({"origin": "model_judgement"} if st_origin != "rule" else {})}
            people["caller"]["entrapment_source_turn"], people["caller"]["entrapment_status"] = turn["turn"], "reported"
        for pm in patient_mentions(turn["text"]):
            roles_here = [r for r in role_mentions(turn["text"]) if "witness" not in r[0] and r[1] <= pm["tj"] + 3 and pm["ti"] - 3 <= r[2]]
            rs = slot_for(roles_here[0][0])[0] if roles_here else None
            if rs and rs in people:                    # "the elderly driver": the age belongs to the vehicle role already recorded
                people[rs]["age_group"] = people[rs].get("age_group") or pm["age_group"]
                if pm["sex"]:
                    people[rs]["sex"] = pm["sex"]
                continue
            slot = resolve_patient_slot(pm["slot"], people)
            if pm["sex"] and "patient:unspecified" in people and slot not in people \
                    and not [s for s in people if s.startswith("patient:") and s != "patient:unspecified"]:
                old_p = people.pop("patient:unspecified")       # the earlier sex-less "patient" is this same person
                old_p["_slot"], old_p["description"], old_p["sex"] = slot, pm["desc"], pm["sex"]
                old_p["age_group"] = pm["age_group"] or old_p["age_group"]
                people[slot] = old_p
            if slot not in people:
                people[slot] = _new_person(slot, "patient", pm["age_group"], pm["desc"], turn["text"][pm["cs"]:pm["ce"]], turn["turn"],
                                           turn["text"], (turn["turn"], 0, pm["cs"]))
                if pm["sex"]:
                    people[slot]["sex"] = pm["sex"]
            elif pm["age_group"] and not people[slot]["age_group"]:
                people[slot]["age_group"], people[slot]["description"] = pm["age_group"], pm["desc"]

    if "child" in people and "rear_passenger" in people and people["child"]["role"] == "child":
        # a seat-less "child" mention and a rear-seat occupant are the same small person; never two records.
        # Conditions later bound to the 'child' slot are routed to the rear passenger by resolve_slot().
        rp, ch = people["rear_passenger"], people.pop("child")
        rp["age_group"] = "child"
        rp["description"] = _describe("rear_passenger", "child")
        rp["order_hint"] = ch["_order"]

    # 2. model / previous entries
    count0 = occupant_count(nturns)["count"]
    dropped_generic_ids, delivery_hits = [], []
    for entry, carried in cands:
        if entry.get("role") == "occupant":
            continue
        desc = (entry.get("description") or "").strip()
        kind, n = classify_entry(desc)
        if kind == "vehicle":
            vehicles.append((desc, entry))
            continue
        if kind == "group":
            groups.append(n)
            for c in entry.get("conditions") or []:
                unverified.append({"scope": desc, "claim": c.get("condition") if isinstance(c, dict) else str(c),
                                   "reason": "stated for a head-count group, not an identified person"})
            continue
        slot = role = age = None
        for rm in role_mentions(desc) or role_mentions(entry.get("evidence") or ""):
            slot, role, age = slot_for(rm[0])
            if slot:
                break
        if slot == "witness":
            continue
        slot = resolve_slot(slot, people) if slot else slot
        if slot is None:
            pms = patient_mentions(desc) or patient_mentions(entry.get("evidence") or "")
            if pms:
                slot = resolve_patient_slot(pms[0]["slot"], people)
                slot = slot if slot in people else None
        if slot is None and is_generic_person(desc):
            solo = [s for s, q in people.items() if not q.get("is_caller") and q["role"] not in ("witness", "occupant")]
            if len(solo) == 1:                  # "one person" on a call with exactly one identified person IS that person
                slot = solo[0]
        if slot in (None, "passenger") and _DELIVERY_RX.search(_nt(desc)) and not is_generic_person(desc):
            delivery_hits.append(desc)      # an uncertain vehicle phrase ("delivery wala ...") is NOT a person
            continue
        if slot is None and is_generic_person(desc):
            # an anonymous head-count entry ("one person"): never an extra victim once the occupants are identified
            n_ident = len([q for q in people.values() if q["role"] in ("driver", "front_passenger", "rear_passenger", "child", "patient")])
            if count0 is not None and n_ident >= count0:
                if entry.get("id"):
                    dropped_generic_ids.append(entry["id"])
                for c in entry.get("conditions") or []:
                    unverified.append({"scope": "unidentified person", "claim": c.get("condition") if isinstance(c, dict) else str(c),
                                       "evidence": c.get("evidence") if isinstance(c, dict) else None,
                                       "reason": f"generic person entry; all {count0} occupants already identified"})
                notes.append(f"generic person entry '{desc}' not kept: all {count0} occupants are identified")
                continue
        pev = ground_quote(entry.get("evidence"), ct) if entry.get("evidence") else {"verified": False}
        if slot is None and ntext(desc) in ("the caller", "caller", "myself", "me", "i", "main", "the person calling", "caller himself", "caller herself"):
            if "caller" not in people and pev["verified"]:
                people["caller"] = _new_person("caller", "caller", age, "the caller", entry.get("evidence"), pev["turn"], pev["source_text"],
                                               (pev["turn"] or 0, 0, 0))
                people["caller"]["is_caller"] = True
            if "caller" in people:
                slot = "caller"
        if slot in (None, "passenger"):
            if entry.get("is_caller") is True and entry.get("caller_evidence") and ground_quote(entry["caller_evidence"], ct)["verified"]:
                slot, role = "caller", "caller"
            elif slot == "passenger":
                role = "passenger"
            else:
                slot, role = "other:" + ntext(desc), "other"
            if slot not in people:
                if not pev["verified"]:
                    unverified.append({"scope": desc, "claim": "person", "reason": "wording not found in any caller turn"})
                    continue
                people[slot] = _new_person(slot, role, age, desc, entry.get("evidence"), pev["turn"], pev["source_text"],
                                           (pev["turn"] or 0, 0, 0))
                people[slot]["is_caller"] = slot == "caller"
        person = people.get(slot)
        if person is None:
            continue
        if pev["verified"] and person["role"] not in ("driver", "front_passenger", "rear_passenger", "child"):
            person["evidence"], person["source_turn"], person["source_text"] = entry.get("evidence"), pev["turn"], pev["source_text"]
        for c in entry.get("conditions") or []:
            if isinstance(c, str):
                c = {"condition": c, "evidence": None}
            if not isinstance(c, dict) or not c.get("condition"):
                continue
            g = ground_quote(c.get("evidence"), ct) if c.get("evidence") else {"verified": False}
            if g["verified"]:
                ok, attrib, why = condition_supported(c["condition"], c.get("evidence"), g["source_text"], g["span"])
            else:
                ok, attrib, why = False, None, "wording not found in any caller turn"
            if not ok:
                person["unverified_claims"].append({"claim": c["condition"], "evidence": c.get("evidence"), "reason": why})
                unverified.append({"scope": person["description"], "claim": c["condition"], "evidence": c.get("evidence"), "reason": why})
                continue
            target = person
            for dc in det:      # a condition spoken inside ANOTHER role's clause belongs to that person
                s2, _r, _a = slot_for(dc["role_key"])
                s2 = resolve_slot(s2, people)
                if dc["concept"] == "medical_unknown":
                    continue
                if dc["turn"] == g["turn"] and s2 in people and s2 != slot and dc["concept"] in concepts_in(c["condition"]) \
                        and ground_quote(c["evidence"], [{"turn": dc["turn"], "speaker": "caller", "text": dc["source_text"]}])["verified"] \
                        and ntext(dc["evidence"]) in ntext(dc["source_text"]):
                    target = people[s2]
                    notes.append(f"condition '{c['condition']}' attached to {target['description']} (stated in that person's clause)")
                    break
            _add_condition(target, {"condition": c["condition"], "evidence": c["evidence"], "evidence_verified": True,
                                    "attribution": attrib, "source_turn": g["turn"], "source_text": g["source_text"],
                                    "caller_words": g["matched_text"]}, carried=carried)
        trap = entry.get("possibly_trapped")
        if isinstance(trap, dict) or trap is True:
            tev = trap.get("evidence") if isinstance(trap, dict) else None
            g = ground_quote(tev, ct) if tev else {"verified": False}
            if g["verified"] and _ctx_polarity(tev, g["source_text"], g["span"]).get("trapped") == "present":
                person["possibly_trapped"] = {"evidence": tev, "evidence_verified": True}
                person["entrapment_source_turn"], person["entrapment_status"] = g["turn"], "reported"
            else:
                unverified.append({"scope": person["description"], "claim": "trapped", "evidence": tev,
                                   "reason": "entrapment wording not found in a caller turn"})

    # 3. deterministic caller-quoted conditions / entrapment (in turn order: a later statement about the SAME person
    #    supersedes an earlier contradicting one; earlier facts about other people and other aspects are untouched)
    for dc in det:
        slot, _r, _a = slot_for(dc["role_key"])
        person = people.get(resolve_slot(slot, people))
        if person is None:
            continue
        if dc.get("negated") or dc["concept"] in _EXCLUSIVE:
            drop = {dc["concept"]} if dc.get("negated") else _EXCLUSIVE[dc["concept"]]
            keep = []
            for c in person["conditions"]:
                if c["_key"] in drop and (c.get("source_turn") or 0) < dc["turn"]:
                    person.setdefault("superseded_conditions", []).append(dict(c, superseded_by_turn=dc["turn"]))
                    notes.append(f"{person['description']}: '{c['condition']}' (turn {c.get('source_turn')}) superseded by turn {dc['turn']}")
                else:
                    keep.append(c)
            person["conditions"] = keep
            if dc.get("negated"):
                continue
        if dc["concept"] == "medical_unknown":
            person["medical_status_unknown"] = {"evidence": dc["evidence"], "evidence_verified": True, "source_turn": dc["turn"]}
            continue
        if dc["concept"] in ("trapped", "door_jam"):
            cur = person["possibly_trapped"]
            if cur is None or (cur.get("evidence") and unknown_frame_spans(cur["evidence"]) and dc["evidence"] in cur["evidence"]):
                # a model quote that also swallowed "...uska medical condition nahi pata" is narrowed to the entrapment words
                person["possibly_trapped"] = {"evidence": dc["evidence"], "evidence_verified": True}
                person["entrapment_source_turn"], person["entrapment_status"] = dc["turn"], "reported"
            if concepts_in(dc["evidence"]).get("door_jam") == "present":
                person["entrapment_reason"] = "Door jammed"
            continue
        _add_condition(person, {"condition": dc["condition"], "evidence": dc["evidence"], "evidence_verified": True,
                                "attribution": dc["attribution"], "source_turn": dc["turn"], "source_text": dc["source_text"],
                                "caller_words": dc["evidence"]}, concept=dc["concept"], origin="grounded_clause")

    # 3b. structured medical findings (symptom / sign / consciousness / responsiveness / breathing / position / history / visible injury)
    solo_slots = [s for s, q in people.items() if not q.get("is_caller") and q["role"] not in ("witness", "occupant")]
    for turn in ct:
        for f in medical_findings(turn):
            slot = f["slot"]
            if slot:
                slot = resolve_slot(resolve_patient_slot(slot, people), people)
            if (slot is None or slot not in people) and len(solo_slots) == 1:
                slot = solo_slots[0]
            if slot in people:
                _apply_finding(people[slot], f)
    for q in people.values():
        vi = q.get("visible_injury")
        if vi and any(set(concepts_in(c["condition"])) & {"bleeding", "injured", "burn", "fracture"} for c in q["conditions"]):
            vi["status"] = "conflicting_statements"

    # 4. head-count -> anonymous placeholders only for occupants not yet identified
    oc = occupant_count([dict(t, text=without_errand_sentences(t["text"])) if t["speaker"] == "caller" else t for t in nturns])
    count = oc["count"]
    if count is None and groups and not any(p["role"] in ("driver", "front_passenger", "rear_passenger", "child", "patient") for p in people.values()):
        count = max(g for g in groups if g) if any(groups) else None
    ctx_ok, ctx_why = occupant_context(ct, people)
    if count is not None and not ctx_ok:
        notes.append(f"head-count {count} not used as people involved: {ctx_why} (a quantity such as 'for two people' is not an occupant count)")
        count, oc = None, {"count": None, "evidence": [], "ignored": {"count": count, "reason": ctx_why}}
    identified = len([s for s, p in people.items() if p["role"] in ("driver", "front_passenger", "rear_passenger", "child", "patient")])
    if count is not None:
        generic = [s for s in people if s == "passenger" or s.startswith("other:")]
        surplus = len(generic) - max(0, count - identified)
        for sl in sorted([g for g in generic if g.startswith("other:")], key=lambda g: people[g]["_order"], reverse=True):
            if surplus <= 0 or people[sl]["conditions"]:
                continue
            gp = people.pop(sl)
            surplus -= 1
            generic.remove(sl)
            notes.append(f"unattached person entry '{gp['description']}' not kept: it would exceed the stated head-count of {count}")
            if gp.get("id"):
                dropped_generic_ids.append(gp["id"])
        need = max(0, count - identified)
        veh_hint = next((vehicle_type_in(t["text"]) for t in ct if not benign_quantity_turn(t) and vehicle_type_in(t["text"])), None)
        ph_desc = ("Car occupant (not yet identified)" if veh_hint == "car" else
                   "Vehicle occupant (not yet identified)" if veh_hint else "Person involved (not yet identified)")
        for i in range(max(0, need - len(generic)) if oc["evidence"] else 0):     # no caller-quoted count -> group-level info only
            ev = oc["evidence"][-1] if oc["evidence"] else {}
            ph = _new_person(f"occupant#{i + 1}", "occupant", None, ph_desc, ev.get("text"),
                             ev.get("turn"), ev.get("text"), ((ev.get("turn") or 0), 1, i))
            people[ph["_slot"]] = ph
        if "passenger" in people and identified >= count:
            for c in people.pop("passenger")["conditions"]:
                unverified.append({"scope": "unplaced passenger", "claim": c["condition"],
                                   "reason": "could not be bound to an identified occupant"})
        count = max(count, identified)

    # 5. stable ids
    ordered = sorted(people.values(), key=lambda p: p["_order"])
    prev_ids = {pp.get("identity_key") or pp.get("role"): pp["id"] for pp in (prev or {}).get("affected_people") or []
                if isinstance(pp, dict) and pp.get("id") and pp.get("role") != "occupant"}
    free_occ = [pp["id"] for pp in (prev or {}).get("affected_people") or [] if isinstance(pp, dict) and pp.get("role") == "occupant"]
    free_occ += [i for i in dropped_generic_ids if i not in free_occ]
    free_occ.sort(key=lambda x: (len(x), x))
    used = set()
    for p in ordered:
        pid = prev_ids.get(p["_slot"])
        if pid and pid not in used:
            p["id"] = pid
            used.add(pid)
    n = 1
    for p in ordered:
        if p["id"]:
            continue
        if p["role"] != "occupant" and free_occ and free_occ[0] not in used:
            p["id"] = free_occ.pop(0)
        else:
            while f"P{n}" in used:
                n += 1
            p["id"] = f"P{n}"
        used.add(p["id"])
    final = []
    for p in ordered:
        p["medical_condition"] = "unknown"
        if p["conditions"]:
            real = any(c["_key"] not in NEUTRAL_CONCEPTS for c in p["conditions"])
            p["medical_condition"] = "reported" if real else "no injury reported (status only)"
        elif p.get("medical_status_unknown"):
            p["medical_condition"] = "unknown (caller stated it is not known)"
        if p["possibly_trapped"] is None and p["role"] in ("child", "rear_passenger", "occupant"):
            p["entrapment_status"] = "unknown"
        for c in p["conditions"]:
            c.pop("_key", None)
            c.pop("_origin", None)
        p["identity_key"] = p.pop("_slot")
        p.pop("_order")
        if not p["unverified_claims"]:
            p.pop("unverified_claims")
        final.append(p)

    # 6. vehicles (a model vehicle whose wording is in no caller turn is replaced by what the caller actually said)
    veh_out, seen = [], set()
    errand_turns = {t["turn"] for t in ct if benign_quantity_turn(t)}      # "I need a taxi for 3 people" names no vehicle involved
    for desc, entry in vehicles:
        g = ground_quote(entry.get("evidence"), ct) if entry.get("evidence") else {"verified": False}
        if not g["verified"] or g.get("turn") in errand_turns:
            continue
        key = ntext(desc)
        if key in seen:
            continue
        seen.add(key)
        et = {t for t, _, _ in tokens(entry.get("evidence") or "")}
        asr_unc = bool(not all(any(_tok_match(a, b) for b in et) for a in [t for t, _, _ in tokens(desc)]))
        veh_out.append({"type": desc, "category": vehicle_type_in(desc) or desc, "evidence": entry.get("evidence"),
                        "evidence_verified": True, "source_turn": g.get("turn"), "asr_uncertain": asr_unc,
                        **({"raw_text": g["matched_text"]} if asr_unc else {})})
    for turn in ct:
        if turn["turn"] in errand_turns:
            continue
        nt = _nt(turn["text"])
        for k, rx in _VEH_RX.items():
            if rx.search(nt) and not any(v["category"] == k for v in veh_out):
                veh_out.append({"type": k, "category": k, "evidence": turn["text"], "evidence_verified": True,
                                "source_turn": turn["turn"], "asr_uncertain": False, "origin": "caller_words"})
    for turn in ct:                                  # "delivery wala <garbled>": keep the raw words, resolve nothing
        for m in _DELIVERY_RX.finditer(turn["text"]):
            raw = m.group(1).strip()
            words = raw.split()
            tail = words[-1] if len(words) > 1 else ""
            known = vehicle_type_in(tail) if tail else None
            if known:
                continue
            if any(v.get("raw_text") == raw for v in veh_out):
                continue
            veh_out.append({"type": "delivery vehicle (exact type unclear)", "category": "delivery_vehicle_unclear",
                            "evidence": turn["text"], "evidence_verified": True, "source_turn": turn["turn"],
                            "asr_uncertain": True, "raw_text": raw, "origin": "caller_words",
                            "note": "Caller wording preserved as heard; not resolved to a vehicle type or a person."})
    for v in veh_out:
        if v["category"] == "car" and count is not None:
            v["occupant_count"] = count

    # 7. services: caller-grounded AND meaning-matched
    svc_out, unv_svc, seen_s = [], [], set()
    injury = next(((c, p) for p in final for c in p["conditions"] if set(concepts_in(c["condition"])) & CLAIM_CONCEPTS), None)
    hz = hazard_status(ct)
    entries = [(s, False) for s in (out.get("required_services") or []) if isinstance(s, dict)]
    entries += [(s, True) for s in ((prev or {}).get("required_services") or []) if isinstance(s, dict)]
    for s, carried in entries:
        name = (s.get("service") or "").lower().replace(" ", "_")
        if name in seen_s or name not in ("ambulance", "police", "fire_brigade", "rescue"):
            continue
        g = ground_quote(s.get("evidence"), ct) if s.get("evidence") else {"verified": False}
        ec = _ctx_polarity(s.get("evidence") or "", g.get("source_text"), g.get("span")) if g["verified"] else {}
        ok, why = False, "wording not found in any caller turn"
        if g["verified"]:
            if name == "ambulance":
                ok, why = any(ec.get(c) in ("present", "uncertain") for c in CLAIM_CONCEPTS | {"collapsed", "medical_event"}), "evidence does not describe an injury or a medical symptom"
                if not ok and injury:
                    s = dict(s, evidence=injury[0]["evidence"])
                    g, ok = {"verified": True, "turn": injury[0]["source_turn"]}, True
            elif name == "fire_brigade":
                smoke_ok = (ec.get("smoke") == "present" and hz["setting"] in ("structure", "both", "unknown")
                            and hz["flame_observed"] is not False and hz["fire_status_detail"] not in ("uncertain", "suspected"))
                ok = any(ec.get(c) == "present" for c in ("fire", "flame", "explosion")) or smoke_ok
                if not ok and hz["fire_status"] == "confirmed" and hz.get("evidence") and hz.get("source_turn") is not None:
                    # the model quoted a different sentence (e.g. "I cannot get out"); the caller DID state the fire elsewhere
                    s = dict(s, evidence=hz["evidence"])
                    g, ok = {"verified": True, "turn": hz["source_turn"]}, True
                why = "evidence does not state a confirmed fire (vehicle smoke / unconfirmed fire is a hazard to assess)"
            elif name == "rescue":
                ok, why = ec.get("trapped") == "present" or any(p.get("possibly_trapped") for p in final), "evidence does not state entrapment"
            else:
                ok = bool(re.search(r"chori|चोरी|theft|robb|attack|हमला|hamla|threat|धमकी|dhamki|weapon|gun|knife|चाकू|follow|पीछा|stalk|"
                                    r"assault|kidnap|अपहरण|violence|मारपीट", ntext(s.get("evidence") or "")))
                why = "evidence does not describe a crime or threat"
        if ok:
            seen_s.add(name)
            cond_for = None
            if name == "ambulance":
                cond_for = next((c for p in final for c in p["conditions"] if c["evidence"] == s.get("evidence")
                                 and set(concepts_in(c["condition"])) & CLAIM_CONCEPTS), None) or (injury[0] if injury else None)
            reason = service_reason(name, final, hz, hz["setting"], cond_for) or s.get("reason")
            model_reason = s.get("reason")
            if model_reason and ntext(model_reason) != ntext(reason or ""):
                grounded_c = {c for p in final for cd in p["conditions"] for c in concepts_in(cd["condition"])}
                unsupported = {c for c, pol in concepts_in(model_reason).items() if c in MEDICAL_CONCEPTS and pol == "present"} - grounded_c
                if unsupported:
                    unv_svc.append({"scope": "service reason", "service": name, "claim": model_reason, "evidence": s.get("evidence"),
                                    "reason": f"model reason mentions {', '.join(sorted(unsupported))}, which no caller statement supports"})
            svc_out.append({"service": name, "reason": reason, "evidence": s.get("evidence"), "evidence_verified": True,
                            "source_turn": g.get("turn"), **({"carried_from_earlier_turn": True} if carried else {})})
        else:
            unv_svc.append({"scope": "service", "service": name, "evidence": s.get("evidence"), "reason": why})
    if injury and "ambulance" not in seen_s:
        c, p = injury
        svc_out.append({"service": "ambulance", "reason": service_reason("ambulance", final, hz, hz["setting"], c), "evidence": c["evidence"],
                        "evidence_verified": True, "source_turn": c["source_turn"], "origin": "grounded_condition"})

    # 8. hazards the dispatcher must ASSESS (never stated as confirmed facts)
    prompts = []
    for p in final:
        if p.get("possibly_trapped"):
            prompts.append({"type": "rescue_assessment", "service": "rescue", "source_turn": p.get("entrapment_source_turn"),
                            "evidence": p["possibly_trapped"].get("evidence"),
                            "text": f"{p['description']} reported unable to get out"
                                    + (f" ({p['entrapment_reason'].lower()})" if p.get("entrapment_reason") else "")
                                    + ". Dispatcher to assess whether rescue / extrication support is needed."})
    if hz["fire_status"] == "unconfirmed" and not any(sv["service"] == "fire_brigade" for sv in svc_out):
        prompts.append({"type": "hazard_assessment", "service": "fire_brigade", "evidence": hz["evidence"], "source_turn": hz["source_turn"],
                        "text": ("Smoke reported" + ("; the caller saw no flames or fire" if hz["flame_observed"] is False else " without confirmed flame/fire")
                                 + (" and does not know the cause" if (hz.get("smoke_source") or {}).get("cause_status") == "unknown" else "")
                                 + ". Dispatcher to assess whether a fire hazard exists and whether fire-service support is needed. "
                                   "Not a confirmed fire; fire brigade is not recommended on this evidence alone.")})
    to_assess = [{"service": pr["service"], "status": "to_assess", "reason": pr["text"], "evidence": pr.get("evidence"),
                  "source_turn": pr.get("source_turn"),
                  "note": "assessment prompt for the dispatcher - not a recommendation and not a dispatch"}
                 for pr in prompts if pr.get("service") and not any(sv["service"] == pr["service"] for sv in svc_out)]

    loc = aggregate_location(nturns, out.get("location") or (prev or {}).get("location"))

    out.update(affected_people=final, vehicle_details=veh_out, required_services=svc_out,
               unverified_claims=unverified + unv_svc, assessment_prompts=prompts, services_to_assess=to_assess, hazard_status=hz,
               occupant_count=({"count": count, "evidence": oc["evidence"],
                                "vehicle": (sorted({v["category"] for v in veh_out if v.get("evidence_verified") and v.get("category") != "delivery_vehicle_unclear"}) or [None])[0]
                                if len({v["category"] for v in veh_out if v.get("evidence_verified") and v.get("category") != "delivery_vehicle_unclear"}) == 1 else None,
                                "scope": "group" if not any(p["role"] == "occupant" for p in final) else "placeholders_from_caller_count"}
                               if count is not None else None),
               location=loc["summary"] or (None if (loc["details"].get("model_location_unverified") or _generic_home(out.get("location")))
                                           else out.get("location")),
               location_details=loc["details"])
    out.pop("vehicles", None)
    if len(svc_out) >= 2:
        out["required_service"] = "multiple"
    elif svc_out:
        out["required_service"] = svc_out[0]["service"]
    elif out.get("required_service") in ("ambulance", "police", "fire_brigade", "rescue", "multiple"):
        out["required_service"] = "unknown"
    validate_incident_claims(out, ct, final, svc_out, veh_out, hz)
    out["people_involved"], out["injuries"], trap = summarise_grounded(final)
    out["symptoms"] = summarise_symptoms(final)
    # entrapment bookkeeping must agree everywhere: a person with a verified entrapment statement has NO open
    # "trapped" claim, and a medical-unknown statement never changes it
    trapped_desc = {p["description"] for p in final if p.get("possibly_trapped")}
    out["unverified_claims"] = [u for u in out["unverified_claims"]
                                if not (u.get("claim") == "trapped" and u.get("scope") in trapped_desc)]
    for p in final:
        if p.get("possibly_trapped"):
            p["entrapment_status"] = "reported"
        if "unverified_claims" in p:
            p["unverified_claims"] = [u for u in p["unverified_claims"] if u.get("claim") != "trapped" or not p.get("possibly_trapped")]
            if not p["unverified_claims"]:
                p.pop("unverified_claims")
    # model free text is never trusted: the narrative is generated from the grounded facts only
    grounded = {c for p in final for cond in p["conditions"] for c in concepts_in(cond["condition"])}
    for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\s*Possible entrapment:[^.]*\.", "", out.get("additional_information") or "")):
        bad = {c for c, pol in concepts_in(sent).items() if c in CLAIM_CONCEPTS and pol == "present"} - grounded
        if bad and sent.strip():           # audit only: the sentence is not used, the claim is recorded as unsupported
            out["unverified_claims"].append({"scope": "additional_information", "claim": sent.strip(),
                                             "reason": f"mentions {', '.join(sorted(bad))} which no caller statement supports"})
        said_ev = {c for c, pol in concepts_in(sent).items() if c in ("collapsed", "fell") and pol == "present"} - grounded_events(final)
        if said_ev and sent.strip():
            out["unverified_claims"].append({"scope": "additional_information", "claim": sent.strip(),
                                             "reason": f"says the person {', '.join(sorted(said_ev))}, but the caller did not say so"
                                                       + (f" (caller said: {posture_summary(final)})" if posture_summary(final) else "")})
    out["model_additional_information"] = out.get("additional_information") or None
    out["caller_role"] = caller_role(ct)
    out["confirmed_by_answer"] = confirmed_facts(turns)
    out["additional_information"] = build_narrative(final, hz, loc, count, veh_out, out["caller_role"]) or None
    if notes:
        out["_merge_notes"] = notes
    return out

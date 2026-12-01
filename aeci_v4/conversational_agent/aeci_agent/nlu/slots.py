"""Rule-based slot extraction from one caller utterance.

Every extracted value keeps the exact words it came from (`evidence`) so the dashboard can show why a field was set.
Values are only set when the caller said something about them; absence of a cue never sets a value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import NUM_RE, clauses, find_cues, negated, normalize, parse_number

# ---------------------------------------------------------------- location
CITIES = ["bengaluru", "bangalore", "mumbai", "delhi", "new delhi", "chennai", "hyderabad", "kolkata", "pune",
          "ahmedabad", "jaipur", "lucknow", "mysuru", "mysore", "kochi", "noida", "gurgaon", "gurugram", "chandigarh",
          "indore", "bhopal", "nagpur", "surat", "coimbatore", "mangaluru", "mangalore", "visakhapatnam", "patna",
          "london", "new york", "toronto", "sydney", "singapore", "dubai", "calgary"]
STREET_WORDS = r"(?:street|st|road|rd|lane|ln|avenue|ave|cross|main|nagar|layout|colony|sector|block|phase|stage|" \
               r"marg|circle|highway|junction|apartments?|towers?|residency|enclave|park|market|station|mall|" \
               r"hospital|school|college|temple|church|mosque|bridge|flyover|bus stop|metro)"


_NOT_AREA = {"please", "send", "help", "hurry", "quickly", "quick", "fast", "come", "near", "and", "there", "here",
             "okay", "yes", "sir", "madam", "they", "someone", "somebody", "with", "from", "this", "that", "where",
             "which", "what", "going", "right", "just", "maybe", "also", "then", "they're", "there's", "behind",
             "opposite", "next", "beside", "inside", "outside", "into", "onto", "towards", "jaldi", "bhai"}


@dataclass
class LocationInfo:
    house_number: str | None = None
    street: str | None = None
    landmark: str | None = None
    area: str | None = None
    city: str | None = None
    place_type: str | None = None          # home, work, car, outside...
    fragments: list[str] = field(default_factory=list)

    def merge(self, other: "LocationInfo") -> "LocationInfo":
        for k in ("house_number", "street", "landmark", "area", "city", "place_type"):
            v = getattr(other, k)
            if v and not getattr(self, k):
                setattr(self, k, v)
        self.fragments += [f for f in other.fragments if f not in self.fragments]
        return self

    @property
    def completeness(self) -> str:
        """full: can be located (number/street/landmark + city or number + street); partial: something; none."""
        specific = bool(self.house_number or self.street or self.landmark or self.area)
        if specific and self.city and (self.house_number or self.street or self.landmark):
            return "full"
        if self.house_number and self.street:
            return "full"
        if specific or self.city or self.place_type:
            return "partial"
        return "none"

    def missing_part(self) -> str | None:
        if self.completeness == "full":
            return None
        if not self.city and (self.street or self.house_number or self.landmark or self.area):
            return "city"
        if self.city and not (self.street or self.house_number or self.landmark):
            return "street"
        if self.place_type and not (self.street or self.house_number or self.city):
            return "address"
        return "address"

    def text(self) -> str:
        parts = []
        if self.house_number:
            parts.append(f"House/No. {self.house_number}")
        for k in ("street", "landmark", "area", "city"):
            v = getattr(self, k)
            if v:
                parts.append(v if k != "landmark" else f"near {v}")
        if not parts and self.place_type:
            parts.append(f"caller's {self.place_type} (no address given)")
        return ", ".join(parts)

    def empty(self) -> bool:
        return self.completeness == "none"


def extract_location(text: str) -> LocationInfo:
    t = normalize(text)
    loc = LocationInfo()
    m = re.search(r"\b(?:house|flat|apartment|door|plot|building|unit)\s*(?:no\.?|number|num|#)?\s*([0-9]+[a-z]?(?:[/-][0-9a-z]+)?)", t)
    if m:
        loc.house_number = m.group(1)
        loc.fragments.append(m.group(0))
    m = re.search(rf"\b(?:no\.?|number|#)\s*([0-9]+[a-z]?)\b(?=[ ,]+[a-z]+\s*{STREET_WORDS})", t)
    if m and not loc.house_number:
        loc.house_number = m.group(1)
        loc.fragments.append(m.group(0))
    # 14 Nov 2026: chained street words ("first main ROAD" was cut to "first main") and an ordinal alone
    # ("3rd cross") count as a street; the area name right after the street is kept ("..., Anjanapura").
    m = re.search(rf"\b(\d+[a-z]?(?:st|nd|rd|th)?\s+)?((?:[a-z]+\s){{0,3}}?[a-z]+\s+{STREET_WORDS}"
                  rf"(?:\s+{STREET_WORDS})*)\b", t)
    if not m:
        m = re.search(rf"\b(\d+(?:st|nd|rd|th)\s+)({STREET_WORDS}(?:\s+{STREET_WORDS})*)\b", t)
    if m:
        after = re.match(r"[\s,]+([a-z]{4,}(?:\s+(?:\d+(?:st|nd|rd|th)?\s+)?(?:block|stage|phase|sector|layout|"
                         r"nagar|extension|colony))?)", t[m.end():])
        if after and after.group(1).split()[0] not in _NOT_AREA and not loc.area and \
                not any(re.fullmatch(c, after.group(1)) for c in CITIES):
            loc.area = " ".join(w if w[0].isdigit() else w.capitalize() for w in after.group(1).split())
            loc.fragments.append(after.group(1))
        cand = m.group(0).strip()
        cand = re.sub(r"^(?:i am |i'm |we are |we're |at |on |in |near |the |to |is |address is |it's |its )+", "",
                      cand)
        if not re.match(r"^(?:the )?(?:bus stop|metro|station|hospital|school|market|mall|park|temple|church)$",
                        cand):
            if " on " in cand:                  # "bus stand on hosur road" -> landmark + street
                before, cand = cand.split(" on ", 1)
                loc.landmark = loc.landmark or before.removeprefix("the ").strip()
            if re.search(r"\bnear\b", t[max(0, m.start() - 6):m.start() + 1]) and not loc.landmark:
                loc.landmark = cand
            else:
                num = re.match(r"^(\d+[a-z]?)\s+(.*)", cand)
                if num and not re.match(r"^\d+(st|nd|rd|th)\b", cand):
                    loc.house_number = loc.house_number or num.group(1)
                    cand = num.group(2)
                loc.street = cand
            loc.fragments.append(m.group(0).strip())
    m = re.search(r"\bnear (?:the )?([a-z0-9 ]{3,40}?)(?:[,.]|$| in | and )", t)
    if m and not loc.landmark and not (loc.street and m.group(1).strip() in loc.street):
        loc.landmark = m.group(1).strip()
        loc.fragments.append(m.group(0).strip(" ,."))
    for c in sorted(CITIES, key=len, reverse=True):
        if re.search(rf"\b{c}\b", t):
            loc.city = c.title()
            loc.fragments.append(c)
            break
    m = re.search(r"\b(?:area|locality|village|town)\s+(?:is\s+|called\s+)?([a-z]+(?: [a-z]+)?)", t)
    if m:
        loc.area = m.group(1)
    m = re.search(r"\b(?:at|in|from|to|inside|outside) (?:my|our|the) (home|house|flat|apartment|office|work|car|"
                  r"shop|school|hostel|room)\b|\bat home\b|\bto my (house|home|flat)\b", t)
    if m:
        loc.place_type = {"house": "home", "flat": "home", "apartment": "home", "work": "workplace",
                          "office": "workplace"}.get(m.group(1) or m.group(2) or "home", m.group(1) or "home")
        loc.fragments.append(m.group(0))
    return loc


# ---------------------------------------------------------------- people
def extract_people(text: str) -> tuple[int | None, str, str]:
    """Returns (count or None, qualifier, evidence). qualifier: exact | at_least | alone."""
    t = normalize(text)
    if re.search(r"\b(i am|i'm|i was) (all )?alone\b|\bjust me\b|\bonly me\b|\bnobody else\b|\bno one (else )?(is )?"
                 r"with me\b|\b(main )?(akela|akeli) (hoon|hu|hun)\b|\bsirf main\b", t):
        return 1, "alone", re.search(r"alone|just me|only me|nobody else|no one|akela|akeli|sirf main", t).group(0)
    m = re.search(rf"\b(?:me and|i and|i'm with|i am with|with) (?:my |our )?{NUM_RE} (kids|children|sons|daughters|"
                  rf"friends|sisters|brothers|people|others)\b", t)
    if m and parse_number(m.group(1)):
        return parse_number(m.group(1)) + 1, "exact", m.group(0)
    m = re.search(rf"\b(?:there (?:are|is|were)|we are|we're|it's|its) {NUM_RE} (?:of us|people|persons|"
                  rf"adults|kids|children|men|women)?", t)
    if m:
        n = parse_number(m.group(1))
        if n:
            return n, "exact", m.group(0)
    m = re.search(rf"\b{NUM_RE} (?:of us|people|persons|adults|kids|children|men|women|guys|injured|victims)\b", t)
    if m:
        n = parse_number(m.group(1))
        if n:
            return n, "exact", m.group(0)
    m = re.search(rf"\b(?:me and|i and|i'm with|i am with|with) (?:my |our )?{NUM_RE} (kids|children|sons|daughters|"
                  rf"friends|sisters|brothers|people|others)\b", t)
    if m:
        n = parse_number(m.group(1))
        if n:
            return n + 1, "exact", m.group(0)
    m = re.search(r"\b(me and my|my \w+ and i|i'm with my|i am with my|with my) (\w+)", t)
    if m:
        many = re.search(r"\b(kids|children|family|parents|friends|sisters|brothers)\b", m.group(0))
        return (3 if many else 2), ("at_least" if many else "exact"), m.group(0)
    return None, "", ""


# ---------------------------------------------------------------- injuries / medical
INJURY = {
    "injured": r"\b(injured|injury|injuries|hurt|wounded|bleeding|blood|broken (?:arm|leg|bone)|fracture|"
               r"ghayal|zakhmi|chot|khoon)\b",
    "unconscious": r"\b(unconscious|passed out|not responding|unresponsive|fainted|collapsed|not waking|behosh)\b",
    "not_breathing": r"\b(not breathing|can't breathe|cannot breathe|stopped breathing|choking|"
                     r"saans nahi|saans nahin)\b",
    "shot_stabbed": r"\b(shot|stabbed|gunshot wound|knife wound)\b",
    "burned": r"\b(burned|burnt|burns)\b",
}
NO_INJURY = r"\b(no one|nobody|none of us|no one is|nobody is|we are not|we're not|i am not|i'm not|not) " \
            r"(?:\w+ )?(hurt|injured|bleeding|wounded)\b|\beveryone is (fine|okay|ok)\b|\bno injur|" \
            r"\b(koi|kisi ko|kisiko)( bhi)? (ghayal|zakhmi|chot)( nahi| nahin| nai)\b|" \
            r"\b(ghayal|zakhmi|chot) (nahi|nahin|nai)\b|\bsab (theek|thik|safe) (hai|hain)\b"


def extract_injuries(text: str) -> tuple[bool | None, list[str]]:
    t = normalize(text)
    m = re.search(NO_INJURY, t)
    if m:
        return False, [m.group(0)]
    ev = []
    for name, pat in INJURY.items():
        for cl in clauses(t):
            mm = re.search(pat, cl)
            if mm and not negated(cl, mm.start(), keyword_span_end=mm.end()):
                ev.append(mm.group(0))
    return (True, ev) if ev else (None, [])


# ---------------------------------------------------------------- danger / threat
DANGER = {
    "threat_present": r"\b(he|she|they|someone|somebody|a man|a guy|the man|intruder|attacker)('s| is| are)? "
                      r"(still )?(here|inside|outside the door|in the house|coming|trying to (get|break) in|"
                      r"breaking in|following me|chasing me)\b|\b(ghus (?:gaya|gayi|gaye|aaya|aaye|raha))\b",
    "attack": r"\b(attacking|attacked|beating|hitting|hit me|hurting me|kill me|going to kill|threaten\w*|"
              r"punch\w*|kick\w*|strangl\w*|grabbed me|assault\w*|rape\w*|maar raha|maar rahe|maar rahi|"
              r"maar dega|maar denge|peet raha|peet rahe|pitai)\b",
    "weapon": r"\b(gun|guns|pistol|rifle|knife|knives|weapon|weapons|armed|machete|shooting|shots fired|"
              r"bandook|banduk|goli|chaku|chakku|chhura|katta|talwar)\b",
    "fear": r"\b(scared|terrified|afraid|frightened|help me|please help|save me|in danger|not safe|unsafe|"
            r"bachao|bachaao|madad karo|khatra|khatre mein|dar lag)\b",
    "fire_hazard": r"\b(fire|smoke|burning|flames|gas leak|smell gas|aag|dhuan|dhuaan|dhua)\b",
    "trapped": r"\b(trapped|stuck|can't get out|cannot get out|locked in|phas gaya|phas gaye|phasa|phans)\w*\b",
    "hiding": r"\b(hiding|hidden|locked (?:myself|ourselves) in)\b",
}
SAFE = r"\b(i am safe|i'm safe|we are safe|we're safe|i'm okay now|i am okay now|he left|she left|they left|" \
       r"he's gone|she's gone|they're gone|they have gone|no danger|not in danger)\b"


def extract_danger(text: str) -> tuple[bool | None, bool | None, list[str]]:
    """Returns (immediate_danger, threat_nearby, evidence)."""
    t = normalize(text)
    ev, danger, nearby = [], None, None
    for m in re.finditer(SAFE, t):
        ev.append(m.group(0))
        danger = False
        if re.search(r"left|gone", m.group(0)):
            nearby = False
    for name, neg_ok, mt in [(n, ng, mt) for n, mt, ng in find_cues(t, DANGER)]:
        if neg_ok:
            continue
        ev.append(mt)
        if name in ("threat_present", "attack", "weapon", "fear", "fire_hazard", "trapped", "hiding"):
            danger = True
        if name == "threat_present":
            nearby = True
    return danger, nearby, ev


# ---------------------------------------------------------------- incident type
TYPE_PATTERNS = {
    "gunfire": r"\b(gunshots?|gun shots?|shots fired|shooting|someone (?:is )?shooting|heard (?:a )?shots?|"
               r"firing)\b",
    "violence": r"\b(attack\w*|beating|hitting|hit me|assault\w*|fight\w*|stabbed|knife|threaten\w*|abus\w*|"
                r"kill\w*|kidnap\w*|rape\w*|violent|"
                # an armed person is a threat even before anything happens ("he has a gun")
                r"gun|guns|pistol|rifle|armed|weapon|weapons|machete|"
                r"maar raha|maar rahe|maar rahi|maar dega|maar denge|peet raha|peet rahe|pitai|bandook|banduk|"
                r"chaku|chakku|chhura|katta|talwar)\b",
    "break_in": r"\b(break(?:ing)? in|broke in|broken into|break into|breaking into|burglar\w*|intruder\w*|"
                r"robbery|robbed|robber|robbers|thief|thieves|stealing|"
                r"chor|choron|daaku|dakait|chori|ghus (?:gaya|gayi|gaye|aaya|aaye|raha|rahe))\b",
    "fire": r"\b(fire|smoke|burning|flames|on fire|aag|dhuan|dhuaan|dhua|jal raha|jal rahi|jal rahe)\b",
    "explosion": r"\b(explosion|exploded|blast|bomb)\b",
    "accident": r"\b(accident|crash\w*|collision|collided|hit by (?:a )?(?:car|bus|truck|bike|vehicle)|"
                r"run over|fell (?:down|off)|fallen|takkar|gir gaya|gir gayi|gir gaye)\b",
    "medical": r"\b(heart attack|chest pain|not breathing|can't breathe|unconscious|seizure|fainted|collapsed|"
               r"overdose|stroke|diabetic|pregnant|labou?r pain|bleeding heavily|allergic|behosh|"
               r"saans nahi|saans nahin|dil ka daura|seene mein dard|chest mein dard)\b",
    "gas_leak": r"\b(gas leak|smell gas|smell of gas|gas leak ho|cylinder leak|gas ki smell|gas ki badbu)\b",
}


def extract_types(text: str) -> dict[str, str]:
    """{type: matched words} for non-negated mentions."""
    out = {}
    for name, mt, neg in find_cues(text, TYPE_PATTERNS):
        if not neg and name not in out:
            out[name] = mt
    return out


def extract_caller_constraint(text: str) -> tuple[bool | None, str]:
    """Can the caller speak freely?  False when they say they cannot talk / someone is listening."""
    t = normalize(text)
    m = re.search(r"\b(can't talk|cannot talk|can't speak|cannot speak|can't say|he's listening|she's listening|"
                  r"they're listening|someone is listening|he is listening|he can hear me|not alone|"
                  r"he's right here|she's right here|i have to whisper|have to be quiet|baat nahi kar sakta|"
                  r"baat nahi kar sakti|bol nahi sakta|bol nahi sakti|dheere bol)\b", t)
    return (False, m.group(0)) if m else (None, "")


# ---------------------------------------------------------------- explicit request for a service
SERVICE_WORDS = {
    "police": r"police|polis|cops?|pulis",
    "ambulance": r"ambulance|ambulence|an ambulance|doctor|paramedics?",
    "fire_rescue": r"fire ?brigade|fire ?engine|fire ?truck|fire ?department|fire ?service|firemen|firefighters?|"
                   r"damkal",
}
_REQUEST_BEFORE = r"(?:send|need|call|get|want|bring|please|require|dispatch|we need|i need)"
_REQUEST_AFTER = r"(?:bhejo|bhej do|bhejiye|bulao|bula do|bulaiye|chahiye|please|now|jaldi)"


def extract_service_request(text: str) -> tuple[list[str], list[str]]:
    """Services the caller explicitly asks for ("send police", "ambulance chahiye", or just "police!").

    Returns (services, evidence). A negated request ("don't call the police", "police mat bulao") is ignored.
    This records what the caller ASKED for; it never dispatches anything.
    """
    t = normalize(text)
    out, ev = [], []
    for cl in clauses(t):
        # a leading yes/no answers the PREVIOUS question ("no, I need police"), it does not negate the request
        cl = re.sub(r"^(?:no(?! need)(?! one)|nope|nah|nahi|nahin|yes|yeah|yep|haan|han|ok|okay)\b[ ,]*", "", cl).strip()
        n_words = len(cl.split())
        for svc, words in SERVICE_WORDS.items():
            m = re.search(rf"\b(?:the |an? |some )?(?:{words})\b", cl)
            if not m or svc in out:
                continue
            asked = (re.search(rf"\b{_REQUEST_BEFORE}\b(?:\s+\w+){{0,3}}\s*$", cl[:m.start()])
                     or re.match(rf"^\s*(?:\w+\s+){{0,1}}{_REQUEST_AFTER}\b", cl[m.end():])
                     or n_words <= 2)          # a bare "police!" / "ambulance please"
            if asked and not negated(cl, m.start(), keyword_span_end=m.end()) and not re.search(
                    r"\b(?:don't|do not|dont|no need|not)\b", cl[:m.start()]):
                out.append(svc)
                ev.append(cl.strip())
    return out, ev

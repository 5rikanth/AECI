"""Transparent phrase features (English + Hinglish + some Devanagari) used BOTH to fit the scores (tools/fit_scores.py)
and live (scores.py), so training and serving compute exactly the same thing.

Every feature is a yes/no fact about the conversation. Their weights are fitted by logistic regression; nothing here
decides anything by itself.
"""
from __future__ import annotations

import re

W = r"\b"


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.I)


# ----------------------------------------------------------------------------------------------- phrase groups
INCIDENT = _rx(
    r"\bfire\b", r"\bon fire\b", r"\bsmoke\b", r"\bburn(?:ing|t|ed)?\b", r"\bexplo(?:sion|ded)\b", r"\bblast\b",
    r"\baccident\b", r"\bcrash(?:ed)?\b", r"\b(?:car|truck|bus|bike|vehicle) hit\b", r"\bhit (?:a|by|me|him|her)\b",
    r"\bcollapsed\b", r"\bnot (?:responding|breathing|moving)\b", r"\bunconscious\b", r"\bbleeding\b", r"\bblood\b",
    r"\bfell\b", r"\bcan'?t (?:move|breathe)\b", r"\bchest pain\b", r"\bheart attack\b", r"\bstroke\b", r"\bseizure\b",
    r"\boverdose\b", r"\bpoison", r"\bbeat(?:ing|en)? me\b", r"\bhitting me\b", r"\bhurting me\b", r"\battack(?:ed|ing)?\b",
    r"\bstabb", r"\bshot\b", r"\bshooting\b", r"\bgun\b", r"\bknife\b", r"\barmed\b", r"\bbreak(?:ing)? in(?:to)?\b",
    r"\bbroke in(?:to)?\b", r"\bbroken into\b", r"\bburglar", r"\bintruder", r"\brobb(?:er|ery|ed)\b", r"\bkidnap",
    r"\btrapped\b", r"\bstuck\b", r"\bdrowning\b", r"\bflood", r"\blandslide\b", r"\bearthquake\b", r"\bgas leak\b",
    r"\bmissing\b", r"\bfollow(?:ing|ed)? me\b", r"\bthreaten", r"\bfight\b", r"\binjur", r"\bhurt\b",
    r"\baag\b", r"\bdhuan?\b", r"\bchot\b", r"\bkhoon\b", r"\bbehosh\b", r"\bphans", r"\bmaar(?:\s|-)?(?:raha|rahi|pit)",
    r"\bchori\b", r"\bdhamki\b", r"\bgir (?:gaya|gayi|gaye)\b", r"\bsaans\b", r"\btabiyat\b", r"\blapata\b",
    r"\bpata nahi chal raha\b", r"\bbachao\b", "आग", "धुआँ", "धुआ", "चोट", "खून", "फँस", "फंस", "डर", "बेहोश",
    "accident हो", "chest pain")
HELP = _rx(r"\bhelp\b", r"\bplease (?:come|send|hurry)\b", r"\bsend (?:someone|help|an? ambulance|police|the police)\b",
           r"\bneed (?:an? )?(?:ambulance|police|fire)\b", r"\bcall (?:an? )?ambulance\b", r"\bbachao\b", r"\bmadad\b",
           r"\bbhejo\b", r"\bhelp chahiye\b")
SEVERE = _rx(r"\bbleeding\b", r"\bblood\b", r"\bunconscious\b", r"\bnot (?:responding|breathing)\b", r"\bbarely\b",
             r"\bgun\b", r"\bknife\b", r"\barmed\b", r"\bstabb", r"\bshot\b", r"\btrapped\b", r"\binside\b.*\bfire\b",
             r"\bfire\b.*\binside\b", r"\bchest pain\b", r"\bcan'?t breathe\b", r"\bbehosh\b", r"\bkhoon\b")
URGENT = _rx(r"\bhurry\b", r"\bquick(?:ly)?\b", r"\bright away\b", r"\bright now\b", r"\bimmediately\b", r"\bas soon as\b",
             r"\bno time\b", r"\bjaldi\b", r"\bfast\b", r"\bplease be quick\b", r"\bnow!?$")
ADDRESS = _rx(r"\b\d{1,4}\s+\w+\s+(?:road|street|st|lane|avenue|nagar|main|cross)\b", r"\bhouse (?:number|no\.?)\b",
              r"\bapartments?\b", r"\bflat\b", r"\bgate\b", r"\bblock\b", r"\bfloor\b", r"\bnear the\b", r"\bopposite\b")
ORDINARY = _rx(r"\border\b", r"\bbook(?:ing)?\b", r"\breserv", r"\btable for\b", r"\bpizza\b", r"\btacos?\b", r"\bdeliver",
               r"\bappointment\b", r"\bschedule\b", r"\btickets?\b", r"\bpickup\b", r"\bquote\b", r"\brepair\b",
               r"\bservice (?:visit|pickup)\b", r"\bcourse\b", r"\bclass\b", r"\bhaircut\b", r"\bmilk\b", r"\bbread\b",
               r"\bgroceries\b", r"\bplan\b", r"\bsubscription\b", r"\bcab\b", r"\btaxi\b", r"\brent\b", r"\bflowers?\b",
               r"\borchid\b", r"\bmenu\b", r"\bcoke\b", r"\bdessert\b", r"\blocksmith\b", r"\bmovers?\b", r"\bmoving\b")
APOLOGY = _rx(r"\bwrong number\b", r"\bsorry\b", r"\bmistake\b", r"\bdidn'?t mean\b", r"\bmy (?:phone|bag|pocket)\b",
              r"\bin my (?:bag|pocket)\b", r"\bdid i call\b", r"\bdialled\b", r"\bdialed\b", r"\bby accident\b",
              r"\btrying to (?:reach|call)\b", r"\bgave me this number\b")
PRANK = _rx(r"\bdared\b", r"\bjoke\b", r"\bjoking\b", r"\bprank\b", r"\btesting\b", r"\bhaha\b", r"\bhehe\b",
            r"\bis this working\b", r"\bjust checking\b", r"\bfor fun\b", r"\bbored\b", r"\bkidding\b")
INFO = _rx(r"\bhow do i\b", r"\bwhat(?:'s| is) the number\b", r"\bwhich number\b", r"\bwho (?:do|should) i call\b",
           r"\bare (?:the )?\w+ open\b", r"\binformation\b", r"\bjust (?:wanted|need) (?:a|the) number\b",
           r"\bwanted to know\b", r"\bcan you tell me\b", r"\bweather\b", r"\bopening hours\b", r"\bwho you know do i call\b")
DENIAL = _rx(r"\bi'?m (?:fine|okay|ok|safe|alright|all right)\b", r"\bnothing(?:'s| is)? (?:wrong|happened)\b",
             r"\beverything(?:'s| is)? (?:fine|okay|ok)\b", r"\ball good\b", r"\bno,? (?:no,? )?nothing\b",
             r"\bnot an emergency\b", r"\bno emergency\b", r"\bjust noise\b")
CANT_TALK = _rx(r"\bcan'?t (?:talk|speak) (?:freely|now|right now)?\b", r"\bnot alone\b", r"\bhe'?s (?:here|watching|listening|next to me)\b",
                r"\bsomeone is listening\b", r"\bi can'?t say\b", r"\bhe'?ll hear\b", r"\bhiding\b", r"\bwhisper",
                r"\bbol nahi sakti?\b", r"\bchhup")
RELATIVE = _rx(r"\bhi (?:grandma|grandpa|mom|mum|mummy|dad|papa|auntie|aunty|uncle|sis|bro)\b", r"\bpick me up\b",
               r"\bcome and get me\b", r"\bcome (?:to|and) pick\b")
CORRECTION = _rx(r"emergency services", r"emergency number", r"\bcan'?t help with that\b", r"\bnot a (?:\w+ )?(?:company|shop|store)\b",
                 r"\byou'?ve (?:called|reached)\b", r"\bthis is (?:911|112|999)\b")
NOT_UNDERSTANDING = _rx(r"\bnot understanding\b", r"\byou'?re not (?:listening|hearing)\b", r"\blisten to me\b")
DANGER_PROBE = _rx(r"\bdanger\b", r"\bhurt\b", r"\btrouble\b", r"\bmaking you\b", r"\bsomeone (?:with|next to|there)\b",
                   r"\bsomebody (?:with|next to|there)\b", r"\bin the room\b", r"\blistening\b", r"\barmed\b",
                   r"\binjured\b", r"\bis there an emergency\b", r"\bneed help\b", r"\bdo you need\b", r"\bwrong\b",
                   r"\bthe reason you can'?t\b", r"\bboyfriend\b", r"\bhusband\b", r"\bis he\b", r"\bis she\b")
SAFE_PROBE = _rx(r"\bare you (?:safe|okay|ok|alright|all right)\b", r"\bis everything (?:okay|ok|alright)\b")
YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|ya|haan|ha|mhm+|mm-?hm+|uh-?huh|exactly|right|correct|that's right|that one)\b", re.I)
NO = re.compile(r"^\W*(?:no|nope|nah|nahi|not really)\b", re.I)
HEDGE = _rx(r"\bmight\b", r"\bmaybe\b", r"\bi think\b", r"\bnot sure\b", r"\bprobably\b", r"\bshayad\b", r"\blagta hai\b",
            r"\bpossibly\b", r"\bseems?\b")
NEGATED_INJURY = _rx(r"\bno one (?:is )?(?:hurt|injured)\b", r"\bnobody(?:'s| is)? (?:hurt|injured)\b",
                     r"\bkoi injured nahi\b", r"\bkisi ko (?:chot|injury) nahi\b", r"\bnot hurt\b", r"\bnot injured\b")


def parse_dialogue(text: str) -> list[tuple[str, str]]:
    """'Dispatcher: ...\\nCaller: ...' -> [(speaker, text)]. A plain string is one caller turn."""
    turns = []
    for line in str(text).splitlines():
        m = re.match(r"\s*(dispatcher|caller|agent|operator)\s*:\s*(.*)", line, re.I)
        if m:
            sp = "caller" if m.group(1).lower() == "caller" else "dispatcher"
            turns.append((sp, m.group(2).strip()))
        elif line.strip():
            turns.append(("caller", line.strip()))
    return turns


def _has(rx, s):
    return bool(rx.search(s or ""))


CREDIBILITY_FEATURES = (
    "incident", "help_request", "severe", "urgent_words", "address_given", "ordinary_request", "apology_wrong_number",
    "prank_or_test", "info_question", "denial_fine", "cant_talk", "relative_pretext", "probe_concerning_answer",
    "probe_evaded", "reassert_after_correction", "retract_after_incident", "very_short_call")


def credibility_features(turns: list[tuple[str, str]]) -> dict[str, int]:
    caller = [t for s, t in turns if s == "caller"]
    allc = " ".join(caller)
    f = {k: 0 for k in CREDIBILITY_FEATURES}
    f["incident"] = int(_has(INCIDENT, allc) and not (_has(NEGATED_INJURY, allc) and not _has(INCIDENT, _strip(NEGATED_INJURY, allc))))
    f["help_request"] = int(_has(HELP, allc))
    f["severe"] = int(_has(SEVERE, allc))
    f["urgent_words"] = int(_has(URGENT, allc))
    f["address_given"] = int(_has(ADDRESS, allc))
    f["ordinary_request"] = int(_has(ORDINARY, allc))
    f["apology_wrong_number"] = int(_has(APOLOGY, allc))
    f["prank_or_test"] = int(_has(PRANK, allc))
    f["info_question"] = int(_has(INFO, allc))
    f["denial_fine"] = int(_has(DENIAL, allc))
    f["cant_talk"] = int(_has(CANT_TALK, allc))
    f["relative_pretext"] = int(_has(RELATIVE, allc))
    f["very_short_call"] = int(len(allc.split()) <= 6)
    seen_incident = False
    corrected = False
    for i, (sp, tx) in enumerate(turns):
        if sp == "caller":
            if seen_incident and (_has(DENIAL, tx) or _has(APOLOGY, tx)) and not _has(INCIDENT, tx):
                f["retract_after_incident"] = 1
            if _has(INCIDENT, tx):
                seen_incident = True
            if corrected and (_has(ORDINARY, tx) or _has(NOT_UNDERSTANDING, tx) or YES.search(tx)) and not _has(APOLOGY, tx):
                f["reassert_after_correction"] = 1
            continue
        if _has(CORRECTION, tx) and i > 0:
            corrected = True
        nxt = next((t for s, t in turns[i + 1:i + 2] if s == "caller"), None)
        if nxt is None or not tx.rstrip().endswith("?"):
            continue
        danger, safe = _has(DANGER_PROBE, tx), _has(SAFE_PROBE, tx)
        if not (danger or safe):
            continue
        if (danger and not safe and YES.search(nxt)) or (safe and NO.search(nxt) and not _has(DENIAL, nxt)):
            f["probe_concerning_answer"] = 1
        elif not YES.search(nxt) and not NO.search(nxt) and not _has(DENIAL, nxt) and not _has(INCIDENT, nxt) \
                and not _has(APOLOGY, nxt) and not _has(PRANK, nxt):
            f["probe_evaded"] = 1
    return f


def _strip(rx, s):
    return rx.sub(" ", s or "")


# --------------------------------------------------------------------------------------------- urgency features
U = {
    "fire": _rx(r"\bfire\b", r"\baag\b", "आग", r"\bflames?\b", r"\bburning\b"),
    "smoke": _rx(r"\bsmoke\b", r"\bdhuan?\b", "धुआँ", "धुआ"),
    "explosion_gas": _rx(r"\bexplo", r"\bblast\b", r"\bgas (?:leak|cylinder)\b", r"\bcylinder\b"),
    "trapped": _rx(r"\btrapped\b", r"\bstuck\b", r"\bphans", "फँस", "फंस", r"\binside\b.*\b(?:fire|building)\b",
                   r"\bandar phansa\b", r"\bpinned\b", r"\bunder (?:the )?debris\b"),
    "injury": _rx(r"\binjur", r"\bhurt\b", r"\bchot\b", "चोट", r"\bwound", r"\bburn(?:ed|t)? hua\b", r"\bburns?\b"),
    "bleeding": _rx(r"\bbleed", r"\bblood\b", r"\bkhoon\b", "खून"),
    "unconscious": _rx(r"\bunconscious\b", r"\bnot (?:responding|breathing)\b", r"\brespond nahi\b", r"\bbehosh\b", "बेहोश",
                       r"\bcollapsed\b"),
    "breathing_chest": _rx(r"\bbreath", r"\bsaans\b", r"\bchest pain\b", r"\bheart attack\b", r"\bstroke\b"),
    "severe_words": _rx(r"\bsevere\b", r"\bbahut\b", r"\bheavy\b", r"\bcritical\b", r"\bserious(?:ly)?\b", r"\bbadly\b"),
    "multiple_people": _rx(r"\bdo log\b", r"\bteen log\b", r"\bseveral\b", r"\bmany\b", r"\bpeople\b", r"\bhum\b",
                           r"\bwe are\b", r"\bfamily\b", r"\bkai log\b", r"\blog\b"),
    "child_or_elderly": _rx(r"\bchild\b", r"\bkid\b", r"\bbaby\b", r"\bbachch", r"\bbeti\b", r"\bbeta\b", r"\bbhai\b",
                            r"\bdaughter\b", r"\bson\b", r"\bold (?:man|woman|lady)\b", r"\bgrand", r"\bdadi\b", r"\bnani\b"),
    "weapon": _rx(r"\bgun\b", r"\bknife\b", r"\barmed\b", r"\bweapon\b", r"\bchaku\b", r"\bpistol\b"),
    "threat_or_violence": _rx(r"\bthreat", r"\bdhamki\b", r"\bfight\b", r"\battack", r"\bbeat", r"\bmaar", r"\bviolence\b",
                              r"\bhitting\b", r"\bbreak(?:ing)? in", r"\bintruder\b", r"\brobb"),
    "following_fear": _rx(r"\bfollow", r"\bdar lag\b", "डर", r"\bscared\b", r"\bafraid\b", r"\bstalk"),
    "accident": _rx(r"\baccident\b", r"\bcrash", r"\bcollision\b", r"\b(?:car|truck|bus|bike) hit\b"),
    "missing": _rx(r"\bmissing\b", r"\blapata\b", r"\bpata nahi chal\b", r"\bghar nahi aay", r"\bnot come home\b"),
    "disaster_water": _rx(r"\bflood", r"\blandslide\b", r"\bearthquake\b", r"\bheavy rain\b", r"\bpaani\b.*\bbadh",
                          r"\bwater (?:is )?rising\b", r"\bcyclone\b"),
    "medical_illness": _rx(r"\bfever\b", r"\bstomach\b", r"\btabiyat\b", r"\bpain\b", r"\bvomit", r"\bsick\b", r"\bill\b"),
    "urgency_words": URGENT,
    "no_injury_stated": NEGATED_INJURY,
    "hedged": HEDGE,
}
URGENCY_FEATURES = tuple(U)


def urgency_features(turns: list[tuple[str, str]]) -> dict[str, int]:
    allc = " ".join(t for s, t in turns if s == "caller")
    clean = _strip(NEGATED_INJURY, allc)                # "nobody is injured" must not fire the injury feature
    f = {k: int(_has(rx, clean if k in ("injury", "bleeding", "unconscious") else allc)) for k, rx in U.items()}
    return f

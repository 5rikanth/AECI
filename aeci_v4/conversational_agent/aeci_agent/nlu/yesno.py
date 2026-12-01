"""Interpret a caller's reply to a yes/no question, in context.

Returns an AnswerReading: value in {"yes", "no", "unsure", "unclear"}, plus whether the reply carried extra content
beyond the yes/no (so the slot extractor should also look at it). Short, noisy ASR answers are common, so the
lexicon covers informal forms ("yeah", "yep", "mm-hm", "nope", "nah") and negated statements that answer the question
("I'm not hurt" -> no to "Is anyone injured?").
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import normalize

YES = [r"yes", r"yeah", r"yea", r"yep", r"yup", r"ya", r"aye", r"sure", r"correct", r"right", r"that's right",
       r"that is right", r"exactly", r"affirmative", r"of course", r"definitely", r"absolutely", r"uh[- ]?huh",
       r"mm[- ]?hm+", r"mhm", r"ok(?:ay)?", r"true", r"i am", r"i'm", r"i do", r"it is", r"there is", r"there are",
       r"he is", r"she is", r"they are", r"we are", r"i can", r"please", r"yes please", r"i think so", r"probably",
       # Hinglish
       r"haan", r"haa+n?", r"han", r"haanji", r"haan ji", r"ji haan", r"ji", r"ha ji", r"theek hai", r"thik hai",
       r"bilkul", r"sahi", r"sahi hai", r"hai na"]
NO = [r"no", r"nope", r"nah", r"not really", r"negative", r"never", r"no no", r"not at all", r"i'm not", r"i am not",
      r"i don't think so", r"i do not think so", r"there isn't", r"there is not", r"there aren't", r"he isn't",
      r"she isn't", r"they aren't", r"it isn't", r"it's not", r"nobody", r"no one", r"none", r"i can't", r"i cannot",
      r"don't", r"do not", r"not now", r"wrong",
      # Hinglish
      r"nahi", r"nahin", r"nai", r"na", r"ji nahi", r"ji nahin", r"bilkul nahi", r"nahi hai", r"koi nahi",
      r"kuch nahi", r"mat"]
UNSURE = [r"i don't know", r"i do not know", r"don't know", r"not sure", r"i'm not sure", r"maybe", r"no idea",
          r"i can't tell", r"hard to say", r"perhaps", r"dunno",
          # Hinglish
          r"pata nahi", r"pata nahin", r"mujhe pata nahi", r"mujhe nahi pata", r"maloom nahi", r"malum nahi",
          r"shayad", r"ho sakta hai"]
WEAK_YES = {"i think so", "probably", "ok", "okay", "please", "ji", "hai na"}
STATEMENT_YES = {"i am", "i'm", "i do", "it is", "there is", "there are", "he is", "she is", "they are", "we are",
                 "i can", "ok(?:ay)?", "right", "true", "please", "sure"}


@dataclass
class AnswerReading:
    value: str            # yes | no | unsure | unclear
    confidence: float
    has_content: bool     # reply contains more than the yes/no token(s)
    matched: str = ""


def _starts_with(t: str, pats: list[str]) -> str | None:
    for p in sorted(pats, key=len, reverse=True):
        if re.match(rf"^(?:well |um |uh |oh |er |so )*{p}\b", t):
            return p
    return None


def read_yes_no(text: str) -> AnswerReading:
    t = normalize(text)
    t = re.sub(r"[^a-z0-9' -]", " ", t).strip()
    t = re.sub(r"\s+", " ", t)
    # 14 Nov 2026: callers echo the prompt ("Yes or no is fine. No. No.") - the echo is not an answer
    t = re.sub(r"\b(a )?yes or (a )?no( is (fine|enough|okay|ok))?\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return AnswerReading("unclear", 0.0, False)
    n_words = len(t.split())
    u = _starts_with(t, UNSURE) or (re.search(r"\b(i don't know|not sure|no idea|pata nahi|pata nahin|nahi pata|"
                                              r"maloom nahi|malum nahi)\b", t) and n_words <= 6 and "no idea")
    if u:
        return AnswerReading("unsure", 0.8, n_words > 4, str(u))
    # NO is checked before YES so "i'm not" is not read as "i'm"
    m = _starts_with(t, NO)
    if m:
        return AnswerReading("no", 0.9, n_words > len(m.split()) + 1, m)
    m = _starts_with(t, YES)
    if m:
        if m in STATEMENT_YES and n_words > len(m.split()) and not re.match(r"^(i am|i'm|i do|i can|it is|there is|there are|he is|she is|they are|we are)( still| really)?$", t):
            # "I'm scared", "there is a fire": a statement, not an answer -> let the slot extractor read the content
            return AnswerReading("unclear", 0.0, True, m)
        conf = 0.6 if m in WEAK_YES else 0.9
        # "yes ... not" inside a short reply is ambiguous ("yes I'm not hurt") -> trust explicit negation later
        return AnswerReading("yes", conf, n_words > len(m.split()) + 1, m)
    # yes/no appearing later in a short reply: "i think yes", "uh I guess no"
    if n_words <= 5:
        if re.search(r"\b(no|nope|nah|not|nahi|nahin|nai)\b", t):
            return AnswerReading("no", 0.6, False, "late-no")
        if re.search(r"\b(yes|yeah|yep|sure|haan|han|haanji)\b", t):
            return AnswerReading("yes", 0.6, False, "late-yes")
    return AnswerReading("unclear", 0.0, True)

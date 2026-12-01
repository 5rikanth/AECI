"""Text normalisation and small helpers shared by the NLU modules."""
from __future__ import annotations

import re

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "twenty": 20,
    "a couple of": 2, "a couple": 2, "couple of": 2, "both of": 2, "a few": 3, "several": 3,
}
NEGATORS = r"(?:not|no|never|nobody|no one|none|n't|nothing|neither|without|nahi|nahin|nai|mat)"
# Hindi / Hinglish negation comes AFTER the word it negates ("koi ghayal nahi hai" = nobody is injured)
POST_NEGATORS = r"(?:nahi|nahin|nai|mat)"

# Devanagari keywords the Hinglish ASR (Qwen3) writes in Hindi script -> the romanised form the NLU patterns use.
# Only used inside the NLU; the transcript shown to the operator is never changed.
DEVANAGARI = {
    "नहीं": "nahi", "नही": "nahi", "हाँ": "haan", "हां": "haan", "हा": "haan", "जी": "ji", "ठीक": "theek",
    "आग": "aag", "धुआं": "dhuan", "धुआँ": "dhuan", "जल": "jal", "चोर": "chor", "डाकू": "daaku", "घुस": "ghus",
    "घायल": "ghayal", "चोट": "chot", "खून": "khoon", "बेहोश": "behosh", "सांस": "saans", "साँस": "saans",
    "बचाओ": "bachao", "मदद": "madad", "ख़तरा": "khatra", "खतरा": "khatra", "मार": "maar", "पीट": "peet",
    "बंदूक": "bandook", "गोली": "goli", "चाकू": "chaku", "छुरा": "chhura", "पुलिस": "police",
    "एम्बुलेंस": "ambulance", "एंबुलेंस": "ambulance", "दमकल": "damkal", "अकेला": "akela", "अकेली": "akeli",
    "कोई": "koi", "किसी": "kisi", "को": "ko", "है": "hai", "हैं": "hain", "गया": "gaya", "गई": "gayi",
    "गयी": "gayi", "लगी": "lagi", "लग": "lag", "भेजो": "bhejo", "बुलाओ": "bulao", "चाहिए": "chahiye",
    "पता": "pata", "शायद": "shayad", "मैं": "main", "हूँ": "hoon", "हूं": "hoon", "दुर्घटना": "accident",
    "टक्कर": "takkar", "गैस": "gas", "रिसाव": "leak", "भी": "bhi", "का": "ka", "की": "ki", "के": "ke",
}
_DEV_WORD = re.compile(r"[\u0900-\u097F]+")      # one Devanagari word (letters + vowel signs); whole words only
# "nobody's injured" -> "nobody is injured" (only pronouns where 's always means "is")
_IS_CONTRACTION = re.compile(r"\b(nobody|no one|noone|everyone|everybody|someone|somebody|nothing|everything|"
                             r"anyone|anybody)'s\b")


def normalize(text: str) -> str:
    t = (text or "").lower()
    t = t.replace("’", "'").replace("‘", "'").replace("।", ".")
    if re.search(r"[\u0900-\u097F]", t):
        t = _DEV_WORD.sub(lambda m: f" {DEVANAGARI.get(m.group(0), m.group(0))} ", t)
    t = _IS_CONTRACTION.sub(r"\1 is", t)
    t = re.sub(r"\b(can not)\b", "cannot", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", normalize(text))


def parse_number(token: str) -> int | None:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token)


NUM_RE = r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty" \
         r"|a couple of|a couple|couple of|both of|a few|several)"


def clauses(text: str) -> list[str]:
    """Split into clauses so a negation in one clause does not flip another."""
    return [c.strip() for c in re.split(r"[.!?;]|,\s*(?:but|and|so)\s+|\bbut\b", normalize(text)) if c.strip()]


def negated(clause: str, keyword_span_start: int, window: int = 4, keyword_span_end: int | None = None) -> bool:
    """True if a negator occurs within `window` words before the keyword in this clause, or a Hindi negator
    ("nahi", "mat") within 3 words after it."""
    before = clause[:keyword_span_start]
    toks = re.findall(r"[a-z']+", before)[-window:]
    joined = " ".join(toks)
    if re.search(rf"\b{NEGATORS}\b|n't\b", joined):
        return True
    if keyword_span_end is not None:
        after = " ".join(re.findall(r"[a-z']+", clause[keyword_span_end:])[:3])
        return bool(re.search(rf"\b{POST_NEGATORS}\b", after))
    return False


def find_cues(text: str, patterns: dict[str, str], respect_negation: bool = True) -> list[tuple[str, str, bool]]:
    """Find regex cue patterns; returns (cue_name, matched_text, negated) per match (first per cue per clause)."""
    out = []
    for cl in clauses(text):
        for name, pat in patterns.items():
            m = re.search(pat, cl)
            if m:
                neg = negated(cl, m.start(), keyword_span_end=m.end()) if respect_negation else False
                out.append((name, m.group(0), neg))
    return out

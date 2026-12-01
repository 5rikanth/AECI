"""
self_state_agent.py - did the CALLER say that THEY cannot get out? (language-model judgement, quote-verified)

Why: incident_facts.self_trapped_evidence() is a set of phrasing rules. It is exact but only knows the wordings written into it.
This module asks the already-loaded Qwen2.5 model (the same one the extractor uses, no second model in VRAM) the same question in
plain language, so unseen wordings and mixed Hindi/English phrasings are also understood.

Safety (the model is never trusted on its own):
  * The model must return the caller's EXACT words. If the quote is not a verbatim substring of that caller turn, the answer is
    thrown away. A made-up quote can never become a fact.
  * The quote is then used exactly like a rule hit: it becomes `possibly_trapped` on the caller, tagged origin = "model_judgement",
    so the audit trail shows it came from the model (and the dispatcher UI can say so).
  * Rules still run first; the model is asked only for caller turns the rules did not already settle.
  * A clearly negated quote ("I am not stuck") is rejected even if the model said yes.
  * Any failure (no model, bad JSON, exception) returns "no judgement"; the call carries on exactly as before.
  * Decision support only: it never sets severity or dispatches anything. The human dispatcher decides.
"""
import json
import re

MAX_QUOTE_CHARS = 160
MIN_WORDS = 3

SYSTEM = (
    "You read ONE sentence spoken by a person calling an emergency line. It may be English, Hindi (Devanagari), or Hinglish "
    "(Hindi in Latin letters), and speech recognition may have made small mistakes.\n"
    "Question: does the CALLER say that THEY THEMSELVES cannot get out, are trapped, stuck, locked in, or cannot leave the place "
    "where they are?\n"
    "Answer \"yes\" only if the caller says it about themselves (I / we / main / hum / मैं / हम). "
    "Answer \"no\" if it is about another person, if the caller says they are free or already out, if they deny being trapped, "
    "or if it is not mentioned. Answer \"unclear\" if you cannot tell.\n"
    "Reply with JSON only: {\"caller_cannot_leave\": \"yes\" | \"no\" | \"unclear\", \"quote\": \"<the caller's exact words that say it, "
    "copied unchanged from the sentence, or empty>\"}\n"
    "Examples:\n"
    "Sentence: Ghar mein aag hai aur main bahar nahi nikal pa raha -> {\"caller_cannot_leave\": \"yes\", \"quote\": \"main bahar nahi nikal pa raha\"}\n"
    "Sentence: The door is jammed and I am inside the bathroom -> {\"caller_cannot_leave\": \"yes\", \"quote\": \"I am inside the bathroom\"}\n"
    "Sentence: मेरे पापा अंदर फंसे हैं -> {\"caller_cannot_leave\": \"no\", \"quote\": \"\"}\n"
    "Sentence: There is a fire but I got out and I am safe -> {\"caller_cannot_leave\": \"no\", \"quote\": \"\"}\n"
    "Sentence: I am not stuck, I am standing outside -> {\"caller_cannot_leave\": \"no\", \"quote\": \"\"}\n"
    "Sentence: Please send someone quickly -> {\"caller_cannot_leave\": \"unclear\", \"quote\": \"\"}"
)


def _norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _parse(raw):
    if not isinstance(raw, str):
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    return d if isinstance(d, dict) else None


def _verbatim(quote, text):
    """The model's quote must be the caller's own words: a substring of the turn (whitespace / case ignored)."""
    q = _norm(quote)
    return bool(q) and len(q) <= MAX_QUOTE_CHARS and q in _norm(text)


def _quote_negated(quote, text):
    """Reject a 'yes' whose own words deny entrapment ('I am not stuck')."""
    import incident_facts as IF
    for src in (quote, text):
        for m in IF._ST_RX.finditer(src or ""):
            pred = m.group(1)
            if re.match(IF._ST_CANT, pred, re.I):
                continue
            if IF._ST_NEG_BEFORE.search(src[:m.start()]) or IF._ST_NEG_AFTER.search(src[m.end():]):
                return True
    return False


# Deterministic gate on the model's answer. The 1.5B model said "yes" for 17 of 30 sentences it should ignore (measured with
# tools/eval_self_state.py): other people stuck, caller already out, unrelated danger. So a "yes" is kept only if the quote ITSELF
# (a) names the caller (I / we / main / hum / mujhe ...), (b) names nobody else, (c) says nothing about being already out or
# standing outside, and (d) contains a stuck / cannot-leave word. Everything else is thrown away.
_PRED = re.compile(r"stuck|trapp|locked|can'?t (?:get|go|leave|come|open|move)|cannot|unable|nahi nikal|nahin nikal|nahi ja|nahi aa|"
                   r"raasta nahi|rasta nahi|phas|atk|band|andar|inside|bahar nahi|\u092b\u0902\u0938|\u0905\u091f\u0915|\u092c\u0902\u0926|\u0905\u0902\u0926\u0930|"
                   r"\u0928\u0939\u0940\u0902 \u0928\u093f\u0915\u0932", re.I)
_OUT = re.compile(r"(?:bahar|outside|out of|\u092c\u093e\u0939\u0930)[^,.]{0,20}(?:aa gaya|aa gayi|nikal gaya|nikal gayi|hoon|hun|hu|hi hoon|\u0939\u0942\u0901|\u0939\u0942\u0902)|"
                  r"got out|am out|already out|nikal gaya|nikal gayi|standing|khada|khadi|\u0916\u0921\u093c\u093e|\u0928\u093f\u0915\u0932 \u0917\u092f\u093e", re.I)

_FIRST_EXTRA = re.compile(r"(?<![\w\u0900-\u097F])(?:hamare|humare|hamari|humari|hamein|humein|\u0939\u092e\u093e\u0930\u0947)(?![\w\u0900-\u097F])", re.I)


def _quote_is_about_caller(quote):
    import incident_facts as IF
    q = quote or ""
    return bool(IF._ST_FIRST.search(q) or _FIRST_EXTRA.search(q)) and not IF._ST_OTHERS.search(q) and bool(_PRED.search(q)) and not _OUT.search(q)


def judge_turn(model, text):
    """-> {"answer": "yes"|"no"|"unclear"|"error", "quote": str|None, "raw": str|None}. Never raises."""
    try:
        raw = model.generate_chat([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": f"Sentence: {text.strip()}"}], max_new_tokens=80)
    except Exception as e:  # noqa: BLE001
        return {"answer": "error", "quote": None, "raw": None, "error": str(e)}
    d = _parse(raw)
    if not d:
        return {"answer": "error", "quote": None, "raw": raw, "error": "unparseable"}
    ans = str(d.get("caller_cannot_leave", "")).strip().lower()
    quote = str(d.get("quote") or "").strip()
    if ans != "yes":
        return {"answer": "no" if ans == "no" else "unclear", "quote": None, "raw": raw}
    if not _verbatim(quote, text):
        return {"answer": "unclear", "quote": None, "raw": raw, "error": "quote_not_verbatim"}
    if _quote_negated(quote, text):
        return {"answer": "no", "quote": None, "raw": raw, "error": "negated"}
    if not _quote_is_about_caller(quote):
        return {"answer": "no", "quote": None, "raw": raw, "error": "quote_not_about_caller"}
    # return the quote exactly as it appears in the turn (so it grounds as a verbatim substring downstream)
    i = text.lower().find(quote.lower())
    if i < 0:
        return {"answer": "unclear", "quote": None, "raw": raw, "error": "quote_not_exact_substring"}
    return {"answer": "yes", "quote": text[i:i + len(quote)], "raw": raw}


def attach(extraction, model, caller_turns, cache=None):
    """Add `extraction["caller_self_trapped"] = [{"turn", "evidence", "origin"}]` for caller turns where the model says the caller
    cannot leave and the rules did not already decide. `caller_turns`: [{"turn": n, "text": str}]. `cache`: dict reused across
    refreshes (text -> judgement) so each caller turn is judged once. Returns the number of model calls made. Never raises."""
    calls = 0
    try:
        import incident_facts as IF
        found = []
        for t in caller_turns or []:
            text = (t.get("text") or "").strip()
            if len([w for w in text.split() if any(ch.isalnum() for ch in w)]) < MIN_WORDS:
                continue
            if IF.self_trapped_evidence(text):
                continue                                    # the rules already settled this turn
            if cache is not None and text in cache:
                j = cache[text]
            else:
                j = judge_turn(model, text)
                calls += 1
                if cache is not None:
                    cache[text] = j
            if j.get("answer") == "yes" and j.get("quote"):
                found.append({"turn": t.get("turn"), "evidence": j["quote"], "origin": "model_judgement"})
        if isinstance(extraction, dict):
            extraction["caller_self_trapped"] = found
    except Exception:  # noqa: BLE001  - the judgement is optional; never break the call
        pass
    return calls

"""
rag_retriever.py

Minimal, dependency-free knowledge base loader + retriever for the AECI
emergency multi-agent system. Deliberately does NOT use ChromaDB /
sentence-transformers / scikit-learn: the knowledge base is small and
already partitioned by emergency_type, so a direct category lookup is
both simpler and more reliable than an embedding similarity search for
the common case (we already know the category from the Emergency Agent).

A pure-Python cosine-similarity-over-word-counts search is included as a
fallback for the genuinely ambiguous case (emergency_type == "unknown"
or "unknown_other"), so the system still does something recognizably
"RAG-like" when the category itself is uncertain — without pulling in a
new ML dependency.
"""

import math
import os
import re
from collections import Counter

KB_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")


def load_kb(kb_dir: str = KB_DIR_DEFAULT) -> dict:
    """Load every *.txt file in kb_dir into {category_name: text}."""
    kb = {}
    if not os.path.isdir(kb_dir):
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")
    for fname in sorted(os.listdir(kb_dir)):
        if fname.endswith(".txt"):
            category = fname[:-4]
            with open(os.path.join(kb_dir, fname), encoding="utf-8") as f:
                kb[category] = f.read()
    return kb


def _tokenize(text: str):
    return re.findall(r"[a-zA-Z\u0900-\u097F]+", text.lower())


def _cosine(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def search_kb(query: str, kb: dict, top_k: int = 1):
    """Fallback fuzzy search across all KB categories by word-overlap
    cosine similarity. Returns list of (category, score) sorted desc."""
    q_vec = Counter(_tokenize(query))
    scores = []
    for category, text in kb.items():
        doc_vec = Counter(_tokenize(text))
        scores.append((category, _cosine(q_vec, doc_vec)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def get_context(emergency_type: str, transcript: str, kb: dict) -> tuple:
    """
    Primary path: direct lookup by emergency_type (reliable, since the
    Emergency Agent already classified the transcript).
    Fallback path: if emergency_type is missing/unknown/unrecognized,
    fuzzy-search the whole KB using the transcript text instead.

    Returns (source_category, context_text, was_fallback: bool).
    """
    if emergency_type in kb and emergency_type not in ("unknown", "unknown_other"):
        return emergency_type, kb[emergency_type], False

    # ambiguous / unknown category -> fuzzy search
    results = search_kb(transcript, kb, top_k=1)
    if results and results[0][1] > 0:
        best_cat, score = results[0]
        return best_cat, kb[best_cat], True

    # nothing matched at all
    fallback_text = kb.get("unknown_other", "")
    return "unknown_other", fallback_text, True



# ---------------------------------------------------------------------------
# Protocol evidence (sourced JSON protocols in knowledge_base/protocols/)
# ---------------------------------------------------------------------------
# The .txt notes above steer the service agent. The JSON protocols are the
# sourced, citable layer (NENA, AHA, UK Silent Solution, Stokoe &
# Richardson...). They feed the "Protocol / Context" evidence component and
# the dispatcher-facing "what the protocol says" panel. Retrieval here is a
# transparent category map + trigger-keyword match, not generation.

import json as _json

PROTOCOL_DIR_DEFAULT = os.path.join(KB_DIR_DEFAULT, "protocols")

# emergency_type (from the extractor) -> protocol categories that apply
TYPE_TO_PROTOCOL_CATEGORIES = {
    "medical_emergency": ["medical"],
    "accident": ["accident"],
    "fire": ["fire"],
    "personal_safety": ["violence"],
    "police_security": ["police_security"],
    "domestic_emergency": ["violence"],
    "missing_person": ["missing_person"],
    "natural_disaster": ["disaster"],
    "trapped_person": ["rescue"],
}

# One conservative fallback protocol per category. Specific keyword hits take
# precedence; this prevents every medical call from retrieving unrelated
# cardiac-arrest, choking and poisoning protocols solely because they share
# the broad "medical" category.
CATEGORY_DEFAULT_PROTOCOLS = {
    "medical": "MED-GEN-01",
    "accident": "ACC-GEN-01",
    "fire": "FIRE-01",
    "violence": "VIO-DV-01",
    "police_security": "POL-01",
    "missing_person": "MIS-01",
    "disaster": "DIS-01",
    "rescue": "RES-01",
    "silent_caller": "SIL-01",
}

# Phrase-level aliases map natural Hindi / Hinglish speech to an exact
# English trigger keyword in one or more JSON protocols. These are retrieval
# aids, not a substitute for transcript understanding by the extractor.
HINGLISH_ALIASES = {
    # fire / smoke / gas / electrical
    "aag": "fire", "aag lag gayi": "fire", "ghar mein aag": "fire",
    "dhuan": "smoke", "dhua": "smoke", "bahut dhuaan": "smoke",
    "jal raha": "burning", "jal rahi": "burning", "cylinder se gas": "gas leak",
    "gas ki smell": "gas smell", "gas leak ho rahi": "gas leak",
    "current lag gaya": "electric shock", "bijli ka jhatka": "electric shock",
    "short circuit": "short circuit",
    # trapped / rescue
    "phas gaye": "trapped", "phase gaye": "trapped", "fas gaye": "trapped",
    "phasa hua": "trapped", "andar phas": "trapped", "lift mein phas": "stuck in lift",
    "gaadi mein phas": "trapped in car", "malbe ke neeche": "buried under rubble",
    "nikal nahi": "cannot get out", "bahar nahi nikal": "cannot get out",
    # medical symptoms / exposure
    "saans nahi": "can't breathe", "saans nahi le": "can't breathe",
    "saans lene mein dikkat": "difficulty breathing", "saans ki dikkat": "difficulty breathing",
    "seene mein dard": "chest pain", "chhati mein dard": "chest pain", "chest mein dard": "chest pain",
    "seene me dard": "chest pain", "chest me dard": "chest pain", "chhati me dard": "chest pain",
    "सीने में दर्द": "chest pain", "सीने में तेज दर्द": "chest pain", "छाती में दर्द": "chest pain",
    "behosh": "unconscious", "hosh nahi": "unresponsive", "uth nahi rahe": "won't wake up",
    "gir gaya": "collapsed", "gir gayi": "collapsed", "jhatke aa rahe": "seizure",
    "fit pad raha": "seizure", "zehar": "poison", "pesticide pee": "pesticide",
    "dawa zyada kha": "overdose", "zyada goliyan": "too many tablets",
    "saanp ne kaata": "snake bite", "saap ne kaata": "snake bite", "saanp ne kaat liya": "snake bite", "saap ne kaat liya": "snake bite", "saanp kaat": "snake bite",
    "kutte ne kaata": "dog bite", "jaanwar ne kaata": "animal bite",
    "paani mein doob": "drowning", "doob gaya": "drowning",
    # accident / traffic
    "sadak par accident": "road accident", "road par accident": "road accident",
    "gaadi takra gayi": "collision", "do gaadi takra": "collision", "takkar ho gayi": "collision", "takkar": "collision",
    "car ka accident": "car crash", "bike ka accident": "bike accident",
    "bike se gir": "fell from height", "truck ne takkar": "truck collision",
    "bus palat gayi": "vehicle overturned", "gaadi palat": "vehicle overturned",
    "hit and run": "hit and run", "pedestrian ko gaadi": "pedestrian struck",
    # missing person / vulnerable person
    "bachcha kho gaya": "lost child", "bachcha laapata": "missing child",
    "bachcha nahi mil": "missing child", "beta nahi mil raha": "cannot find him",
    "beti nahi mil rahi": "cannot find her", "ghar wapas nahi aaya": "not returned",
    "laut ke nahi aaye": "not returned", "laapata": "missing person",
    "lapata": "missing person", "gum ho gaya": "disappeared",
    "mil nahi raha": "cannot find him", "school se nahi aaya": "not returned",
    # disaster
    "baadh": "flood", "baadh aa gayi": "flood", "paani bhar raha": "water rising",
    "paani ghar mein ghus": "flood", "nadi ka paani badh": "water rising",
    "bhukamp": "earthquake", "zameen hil rahi": "earthquake",
    "pahad dhans": "landslide", "mitti gir rahi": "landslide",
    "toofan": "storm", "bijli gir gayi": "lightning strike", "loo lag gayi": "heatstroke",
    # personal safety / police / domestic violence
    "peecha kar raha": "being followed", "mera peecha": "being followed",
    "koi mera peecha": "being followed", "dhamki de raha": "threatening me",
    "dhamki": "threat", "pakadne ki koshish": "trying to grab me",
    "ghar mein ghus aaya": "broke into house", "ghar mein chori": "burglary",
    "chori ho gayi": "theft", "mobile chheen": "snatching", "chain chheen": "snatching",
    "bandook": "weapon", "chaku": "knife", "maar peet": "public fight",
    "pati maar raha": "domestic", "woh mujhe maar": "assault",
    # silent / indirect caller
    "chup": "silence", "dheere": "whisper", "khulkar baat nahi": "can't talk freely",
    "freely baat nahi": "can't talk freely", "koi meri baat sun raha": "someone is listening",
    "woh sun raha hai": "someone is listening", "normal baat karo": "act normal",
    "phone mat kaatna": "stay on the line", "main baat nahi kar sakti": "can't speak freely",
}


PRIORITY_POINTS = {"critical": 100, "high": 75, "medium": 50, "low": 25}


def load_protocols(protocol_dir: str = PROTOCOL_DIR_DEFAULT) -> list:
    if not os.path.isdir(protocol_dir):
        raise FileNotFoundError(f"Protocol directory not found: {protocol_dir}")
    out = []
    for fname in sorted(os.listdir(protocol_dir)):
        if fname.endswith(".json"):
            with open(os.path.join(protocol_dir, fname), encoding="utf-8") as f:
                d = _json.load(f)
            d["_file"] = fname
            out.append(d)
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def _sentences(text: str):
    return [_norm(s) for s in re.split(r"[.!?\u0964;\n]+", text or "") if _norm(s)]


def _affirmed(keyword_norm: str, sentences) -> bool:
    """Does the keyword occur in at least one sentence in a NON-negated, NON-unknown way?
    "There was no accident" / "accident nahi hua" / "I don't know if there was a fire" do not trigger the accident / fire
    protocols; "chest pain. There was no accident." still triggers the chest-pain one, and a keyword that itself contains a
    negator ("can't get out") is judged on the words around it. Matching stays a substring match, as before."""
    import incident_facts as IF
    if not keyword_norm:
        return False
    for s in sentences:
        toks = s.split()
        for m in re.finditer(re.escape(keyword_norm), s):
            ti = s[:m.start()].count(" ") + (1 if m.start() > 0 and s[m.start() - 1] != " " and False else 0)
            ti = len(s[:m.start()].split())
            tj = ti + len(keyword_norm.split()) - 1
            win = list(range(max(0, ti - 3), ti)) + list(range(tj + 1, min(len(toks), tj + 4)))
            wide = " ".join(toks[max(0, ti - 8):ti] + toks[tj + 1:tj + 4])          # "I don't know if there was an accident"
            if any(toks[k] in IF._NEGATORS for k in win) or IF._UNKNOWN_LEAD.search(" " + wide + " "):
                continue
            return True
    return False


# cues that may add the silent-caller / violence protocols. A single weak contextual cue (e.g. one "question not
# answered" at strength 30, or an LLM flag whose quotes could not be verified) is NOT enough: ordinary accident
# calls must not retrieve SIL-01 / VIO-DV-01.
_SILENT_CUES = {"cannot_speak_freely", "coded_request", "silent_call_pattern", "llm_implicit_help_supported",
                "repeated_evasion"}
_VIOLENCE_CUES = {"cannot_speak_freely", "llm_implicit_help_supported"}


def signal_categories(implicit_cues, silence=None, possible_whisper=False):
    """Protocol categories justified by agent signals. -> (sorted categories, audit list)"""
    cats, audit = set(), []
    if silence and (silence.get("no_speech_detected") or (silence.get("speech_ratio") or 1) < 0.15):
        cats.add("silent_caller")
        audit.append("silent_caller: (almost) no speech detected")
    if possible_whisper:
        cats.add("silent_caller")
        audit.append("silent_caller: possible whisper")
    names = {c.get("cue") for c in implicit_cues or []}
    if names & _SILENT_CUES:
        cats.add("silent_caller")
        audit.append(f"silent_caller: {sorted(names & _SILENT_CUES)}")
    if names & _VIOLENCE_CUES:
        cats.add("violence")
        audit.append(f"violence: {sorted(names & _VIOLENCE_CUES)}")
    weak = names - _SILENT_CUES - _VIOLENCE_CUES
    if weak:
        audit.append(f"not enough alone to retrieve SIL-01/VIO-DV-01: {sorted(weak)}")
    return sorted(cats), audit


def _fire_gate(transcript):
    """Is a STRUCTURE-fire protocol justified by what the CALLER said? -> (keep, reason)"""
    import incident_facts as IF
    hz = IF.hazard_status([{"turn": 1, "speaker": "caller", "text": transcript or ""}])
    st, fs = hz["setting"], hz["fire_status_detail"]
    if fs == "confirmed":
        return True, "fire/flame/explosion stated by caller"
    if fs == "smoke_only" and st in ("structure", "both", "unknown") and hz["flame_observed"] is not False:
        return True, "smoke in a building/unknown setting"
    if fs == "none":
        return False, "no caller-stated fire or smoke (keyword came from 'trapped' or a negated/other word)"
    return False, ("smoke or unconfirmed fire in a vehicle/road incident or with no flame seen: hazard to assess, "
                   "not a confirmed structure fire")


def match_protocols(transcript: str, emergency_type: str, protocols: list, extra_categories=None, facts=None) -> list:
    """Context-gated protocol retrieval (see match_protocols_audited for the audit trail)."""
    return match_protocols_audited(transcript, emergency_type, protocols, extra_categories, facts)[0]


def _retrieval_reason(m):
    kws = ", ".join(m.get("matched_keywords") or [])
    mt = m.get("match_type")
    if mt == "category+keyword":
        return f"Caller wording matched trigger keyword(s) [{kws}] and the incident category."
    if mt == "keyword":
        return f"Caller wording matched trigger keyword(s) [{kws}]."
    if mt == "category":
        return "Default protocol for the incident category (no more specific keyword matched)."
    if mt == "signal":
        return "Retrieved from a dialogue signal (silence / indirect-help cues); not from the incident description."
    if mt == "context":
        return m.get("context_note") or "Retrieved from caller-stated context."
    return "Retrieved by the protocol matcher."


def match_protocols_audited(transcript: str, emergency_type: str, protocols: list, extra_categories=None, facts=None):
    """Retrieve protocol chunks by explicit keyword/alias matches.

    If no trigger keyword matches a known emergency category, return one
    conservative category-default protocol rather than every protocol in that
    broad category. This avoids surfacing cardiac-arrest or choking guidance
    on an unrelated medical call merely because all are tagged "medical".
    """
    t = _norm(transcript or "")
    sents = _sentences(transcript)
    alias_hits = {eng for hing, eng in HINGLISH_ALIASES.items() if _norm(hing) in t and _affirmed(_norm(hing), sents)}
    cats = set(TYPE_TO_PROTOCOL_CATEGORIES.get(emergency_type or "", []))
    extra = set(extra_categories or [])
    matches = []
    hit_categories = set()
    by_id = {p.get("protocol_id"): p for p in protocols if p.get("protocol_id")}

    def add_match(p, hit, mtype, strength):
        matches.append({
            "protocol_id": p.get("protocol_id"),
            "title": p.get("title"),
            "category": p.get("category"),
            "priority": p.get("priority"),
            "match_type": mtype,
            "match_strength": strength,
            "matched_keywords": hit,
            "summary": p.get("summary"),
            "dispatcher_actions": (p.get("dispatcher_actions") or [])[:4],
            "n_sources": len(p.get("sources") or []),
            "verification_status": p.get("verification_status"),
            "file": p.get("_file"),
        })

    for p in protocols:
        kws = p.get("trigger_keywords") or []
        hit = sorted({k for k in kws if _norm(k) and ((_norm(k) in t and _affirmed(_norm(k), sents)) or k in alias_hits)})
        if not hit:
            continue
        in_cat = p.get("category") in cats
        mtype, strength = ("category+keyword", 1.0) if in_cat else ("keyword", 0.6)
        add_match(p, hit, mtype, strength)
        hit_categories.add(p.get("category"))

    # Add one default only for a primary category with no specific keyword hit.
    for category in sorted(cats):
        if category in hit_categories:
            continue
        default_id = CATEGORY_DEFAULT_PROTOCOLS.get(category)
        p = by_id.get(default_id)
        if p:
            add_match(p, [], "category", 0.7)

    # Additional agent signals (e.g. silent-caller / implicit-help) add a
    # single category signal only when that category had no keyword match.
    for category in sorted(extra):
        if category in hit_categories:
            continue
        default_id = CATEGORY_DEFAULT_PROTOCOLS.get(category)
        p = by_id.get(default_id)
        if p and not any(m.get("protocol_id") == default_id for m in matches):
            add_match(p, [], "signal", 0.6)

    # ---- context gating (caller words only; keywords alone do not decide) ----
    import incident_facts as IF
    audit = []
    kept = []
    for m in matches:
        if m["protocol_id"] == "FIRE-01" and m["match_type"] != "signal":
            ok, why = _fire_gate(transcript)
            if not ok:
                audit.append({"protocol_id": "FIRE-01", "action": "suppressed", "reason": why,
                              "matched_keywords": m["matched_keywords"]})
                continue
            m["context_note"] = why
        kept.append(m)
    matches = kept
    ct = [{"turn": 1, "speaker": "caller", "text": transcript or ""}]
    # entrapment is read from the RECONCILED facts when given (semantic, per person, local polarity); the raw-text
    # concept check is the fallback for the single-turn path that has no reconciled facts yet.
    fact_trapped = [p for p in ((facts or {}).get("affected_people") or []) if isinstance(p, dict) and p.get("possibly_trapped")]
    text_trapped = any(c == "trapped" and pol == "present" for c, pol, *_ in IF.concept_matches(transcript or ""))
    if (fact_trapped or text_trapped) and "RES-01" in by_id and not any(m["protocol_id"] == "RES-01" for m in matches) \
            and IF.hazard_status(ct)["setting"] in ("vehicle", "both", "structure", "unknown"):
        add_match(by_id["RES-01"], ["trapped (caller-stated)"], "context", 0.9)
        who = ", ".join(p.get("description", "occupant") for p in fact_trapped)
        matches[-1]["context_note"] = ("caller states " + (who + " " if who else "a person ")
                                       + "cannot get out; rescue/extrication protocol retrieved for the dispatcher "
                                         "(not fire, not an automatic dispatch)")
        audit.append({"protocol_id": "RES-01", "action": "added",
                      "reason": "caller-stated entrapment" + (f" ({who})" if who else "")})

    # one entry per protocol (strongest wins); every entry says WHY it was retrieved and that retrieval is not dispatch
    best = {}
    for m in matches:
        cur = best.get(m["protocol_id"])
        if cur is None or m["match_strength"] > cur["match_strength"]:
            best[m["protocol_id"]] = m
        elif cur is not None:
            audit.append({"protocol_id": m["protocol_id"], "action": "deduplicated", "reason": "same protocol matched more than once"})
    matches = list(best.values())
    for m in matches:
        m["retrieval_reason"] = _retrieval_reason(m)
        m["retrieval_only"] = True

    matches.sort(key=lambda m: (-PRIORITY_POINTS.get(m["priority"], 0) * m["match_strength"], m["protocol_id"] or ""))
    return matches, audit


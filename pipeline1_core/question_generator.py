"""
question_generator.py - questions for the dispatcher that are written for THIS emergency (language model), then checked.

Why: question_planner.py picks from a fixed bank. That bank is scenario-aware but still generic ("What is your call-back number?" for
every call). This module asks the already-loaded Qwen2.5 model (no second model in VRAM) to write the next 1-3 questions for the
emergency the caller actually described, using what is KNOWN and what is STILL UNKNOWN, and never repeating what was already asked.

Safety (the model is never trusted on its own; same pattern as self_state_agent.py):
  * Every generated question is validated: it must be a short question, start like a question, contain no instruction or advice
    (no first aid, no "do X"), not repeat anything already asked or already known, and (in closed-question mode) be answerable
    yes/no. A question that fails is dropped.
  * The language model only PHRASES and CHOOSES questions. It cannot change the incident type, severity or services.
  * The location question stays first when no usable location is known (a crew cannot go anywhere without it).
  * If the model is missing, fails, or returns nothing valid, the rule-based plan is used unchanged.
  * Every generated question is tagged origin = "model" and its reason starts with "Generated for this call".
  * Decision support only: the human dispatcher chooses what to ask.
"""
import json
import os
import re

MAX_WORDS = 22
MAX_GENERATED = 3
_AUX = {"is", "are", "do", "does", "did", "can", "could", "was", "were", "has", "have", "will", "would", "should"}
_WH = {"what", "where", "when", "who", "whom", "which", "how", "whose", "why"}
_FIRST_OK = _AUX | _WH
# anything that reads as advice or an instruction rather than a question
_INSTRUCTION = re.compile(
    r"\b(?:cpr|compress\w*|tourniquet|apply\s+pressure|press\s+(?:on|down)|extinguish\w*|pour\w*|put\s+(?:out|pressure)|"
    r"do\s+not\s+(?:move|touch)|don'?t\s+(?:move|touch)|stay\s+(?:calm|there|put)|calm\s+down|evacuate|run\s+(?:out|away)|"
    r"turn\s+off|switch\s+off|give\s+(?:him|her|them)\s+(?:water|medicine)|tilt\s+(?:his|her|the)|lay\s+(?:him|her))\b", re.I)

_WEAPON = re.compile(r"\b(?:weapons?|knife|knives|gun|guns|pistol|firearm)\b", re.I)

SYSTEM = (
    "You help an emergency call-taker decide what to ask the caller NEXT. Write up to 3 short questions specific to THIS "
    "emergency.\n"
    "Rules:\n"
    "- Each is ONE question about ONE fact, plain words, at most 20 words, ending with '?'.\n"
    "- Ask only about facts that are still unknown. Never ask anything listed under KNOWN or ALREADY ASKED.\n"
    "- Choose questions that help send the right help to the right place or keep people safe: who is hurt and how, whether the "
    "danger is continuing or spreading, access to the scene, hazards for the crew.\n"
    "- NEVER give instructions or advice (no first aid, no 'do this'). Questions only.\n"
    "- Do not ask about anything unrelated to this emergency.\n"
    "- If no emergency has been described, return an empty list.\n"
    "- Also give a reason of at most 12 words that points to the caller's words.\n"
    "Reply with JSON only: {\"questions\": [{\"en\": \"...\", \"why\": \"...\"}]}\n"
    "Example 1\n"
    "SCENARIO: road accident\nKNOWN: location: MG Road metro pillar 12; 2 cars involved\nSTILL UNKNOWN: number of injured; whether anyone is trapped\n"
    "ALREADY ASKED: What is your address?\nCALLER SAID: Two cars hit near MG Road, the driver of the white car is bleeding.\n"
    "-> {\"questions\": [{\"en\": \"Where on his body is the driver of the white car bleeding?\", "
    "\"why\": \"Caller said the white car's driver is bleeding.\"}, {\"en\": \"Is anyone else stuck inside either car?\", "
    "\"why\": \"Entrapment is unknown.\"}]}\n"
    "Example 2\n"
    "SCENARIO: house break-in\nKNOWN: location: not given\nSTILL UNKNOWN: whether the intruder is still inside; weapons\n"
    "ALREADY ASKED: (none)\nCALLER SAID: Someone broke into my house, I'm hiding in the bedroom.\n"
    "-> {\"questions\": [{\"en\": \"Is the person who broke in still inside the house?\", "
    "\"why\": \"Caller is hiding; intruder's position unknown.\"}, {\"en\": \"Can you see or hear whether the intruder has a weapon?\", "
    "\"why\": \"Weapons change the police response.\"}]}\n"
    "Example 3\n"
    "SCENARIO: none described\nKNOWN: nothing\nSTILL UNKNOWN: everything\nALREADY ASKED: (none)\nCALLER SAID: I want to order a pizza.\n"
    "-> {\"questions\": []}"
)


# ------------------------------------------------------------------------------------------------ helpers
def _words(s):
    return re.findall(r"[a-z0-9ऀ-ॿ']+", (s or "").lower())


def _overlap(a, b):
    wa, wb = set(_words(a)), set(_words(b))
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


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


def validate(q, asked_texts, known_texts, closed_only=False):
    """-> cleaned question dict or None. `q` = {"en","why"}."""
    if not isinstance(q, dict):
        return None
    en = re.sub(r"\s+", " ", str(q.get("en") or "")).strip()
    if not en or not en.endswith("?") or en.count("?") != 1:
        return None
    ws = _words(en)
    if not (3 <= len(ws) <= MAX_WORDS) or ws[0] not in _FIRST_OK:
        return None
    if _INSTRUCTION.search(en):
        return None
    if _WEAPON.search(en) and (
            re.search(r"\byou\b", en, re.I) and not re.search(r"\b(?:see|hear|know|notice|tell)\b", en, re.I)
            or not re.search(r"\b(?:he|she|they|him|her|them|intruder|attacker|person|man|woman|someone|anyone|suspect|assailant)\b", en, re.I)):
        return None       # a weapon question must be about the other person ("Does the intruder have a weapon?"), not the caller or the house
    if closed_only and ws[0] not in _AUX:
        return None
    if any(_overlap(en, a) >= 0.7 for a in asked_texts):
        return None
    if any(_overlap(en, k) >= 0.8 and len(_words(k)) >= 3 for k in known_texts):
        return None
    why = re.sub(r"\s+", " ", str(q.get("why") or "")).strip()[:120]
    return {"slot": "generated", "text": en, "hinglish": None,   # model-written Hinglish was measured to be unreliable (7 Nov): English only for generated questions
            "why": "Generated for this call" + (": " + why if why else "."), "closed": en if ws[0] in _AUX else None,
            "origin": "model"}


def _caller_text(turns, limit=700):
    t = " ".join((u.get("text") or "").strip() for u in turns if u.get("speaker") == "caller")
    return t[-limit:]


def _asked(turns):
    return [(u.get("text") or "").strip() for u in turns if u.get("speaker") == "dispatcher" and (u.get("text") or "").strip()]


def _facts(final):
    """Short readable KNOWN lines from the incident facts (never the model's raw output)."""
    out = []
    if final.get("location"):
        out.append(f"location: {final['location']}")
    for p in (final.get("affected_people") or [])[:4]:
        bits = [str(p.get("description") or "person")]
        conds = [str(c.get("condition")) for c in p.get("conditions") or [] if c.get("condition")]
        if conds:
            bits.append("condition: " + ", ".join(conds[:3]))
        if p.get("possibly_trapped"):
            bits.append("possibly trapped")
        out.append("; ".join(bits))
    hz = final.get("hazard_status") or {}
    if hz.get("fire_status") not in (None, "none"):
        out.append(f"fire: {hz.get('fire_status')}")
    return out


# ------------------------------------------------------------------------------------------------ the model call
def generate(model, plan, final, turns):
    """-> list of validated question dicts (possibly empty). Never raises."""
    try:
        known = list(plan.get("known") or []) + _facts(final)
        unknown = [q.get("why") for q in (plan.get("next") or []) + (plan.get("later") or []) if q.get("why")]
        asked = _asked(turns)
        user = (f"SCENARIO: {str(plan.get('scenario') or 'none described').replace('_', ' ')}\n"
                f"KNOWN: {'; '.join(known) or 'nothing'}\n"
                f"STILL UNKNOWN: {'; '.join(unknown[:6]) or 'unclear'}\n"
                f"ALREADY ASKED: {' | '.join(asked[-6:]) or '(none)'}\n"
                f"CALLER SAID: {_caller_text(turns)}\n-> ")
        raw = model.generate_chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], max_new_tokens=320)
        d = _parse(raw)
        items = (d or {}).get("questions") if d else None
        if not isinstance(items, list):
            return []
        closed = plan.get("mode") == "closed_only"
        out, seen = [], []
        for it in items:
            v = validate(it, asked, known, closed_only=closed)
            if v and not any(_overlap(v["text"], s) >= 0.7 for s in seen):
                out.append(v)
                seen.append(v["text"])
            if len(out) >= MAX_GENERATED:
                break
        return out
    except Exception:  # noqa: BLE001 - optional; the rule-based plan stands
        return []


def resolve_model(pipe):
    """The model that writes the questions. Default: the already-loaded extractor model (no extra VRAM).
    Set AECI_QGEN_MODEL (for example Qwen/Qwen2.5-3B-Instruct) to use a separate, usually stronger model for questions only;
    it is loaded once on first use, in 4-bit unless AECI_QGEN_4BIT=0. If it cannot be loaded (no VRAM, no package, no download),
    the error is remembered and the extractor model is used instead. Never raises."""
    base = getattr(pipe, "_extractor", None)
    name = (os.environ.get("AECI_QGEN_MODEL") or "").strip()
    if not name or base is None:
        return base
    if getattr(pipe, "_qgen_model", None) is not None:
        return pipe._qgen_model
    if getattr(pipe, "_qgen_error", None):
        return base
    try:
        from emergency_processor import EmergencyExtractor
        pipe._qgen_model = EmergencyExtractor(name, use_4bit=os.environ.get("AECI_QGEN_4BIT", "1") != "0")
        return pipe._qgen_model
    except Exception as e:  # noqa: BLE001
        pipe._qgen_error = f"{type(e).__name__}: {str(e)[:160]}"
        return base


def augment(plan, model, final, turns, cache=None, max_next=3):
    """Put the generated questions into `plan` (a question_planner.plan() result). Returns the plan (new dict). Never raises."""
    try:
        if not isinstance(plan, dict) or plan.get("status") != "ok" or not plan.get("scenario") or model is None:
            return plan
        key = (plan.get("scenario"), tuple(_facts(final)), tuple(q.get("slot") for q in plan.get("next") or []),
               _caller_text(turns), tuple(_asked(turns)))
        if cache is not None and cache.get("key") == key:
            gen = cache["gen"]
        else:
            gen = generate(model, plan, final, turns)
            if cache is not None:
                cache.update({"key": key, "gen": gen})
        if not gen:
            return plan
        rules = list(plan.get("next") or []) + list(plan.get("later") or [])
        first = [q for q in rules if q.get("slot") in ("location", "location_confirm", "location_verify")][:1]
        shown = first + gen[:max_next - len(first)]
        for q in rules:                                   # fill with rule questions only if the model gave fewer than needed
            if len(shown) >= max_next:
                break
            if q not in shown and not any(_overlap(q["text"], g["text"]) >= 0.6 for g in shown):
                shown.append(q)
        later = [q for q in rules if q not in shown and not any(_overlap(q["text"], g["text"]) >= 0.6 for g in shown)]
        notes = list(plan.get("notes") or []) + [
            "Questions marked 'Generated for this call' were written by the language model from what the caller said and checked "
            "by rules (a question only, no advice, not already asked). The dispatcher decides what to ask."]
        return dict(plan, next=shown, later=later, notes=notes, generated=True)
    except Exception:  # noqa: BLE001
        return plan

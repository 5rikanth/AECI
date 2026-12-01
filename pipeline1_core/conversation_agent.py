"""
conversation_agent.py

Conversational-cue and implicit-help-seeking analysis (PPT agents 01, 02,
03, 05, 09). Two layers, both producing structured JSON:

1. DETERMINISTIC cues (always run, no model):
   - restricted / very short response          (Burns & Moffitt 2014)
   - minimal assent-only answers (haan/yes/ok)  (Burns & Moffitt 2014)
   - inhibition / hesitation terms (wait, ruko)  (Burns & Moffitt 2014)
   - non-answers (pata nahi / don't know)
   - urgent repetition (help help / jaldi jaldi)
   - coded or indirect request phrases           (Stokoe & Richardson 2023)
   - "cannot speak freely" phrases               (Stokoe & Richardson 2023)
   - silent-call pattern (VAD: almost no speech)  (UK Silent Solution, SIL-01)
   - question-answer patterns -- ONLY when the transcript has dispatcher
     and caller turns ("D: ..." / "C: ..." lines). A single-speaker
     recording has no questions, so this is reported as not_applicable
     rather than scored as zero.

2. LLM cues (shared Qwen2.5 base model, one extra call, JSON output):
   implicit help-seeking, contradiction, sudden context change. Every
   indicator must be backed by a verbatim quote from the transcript; quotes
   that do not appear in the transcript are discarded and the indicator is
   marked unsupported. This keeps the LLM from inventing evidence.

The lexicons are short, bilingual and deliberately conservative. They are
listed in full below so they can be cited and extended; they are cue
detectors for dispatcher attention, not classifiers of truthfulness.
"""

import json
import re

from aeci_status import ok, error, unavailable, not_applicable
from implicit_help_agent import analyze_conversation as analyze_contextual_help, pretext_hits, SIGNAL_WEIGHTS

# --------------------------------------------------------------------------
# Lexicons (lower-case; matched on word boundaries after normalisation)
# --------------------------------------------------------------------------
ASSENT_WORDS = {"haan", "han", "ha", "haa", "ji", "yes", "yeah", "ok", "okay", "theek", "thik", "hai", "hmm",
                "nahi", "nahin", "na", "no", "nope", "accha", "acha", "right", "sure"}
INHIBITION_TERMS = ["wait", "hold on", "one minute", "one second", "ek minute", "ek second", "ruko", "ruk jao",
                    "ruko zara", "rukiye", "umm", "uh", "hmm", "matlab"]
NON_ANSWER_TERMS = ["pata nahi", "maloom nahi", "i don't know", "i dont know", "don't know", "dont know",
                    "can't say", "cant say", "nahi bata", "mat poocho", "not sure", "kuch nahi", "nothing"]
CANNOT_SPEAK_TERMS = ["can't talk", "cant talk", "cannot talk", "can't speak", "cannot speak", "bol nahi sakti",
                      "bol nahi sakta", "baat nahi kar sakti", "baat nahi kar sakta", "he is listening",
                      "he's listening", "sun raha hai", "sun rahi hai", "koi sun raha", "dheere bol", "chup",
                      "he is here", "he's here", "woh yahan hai", "wo yahan hai", "woh aa gaya", "wo aa gaya"]
# Coded-request PHRASES that are not benign errands. Food / taxi / grocery words ("pizza") are NOT here: they are a benign
# pretext and are only accepted as a coded request when the contextual detector (implicit_help_agent) or a covert statement
# ("I can't talk freely") supports them - see deterministic_cues(). One keyword alone is never evidence of covert help.
CODED_REQUEST_TERMS = ["stay on the line", "don't hang up", "dont hang up",
                       "phone mat kaatna", "phone mat rakhna", "call mat kaatna", "yes or no", "haan ya na",
                       "just say yes", "ask me yes", "send someone", "kisi ko bhejo", "koi bhej do"]
URGENT_REPEAT_WORDS = {"help", "bachao", "jaldi", "please", "plz", "madad", "quick", "hurry", "police", "ambulance"}

# Strength (0-100) each cue contributes to its component. Starting values,
# ordered by how directly the literature links the cue to hidden distress.
CUE_STRENGTHS = {
    # conversation component
    "restricted_response": 40,
    "assent_only": 50,
    "inhibition_terms": 30,
    "non_answer": 50,
    "urgent_repetition": 40,
    "contradiction": 60,
    "context_change": 50,
    "qa_non_answer": 60,
    "qa_repeated_question": 50,
    "qa_minimal_answers": 50,
    # implicit-help component
    "cannot_speak_freely": 80,
    "coded_request": 70,
    "silent_call_pattern": 60,
    "llm_implicit_help_supported": 80,
    "llm_implicit_help_unsupported": 30,
    # Contextual dispatcher-turn evidence; projected deterministically into the CRCS channel.
    "safety_question_avoided": 30,
    "repeated_evasion": 55,
    "apparent_other_person_conversation": 30,
}

LLM_CUE_SYSTEM_PROMPT = """You analyse ONE emergency-call transcript (Hindi, English or \
Hinglish) for conversational risk cues, for review by a human dispatcher. You do not \
decide anything; you only point to text.

Report only what is literally supported by the transcript. For every cue you mark \
true you MUST copy the exact supporting words from the transcript into the matching \
quotes list (verbatim, same script). If you cannot quote it, mark it false.

Cues:
- implicit_help_seeking: the caller seems to ask for help WITHOUT saying it directly \
(e.g. talks as if ordering food or chatting, says they cannot talk, hints someone is \
with them, asks the operator to ask yes/no questions). An explicit "help me / send \
police" is NOT implicit.
- contradiction: two statements in the transcript conflict with each other.
- context_change: the caller abruptly switches to an unrelated topic or register \
mid-call (e.g. from describing an injury to talking casually), as if someone arrived.

Output VALID JSON ONLY:
{"implicit_help_seeking": false, "implicit_quotes": [], "implicit_reason": null,
 "contradiction": false, "contradiction_quotes": [],
 "context_change": false, "context_change_quotes": []}
"""


def normalise(text):
    t = (text or "").lower()
    t = t.replace("’", "'")
    t = re.sub(r"[^\w\s'ऀ-ॿ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def find_terms(t_norm, terms):
    hits = []
    for term in terms:
        if re.search(r"(?<![\w'])" + re.escape(term) + r"(?![\w'])", t_norm):
            hits.append(term)
    return hits


def parse_turns(transcript):
    """Detect 'D:'/'C:' (or Dispatcher:/Caller:) turn-prefixed transcripts."""
    turns = []
    for line in (transcript or "").splitlines():
        m = re.match(r"\s*(d|dispatcher|operator|o|c|caller)\s*[:\-]\s*(.*)$", line, re.I)
        if m:
            role = "dispatcher" if m.group(1).lower() in ("d", "dispatcher", "operator", "o") else "caller"
            turns.append({"role": role, "text": m.group(2).strip()})
    has_both = {t["role"] for t in turns} == {"dispatcher", "caller"}
    return turns if has_both else []


# What kind of evidence a cue is, for the auditable adjudication:
#   covert_statement - the caller SAID something covert ("can't talk freely", "don't hang up") or the line is silent
#   context_only     - a pattern in how the caller answered the dispatcher (question avoided, benign errand after it)
# context_only cues are dispatcher-context information; they do not by themselves measure an incident (see risk_scoring).
_COVERT_STATEMENT_SIGNALS = {"cannot_speak_freely", "someone_listening_or_watching", "act_normal_request", "dont_ask_questions",
                             "refuses_to_explain"}
CONTEXT_ONLY = {"safety_question_avoided", "repeated_evasion", "apparent_other_person_conversation"}


def _cue(name, evidence, detail=None, component="conversation", strength=None, tier=None):
    c = {"cue": name, "component": component, "strength": CUE_STRENGTHS[name] if strength is None else strength,
         "evidence": evidence, "detail": detail}
    if tier or name in CONTEXT_ONLY:
        c["tier"] = tier or "context_only"
    return c


def deterministic_cues(transcript, silence=None):
    """Return ok({...}) with cues lists for conversation and implicit_help."""
    turns = parse_turns(transcript)
    caller_text = " ".join(t["text"] for t in turns if t["role"] == "caller") if turns else (transcript or "")
    t = normalise(caller_text)
    words = t.split()
    n = len(words)
    speech_s = (silence or {}).get("speech_duration_s")
    conv, impl = [], []
    ordinary_report = False

    # ---------- restricted / minimal responses
    if 0 < n <= 3:
        conv.append(_cue("restricted_response", caller_text.strip(), f"only {n} word(s) from the caller"))
    if n and all(w in ASSENT_WORDS for w in words):
        conv.append(_cue("assent_only", caller_text.strip(), "caller used only yes/no/ok-type words"))
    inh = find_terms(t, INHIBITION_TERMS)
    if inh:
        conv.append(_cue("inhibition_terms", ", ".join(inh), "hesitation/inhibition terms (Burns & Moffitt 2014)"))
    non = find_terms(t, NON_ANSWER_TERMS)
    if non:
        conv.append(_cue("non_answer", ", ".join(non)))
    # urgent repetition: same urgent word twice in a row, or 3+ times overall
    reps = set()
    for a, b in zip(words, words[1:]):
        if a == b and a in URGENT_REPEAT_WORDS:
            reps.add(a)
    for w in URGENT_REPEAT_WORDS:
        if words.count(w) >= 3:
            reps.add(w)
    if reps:
        conv.append(_cue("urgent_repetition", ", ".join(sorted(reps))))

    # ---------- implicit help-seeking
    cs = find_terms(t, CANNOT_SPEAK_TERMS)
    if cs:
        impl.append(_cue("cannot_speak_freely", ", ".join(cs), component="implicit_help"))
    cr = find_terms(t, CODED_REQUEST_TERMS)
    if cr:
        impl.append(_cue("coded_request", ", ".join(cr), component="implicit_help", tier="covert_statement"))
    if silence:
        total = silence.get("total_duration_s") or 0
        ratio = silence.get("speech_ratio")
        if total >= 5.0 and ratio is not None and ratio < 0.15:
            impl.append(_cue("silent_call_pattern", f"speech in {ratio*100:.0f}% of a {total:.0f}s call",
                             "caller present but (almost) silent -- UK Silent Solution / protocol SIL-01",
                             component="implicit_help", tier="covert_statement"))

    # ONE contextual analysis (the dedicated detector) is the source of truth for contextual cues. Its deterministic turn
    # analysis is projected here for the CRCS channel; its separate 0-100 score stays a display aid, never its optional LLM.
    if turns:
        shared_turns = [{"speaker": "dispatcher" if x["role"] == "dispatcher" else "caller", "text": x["text"]} for x in turns]
    else:
        shared_turns = [{"speaker": "caller", "text": caller_text}]
    contextual = analyze_contextual_help(shared_turns)
    ordinary_report = bool(contextual.get("ordinary_incident_report"))
    contextual_signals = set(contextual.get("signals") or [])
    contextual_evidence = contextual.get("evidence") or []
    if turns:
        for cue_name in ("safety_question_avoided", "repeated_evasion", "apparent_other_person_conversation"):
            if cue_name in contextual_signals:
                impl.append(_cue(cue_name, contextual_evidence,
                                 "deterministic dispatcher-turn context; no standalone keyword trigger",
                                 component="implicit_help"))

    # Benign errand words ("pizza") become a coded-request cue ONLY with supporting context; otherwise the request stays
    # benign and the suppression is recorded. Same pretext vocabulary as the contextual detector (shared function).
    pre = pretext_hits(caller_text)
    covert_statement = bool(cs) or bool(contextual_signals & _COVERT_STATEMENT_SIGNALS)
    context_support = "benign_pretext_request" in contextual_signals
    suppressed = []
    if pre:
        if covert_statement:
            impl.append(_cue("coded_request", ", ".join(pre), "benign request together with a covert statement", component="implicit_help",
                             tier="covert_statement"))
        elif context_support:
            impl.append(_cue("coded_request", ", ".join(pre),
                             "benign request after a dispatcher question was not answered (contextual only; strength follows the detector)",
                             component="implicit_help", strength=int(round(100 * SIGNAL_WEIGHTS["benign_pretext_request"])), tier="context_only"))
        else:
            suppressed.append({"cue": "coded_request", "evidence": ", ".join(pre),
                               "reason": "benign_request_without_suspicious_context",
                               "detail": "a food / errand word alone is not evidence of covert help"})

    # ---------- question-answer patterns (multi-turn transcripts only)
    if turns:
        qa = qa_patterns(turns)
        conv.extend(qa["cues"])
        qa_status = ok(qa["summary"])
    else:
        qa_status = not_applicable("Single-speaker transcript: no dispatcher questions to pair answers with. "
                                   "Provide 'D:'/'C:' turns to enable question-answer analysis.")
    return ok({
        "caller_word_count": n,
        "speech_duration_s": speech_s,
        "words_per_speech_second": round(n / speech_s, 2) if speech_s else None,
        "multi_turn": bool(turns),
        "conversation_cues": conv,
        "implicit_cues": impl,
        "ordinary_incident_report": ordinary_report,
        "contextual_help": {k: contextual.get(k) for k in ("implicit_help_score", "level", "signals", "evidence", "suppressed",
                                                            "direct_help_affirmation", "ambiguous_help_pattern", "direct_service_affirmation")},
        "suppressed_coded_requests": suppressed,
        "question_answer": qa_status,
    })


def qa_patterns(turns):
    cues, pairs = [], []
    for i, turn in enumerate(turns):
        if turn["role"] == "dispatcher" and "?" in turn["text"]:
            ans = next((t for t in turns[i + 1:i + 2] if t["role"] == "caller"), None)
            pairs.append((turn["text"], ans["text"] if ans else None))
    non_answers = [(q, a) for q, a in pairs if a is None or not normalise(a) or find_terms(normalise(a), NON_ANSWER_TERMS)]
    minimal = [(q, a) for q, a in pairs if a and 0 < len(normalise(a).split()) <= 2]
    qs = [normalise(q) for q, _ in pairs]
    repeated = sorted({q for q in qs if qs.count(q) > 1})
    if non_answers:
        cues.append(_cue("qa_non_answer", f"{len(non_answers)} of {len(pairs)} questions unanswered/non-answered",
                         [{"q": q, "a": a} for q, a in non_answers[:3]]))
    if repeated:
        cues.append(_cue("qa_repeated_question", "; ".join(repeated[:3]), "dispatcher had to repeat a question"))
    if pairs and len(minimal) / len(pairs) >= 0.5:
        cues.append(_cue("qa_minimal_answers", f"{len(minimal)} of {len(pairs)} answers are 1-2 words",
                         [{"q": q, "a": a} for q, a in minimal[:3]]))
    return {"cues": cues, "summary": {"n_questions": len(pairs), "n_non_answers": len(non_answers),
                                      "n_minimal_answers": len(minimal), "repeated_questions": repeated}}


# --------------------------------------------------------------------------
# LLM layer
# --------------------------------------------------------------------------

def _parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip()).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def verify_benign_only(quotes):
    """True when every quote is just an ordinary errand request (pizza, taxi ...) with no covert wording of its own."""
    qs = [str(q) for q in quotes or [] if str(q).strip()]
    return bool(qs) and all(pretext_hits(q) and not find_terms(normalise(q), CANNOT_SPEAK_TERMS) for q in qs)


def verify_quotes(quotes, transcript):
    """Keep only quotes that literally occur in the transcript (normalised)."""
    t = normalise(transcript)
    kept, dropped = [], []
    for q in quotes or []:
        qn = normalise(str(q))
        (kept if qn and qn in t else dropped).append(str(q))
    return kept, dropped


class ConversationAgent:
    def __init__(self, extractor=None):
        """extractor: EmergencyExtractor (its generate_chat() is reused). None -> LLM layer unavailable."""
        self.extractor = extractor

    def llm_cues(self, transcript, max_retries=1):
        if self.extractor is None or not hasattr(self.extractor, "generate_chat"):
            return unavailable("LLM not loaded -- implicit/contradiction/context-change cues from the LLM not run.")
        msgs = [{"role": "system", "content": LLM_CUE_SYSTEM_PROMPT},
                {"role": "user", "content": f'Transcript: "{transcript}"\nJSON:'}]
        raw = self.extractor.generate_chat(msgs, max_new_tokens=250)
        parsed = _parse_json(raw)
        tries = 0
        while parsed is None and tries < max_retries:
            tries += 1
            raw = self.extractor.generate_chat(msgs + [{"role": "user", "content": "Output ONLY the JSON object."}],
                                               max_new_tokens=250)
            parsed = _parse_json(raw)
        if parsed is None:
            return error("LLM cue analysis did not return valid JSON", "LLMParseError", raw_output=raw[:500])
        out = {"raw": parsed}
        for key, qkey in (("implicit_help_seeking", "implicit_quotes"), ("contradiction", "contradiction_quotes"),
                          ("context_change", "context_change_quotes")):
            flagged = bool(parsed.get(key))
            kept, dropped = verify_quotes(parsed.get(qkey), transcript)
            out[key] = {"flagged": flagged, "supported": flagged and bool(kept),
                        "quotes": kept, "unverified_quotes": dropped}
        out["implicit_reason"] = parsed.get("implicit_reason")
        return ok(out)

    def analyze(self, transcript, silence=None, use_llm=True):
        det = deterministic_cues(transcript, silence)
        llm = self.llm_cues(transcript) if use_llm else unavailable("LLM cue analysis disabled")
        conv = list(det["data"]["conversation_cues"])
        impl = list(det["data"]["implicit_cues"])
        suppressed = [dict(x) for x in det["data"].get("suppressed_coded_requests") or []]
        if llm["status"] == "ok":
            d = llm["data"]
            if d["contradiction"]["supported"]:
                conv.append(_cue("contradiction", d["contradiction"]["quotes"], "LLM, quote-verified"))
            if d["context_change"]["supported"]:
                conv.append(_cue("context_change", d["context_change"]["quotes"], "LLM, quote-verified"))
            ih = d["implicit_help_seeking"]
            hard = {c["cue"] for c in impl if c.get("tier") != "context_only"} & {"cannot_speak_freely", "coded_request", "silent_call_pattern"}
            if det["data"].get("ordinary_incident_report") and not hard and (ih["supported"] or ih["flagged"]):
                # the caller openly describes an incident and no covert-cue family fired: an LLM "implicit help" flag
                # here is the accident-as-covert-help false positive, so it is recorded but never scored
                suppressed.append({"cue": "llm_implicit_help", "reason": "ordinary incident report, no covert cue family",
                                   "quotes": ih.get("quotes") or ih.get("unverified_quotes")})
            elif (ih["supported"] and det["data"].get("multi_turn") and verify_benign_only(ih["quotes"]) and not hard
                  and not (set((det["data"].get("contextual_help") or {}).get("signals") or []) & _COVERT_STATEMENT_SIGNALS)):
                # the model flagged a plain food / errand request in a dialogue and the deterministic detector found no covert
                # statement: the quote exists in the transcript, but that does not make a pizza order a call for help
                suppressed.append({"cue": "llm_implicit_help", "reason": "benign_request_without_suspicious_context",
                                   "quotes": ih["quotes"]})
            elif ih["supported"]:
                impl.append(_cue("llm_implicit_help_supported", ih["quotes"], d.get("implicit_reason"),
                                 component="implicit_help"))
            elif ih["flagged"]:
                impl.append(_cue("llm_implicit_help_unsupported", ih["unverified_quotes"],
                                 "LLM flagged it but its quotes are not in the transcript", component="implicit_help"))
        return ok({"deterministic": det["data"], "llm": llm, "conversation_cues": conv, "implicit_cues": impl,
                   "suppressed_cues": suppressed})

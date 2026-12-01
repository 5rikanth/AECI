"""echo.py - remove the agent's own voice from a caller transcript (15 Nov 2026).

With the laptop's speaker and microphone in the same room, a caller turn that starts while the agent is still talking
(push-to-talk pressed early, barge-in, the 0.3 s pre-roll) can begin with the agent's last words, which speech
recognition then writes into the caller's line: "danger right now.", "I didn't catch that.", "enough.".

strip_echo removes the longest OPENING run of caller words that appears word for word in the agent's recent lines.
A short real answer is never removed: a lone "yes" / "no" / "help" stays even though "a yes or a no is enough" contains
it, and a partial strip needs at least two echoed words. Whisper's well-known hallucination on near-silence ("you",
"thank you") is treated as no words when the recogniser itself was unsure.
"""
import re

ANSWER_WORDS = {"yes", "no", "yeah", "yep", "yup", "nope", "nah", "ok", "okay", "help", "please", "haan", "nahi",
                "fire", "police", "ambulance"}
HALLUCINATIONS = {"you", "thank you", "thanks", "thank you very much", "thanks for watching", "bye", "bye bye"}


def _words(s):
    return re.findall(r"[a-z0-9']+", (s or "").lower())


def _in(seq, sub):
    n = len(sub)
    return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def strip_echo(caller_text, agent_lines, confidence=None, max_conf_hallucination=0.6):
    """-> (cleaned_text, removed_text). removed_text is '' when nothing was removed."""
    text = (caller_text or "").strip()
    if not text:
        return text, ""
    cw = _words(text)
    aw = []
    for line in agent_lines or []:
        aw += _words(line)
    if not cw:
        return text, ""
    k = 0
    if aw:
        for n in range(len(cw), 0, -1):
            if _in(aw, cw[:n]):
                k = n
                break
    whole = k == len(cw)
    if whole and not (len(cw) <= 2 and set(cw) <= ANSWER_WORDS):
        removed = text
        text, cw = "", []
    elif not whole and k >= 2 and not set(cw[:k]) <= ANSWER_WORDS:
        # drop the first k words of the original text (keep its own spelling and punctuation for the rest)
        toks = re.findall(r"[A-Za-z0-9']+|[^A-Za-z0-9']+", text)
        seen, cut = 0, len(toks)
        for i, t in enumerate(toks):
            if re.match(r"[A-Za-z0-9']+", t):
                seen += 1
                if seen == k:
                    cut = i + 1
                    break
        removed = "".join(toks[:cut]).strip()
        text = "".join(toks[cut:]).lstrip(" .,;:!?-").strip()
        cw = _words(text)
    else:
        removed = ""
    if text and " ".join(cw) in HALLUCINATIONS and (confidence is None or confidence < max_conf_hallucination):
        removed = (removed + " " + text).strip()
        text = ""
    return text, removed

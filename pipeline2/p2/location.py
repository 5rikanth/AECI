"""
Conversational location step: the ONLY place Pipeline 2 uses speech recognition.

    1. ask "Where are you?"         -> record answer
    2. load ASR, transcribe          -> read the location back: "I heard <X>. Is that right?"
    3. record yes / no, transcribe   -> confirmed, or ask once more (max_attempts)
    4. ALWAYS unload ASR afterwards (try/finally) to give the GPU memory back

ASR = the older project's ASRAgent (Qwen3-ASR Hinglish: English, Hindi and Hinglish).
"""
import re
import time

_LEAD = re.compile(
    r"^\s*(?:(?:uh+|um+|hmm+|okay|ok|so|yes|yeah|hello|hi|please)[,.\s]+)*"
    r"(?:(?:i\s*am|i'?m|we\s*are|we'?re|my\s+(?:location|address)\s+is|the\s+(?:location|address)\s+is|"
    r"location\s+is|address\s+is|this\s+is|it'?s|it\s+is|main|mai|hum|ham)\s+)?"
    r"(?:(?:currently|right\s+now|now)\s+)?(?:(?:at|in|on|near|outside|inside|behind|opposite)\s+)?",
    re.IGNORECASE)
_TRAIL = re.compile(r"(?:[\s,]+(?:please|sir|madam|ma'?am|hai|hoon|hu|hun|pe|par|mein|me|hurry(?:\s+up)?|quickly|quick|fast|"
                    r"come\s+(?:fast|quickly|soon)|help(?:\s+me)?|jaldi(?:\s+aao)?|(?:right\s+)?now))+\s*[.!?,]*\s*$", re.IGNORECASE)

YES = {"yes", "yeah", "yep", "yup", "correct", "right", "exactly", "sure", "haan", "han", "ha", "haa", "ji", "theek",
       "thik", "sahi", "हाँ", "हां", "जी", "सही"}
NO = {"no", "nope", "nah", "wrong", "incorrect", "nahi", "nahin", "nai", "galat", "नहीं", "गलत"}


def extract_location(text):
    """Strip filler around a spoken location. Returns None if nothing meaningful is left."""
    if not text:
        return None
    t = text.strip().strip(" .,!?")
    t = _LEAD.sub("", t, count=1)
    t = re.sub(r"^the\s+", "", t, flags=re.IGNORECASE)
    t = _TRAIL.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" .,!?")
    return t if len(re.sub(r"[^\w]", "", t)) >= 3 else None


_PLACE = re.compile(
    r"\b(?:road|rd|street|st|lane|marg|main|cross|circle|nagar|layout|block|sector|phase|stage|colony|society|"
    r"apartment|apartments|flat|floor|tower|building|house|home|plot|near|opposite|behind|beside|next\s+to|in\s+front|"
    r"station|metro|bus\s*stop|stand|airport|hospital|school|college|university|mall|market|temple|church|mosque|"
    r"park|bridge|junction|signal|highway|village|town|city|district|area|gate|office|hotel|pg|hostel|"
    r"bangalore|bengaluru|delhi|mumbai|chennai|hyderabad|kolkata|pune|gali|chowk|mohalla|bazaar|sadak)\b",
    re.IGNORECASE)
_NOT_PLACE = re.compile(
    r"\b(?:i\s+(?:am|'m)\s+(?:panicking|scared|afraid|hurt|bleeding|dying)|i\s+don'?t\s+know|don'?t\s+know|"
    r"help\s+me|please\s+help|can\s*not|can'?t|i\s+think)\b", re.IGNORECASE)


def looks_like_location(text):
    """Cheap sanity check before reading a 'location' back: a place word, a number (house / PIN), or a short
    proper-noun answer. Rejects long answers that are about the caller's state rather than a place."""
    if not text:
        return False
    words = re.findall(r"[\w\u0900-\u097F']+", text)
    if _PLACE.search(text) or re.search(r"\d", text):
        return not (_NOT_PLACE.search(text) and not _PLACE.search(text))
    if _NOT_PLACE.search(text):
        return False
    return 1 <= len(words) <= 6          # e.g. "Koramangala", "Indiranagar 100 feet" -> short names are allowed


def parse_yes_no(text):
    """-> True / False / None. 'not right' and 'no that's wrong' are no; 'yes that's right' is yes."""
    if not text:
        return None
    words = re.findall(r"[\wऀ-ॿ']+", text.lower())
    if any(w in NO for w in words) or re.search(r"\bnot\s+(?:right|correct)\b", text.lower()):
        return False
    if any(w in YES for w in words):
        return True
    return None


def _text(stage):
    if isinstance(stage, dict) and stage.get("status") == "ok":
        return ((stage.get("data") or {}).get("text") or "").strip()
    return ""


def _vram():
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return round((total - free) / 1e9, 2)
    except Exception:  # noqa: BLE001
        pass
    return None


class LocationStep:
    def __init__(self, asr_factory, speak, listen, max_attempts=2, log=print):
        self.asr_factory, self.speak, self.listen = asr_factory, speak, listen
        self.max_attempts, self.log = max_attempts, log

    def run(self):
        out = {"location": None, "confirmed": False, "attempts": 0, "transcripts": [], "audio": [],
               "asr": {"vram_used_gb_before": _vram()}}
        asr = None
        t0 = time.time()
        try:
            for attempt in range(1, self.max_attempts + 1):
                out["attempts"] = attempt
                self.speak("Please tell me exactly where you are: the address, area or a nearby landmark."
                           if attempt == 1 else "Sorry, please tell me your location again.")
                path = self.listen("location")
                if not path:
                    continue
                out["audio"].append(path)
                if asr is None:
                    t = time.time()
                    asr = self.asr_factory()
                    st = asr.load() if hasattr(asr, "load") else {"status": "ok"}
                    out["asr"]["load_status"] = st.get("status")
                    out["asr"]["load_s"] = round(time.time() - t, 2)
                    out["asr"]["vram_used_gb_loaded"] = _vram()
                    if st.get("status") != "ok":
                        out["asr"]["error"] = st.get("message")
                        self.speak("I could not start speech recognition. Please stay on the line.")
                        break
                said = _text(asr.transcribe(wav_path=path))
                out["transcripts"].append({"step": f"location_{attempt}", "text": said})
                loc = extract_location(said)
                if not loc or not looks_like_location(loc):
                    out["transcripts"][-1]["rejected"] = "did not sound like a location"
                    if loc and out["location"] is None:
                        out["unusable_answer"] = loc
                    continue
                out["location"] = loc
                self.speak(f"I heard: {loc}. Is that correct? Please say yes or no.")
                path2 = self.listen("confirm")
                if path2:
                    out["audio"].append(path2)
                    ans = _text(asr.transcribe(wav_path=path2))
                    out["transcripts"].append({"step": f"confirm_{attempt}", "text": ans})
                    yn = parse_yes_no(ans)
                    if yn is True:
                        out["confirmed"] = True
                        break
                    if yn is None and attempt == self.max_attempts:
                        break           # last attempt: keep the location, marked unconfirmed
                    # "no" or an unclear answer: ask for the location again (max_attempts bounds the loop)
        finally:
            if asr is not None and hasattr(asr, "unload"):
                asr.unload()
                out["asr"]["unloaded"] = True
            out["asr"]["vram_used_gb_after"] = _vram()
            out["elapsed_s"] = round(time.time() - t0, 2)
        if out["location"]:
            self.speak(f"Thank you. Your location is noted as {out['location']}."
                       + ("" if out["confirmed"] else " I will treat it as unconfirmed."))
        else:
            self.speak("I could not get your location. The dispatcher will ask you again; please stay on the line.")
        return out


def make_asr_factory(cfg):
    """Older project's Qwen3-ASR agent; device from config (loaded only for this step)."""
    def factory():
        from .config import add_aeci_to_path
        add_aeci_to_path(cfg)
        from asr_agent import ASRAgent
        dev = cfg.get("location", {}).get("asr_device", "cuda")
        return ASRAgent(token_confidence=True, device="cuda:0" if str(dev).startswith("cuda") else "cpu")
    return factory

"""
implicit_learned.py - the LEARNED implicit / coded-help detector (a fine-tuned roberta-base reading the whole conversation).

Trained by tools/train_implicit_clf.py on synthetic author-written English conversations (label none / possible / covert).
Used by implicit_help_agent.analyze_conversation as one more piece of evidence next to the rules; the rules stay as the fallback.

  * ENGLISH ONLY. Conversations with Devanagari or common romanised Hindi words are skipped (the model was not trained on them
    and flagged ordinary Hindi/Hinglish calls in testing).
  * Runs on CPU by default (about 0.1-0.3 s per conversation) so it does not compete with the language model for VRAM.
  * Model folder: models/implicit_clf (override with AECI_IH_CLF=<folder>; disable with AECI_IH_CLF=off).
  * If the folder, torch or transformers is missing, score() returns None and nothing changes.
  * Never decides anything: it adds weighted evidence, and the human dispatcher decides.
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
LABELS = ("none", "possible", "covert")
_HINDI_WORDS = re.compile(r"\b(?:hai|hain|nahi|nahin|nhi|haan|kya|mujhe|mera|meri|mere|aap|aapko|kahan|kaise|bhai|ji|karo|kijiye|chahiye|"
                          r"ghar|madad|bachao|abhi|bahut|theek|thik|sab|koi|woh|wo|yahan|raha|rahi|rahe|tha|thi)\b", re.I)
_state = {"model": None, "tok": None, "error": None, "tried": False}


def model_dir():
    p = (os.environ.get("AECI_IH_CLF") or "").strip()
    if p.lower() in ("off", "0", "false", "none"):
        return None
    return p or os.path.join(ROOT, "models", "implicit_clf")


def is_english(turns):
    caller = " ".join((t.get("text") or "") for t in turns if not str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent")))
    if re.search(r"[ऀ-ॿ]", " ".join((t.get("text") or "") for t in turns)):
        return False
    return len(_HINDI_WORDS.findall(caller)) == 0


def _load():
    if _state["tried"]:
        return _state["model"] is not None
    _state["tried"] = True
    d = model_dir()
    if not d or not os.path.isfile(os.path.join(d, "config.json")):
        _state["error"] = "model folder not found"
        return False
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(d)
        tok.truncation_side = "left"
        model = AutoModelForSequenceClassification.from_pretrained(d, torch_dtype=torch.float32)
        dev = os.environ.get("AECI_IH_CLF_DEVICE", "cpu")
        model.to(dev).eval()
        _state.update(model=model, tok=tok, torch=torch, dev=dev)
        return True
    except Exception as e:  # noqa: BLE001
        _state["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        return False


def as_text(turns):
    return "\n".join(("Dispatcher: " if str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent")) else "Caller: ") + (t.get("text") or "")
                     for t in turns)


def probs(turns):
    """-> [p_none, p_possible, p_covert] or None when unavailable."""
    if not _load():
        return None
    try:
        torch, tok, model = _state["torch"], _state["tok"], _state["model"]
        enc = tok(as_text(turns), truncation=True, max_length=192, return_tensors="pt").to(_state["dev"])
        with torch.no_grad():
            return [float(x) for x in torch.softmax(model(**enc).logits.float(), -1)[0]]
    except Exception:  # noqa: BLE001
        return None


def to_evidence(p):
    """probabilities -> (weight, label) or None. Weights are hand-set and map onto the existing none/weak/moderate/strong levels."""
    p_none, p_pos, p_cov = p
    if p_cov >= 0.90:
        return 0.70, "covert"
    if p_cov >= 0.60:
        return 0.50, "likely covert"
    if p_pos >= 0.60 and p_pos >= p_cov:
        return 0.25, "possible"
    return None


def score(turns):
    """None when not applicable; else {"probs": [...], "weight": w or None, "label": ...}."""
    if os.environ.get("AECI_IH_CLF", "").lower() in ("off", "0", "false", "none"):
        return None
    has_d = any(str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent")) for t in turns)
    has_c = any(not str(t.get("speaker", "")).lower().startswith(("disp", "oper", "agent")) for t in turns)
    if not (has_d and has_c) or not is_english(turns):
        return None
    p = probs(turns)
    if p is None:
        return None
    ev = to_evidence(p)
    return {"probs": [round(x, 3) for x in p], "weight": ev[0] if ev else None, "label": ev[1] if ev else "none",
            "model": os.path.basename(os.path.normpath(model_dir() or ""))}   # which checkpoint produced this (audit record)

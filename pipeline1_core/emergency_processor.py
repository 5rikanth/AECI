#!/usr/bin/env python3
"""
emergency_processor.py

Standalone Emergency Information Extraction module for the AECI project.

Takes a Hindi/English code-switched (Hinglish) transcript and returns
structured JSON describing the emergency, using a small local instruction-
tuned LLM (prompted, not keyword-matched) for the understanding step.

This module is INDEPENDENT of the Qwen3 ASR pipeline. It does not touch
audio, microphones, or the existing test_hindi_asr.py. It only consumes
transcript strings and returns structured JSON.

Usage:
    python emergency_processor.py            # interactive REPL
    python emergency_processor.py --test      # run built-in test transcripts
    python emergency_processor.py --once "मैं railway station पर हूँ ..."

Environment:
    Does NOT install, upgrade, or downgrade anything. Uses whatever
    torch/transformers/numpy versions are already installed in your
    `indicconformer` conda env. Prints detected versions on startup so
    you can confirm compatibility before it tries to load a model.

Model choice:
    Defaults to Qwen/Qwen2.5-1.5B-Instruct: strong Hindi+English instruction
    following, small enough to run comfortably on a 6GB RTX 3050 in fp16
    (~3GB) or 4-bit (~1.2GB) without touching your existing ASR env.
    Override with --model <hf_repo_id> or the EMERGENCY_MODEL env var if
    you want to try Qwen2.5-3B-Instruct / Qwen3-1.7B-Instruct etc.

No hardcoded keyword rules and no hardcoded translation dictionary are
used anywhere in this file. All understanding is done by the LLM via
prompting; this file only handles I/O, prompt construction, and
JSON parsing/validation of the model's output.
"""

import argparse
import contextlib
import json
import os
import re
import sys
import time

# --------------------------------------------------------------------------
# Environment diagnostics (printed, never acted on automatically)
# --------------------------------------------------------------------------

def print_env_info():
    print("=" * 70)
    print("Environment check")
    print("=" * 70)
    print(f"Python:       {sys.version.split()[0]}")
    try:
        import torch
        print(f"Torch:        {torch.__version__}")
        cuda_ok = torch.cuda.is_available()
        print(f"CUDA avail:   {cuda_ok}")
        if cuda_ok:
            print(f"GPU:          {torch.cuda.get_device_name(0)}")
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            free_b, total_b = torch.cuda.mem_get_info()
            print(f"VRAM total:   {total_gb:.2f} GB")
            print(f"VRAM free:    {free_b/1e9:.2f} GB (before model load)")
    except ImportError:
        print("Torch:        NOT INSTALLED")
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except ImportError:
        print("Transformers: NOT INSTALLED")
    try:
        import numpy
        print(f"NumPy:        {numpy.__version__}")
    except ImportError:
        print("NumPy:        NOT INSTALLED")
    try:
        import bitsandbytes
        print(f"bitsandbytes: {bitsandbytes.__version__}")
    except ImportError:
        print("bitsandbytes: not installed (4-bit quantization unavailable)")
    print("=" * 70)


# --------------------------------------------------------------------------
# Schema / prompt construction
# --------------------------------------------------------------------------

REQUIRED_FIELDS = [
    "emergency_type",
    "severity",
    "required_service",
    "location",
    "injuries",
    "people_involved",
    "additional_information",
]

EMERGENCY_TYPES = [
    "accident", "medical_emergency", "fire", "personal_safety",
    "police_security", "missing_person", "trapped_person",
    "other", "unknown",
]
SERVICES = ["ambulance", "police", "fire_brigade", "rescue", "multiple", "unknown"]
SEVERITIES = ["low", "medium", "high", "critical", "unknown"]

CONCRETE_SERVICES = ["ambulance", "police", "fire_brigade", "rescue"]
EXTRACT_MAX_NEW_TOKENS = int(os.environ.get("AECI_EXTRACT_MAX_NEW_TOKENS", "700"))

_PROMPT_RULES = f"""You are an emergency-call information extraction assistant for an \
academic prototype. You read a single caller transcript, which may mix Hindi \
(Devanagari script) and English (Latin script) in the same sentence \
(Hinglish / code-switching), and you extract ONLY what the caller actually \
stated into a fixed JSON schema. The transcript comes from speech recognition, \
so some words may be misspelled or garbled.

Rules you must follow exactly:
1. Understand the transcript as natural Hindi/English code-switched speech. \
Do not require or expect any fixed keywords.
2. Extract information ONLY if it is actually present in the transcript. \
Never guess, infer beyond what is said, or invent people, injuries or details.
3. If a field is not mentioned, set it to null (location/injuries/\
people_involved/additional_information), "unknown" (emergency_type, severity, \
required_service) or [] (affected_people, required_services).
4. severity reflects how urgent/serious the situation sounds FROM WHAT WAS \
SAID. If you cannot tell, use "unknown".
5. The CALLER is the person speaking. People the caller reports about (a man, \
a woman, a friend, a child...) are SEPARATE people. Describe a reported person \
as that person. Set is_caller to true ONLY when the caller says the harm or \
danger is to themselves (for example "मुझे चोट लगी है", "I am trapped") and \
quote those words in caller_evidence. If it is not clear, set is_caller to \
false or null. Never use "caller" for a person the caller is reporting about.
6. affected_people has one entry per affected person or group. Every symptom \
or condition the caller states for that person is its own item in conditions: \
list each one separately, count the symptoms in each sentence and do not skip \
any. Keep the caller's meaning exactly: never merge two symptoms, never replace \
a symptom with a different one (chest pain stays chest pain), and never add a \
symptom that was not said. Clauses joined by "and"/"और" keep describing the \
same person unless a new person is introduced; in that case set "attribution" \
to "stated". If it is genuinely unclear which person a symptom belongs to, \
still list it but set "attribution" to "uncertain" instead of guessing. \
Symptoms of the people belong in conditions, NOT in additional_information. \
affected_people has ONE entry per individual human: a head-count ("two people", \
"total three") is NOT a person entry. A vehicle (car, van, bus, bike...) is \
NEVER a person: list vehicles in "vehicles". Being inside a damaged vehicle, \
being trapped, or being a child does NOT mean a person is injured; if nothing \
was said about injury, leave conditions empty.
7. Every person, condition, entrapment and service needs "evidence": the exact \
words copied ONLY from Caller lines (never from Dispatcher lines) in the \
transcript (same script and spelling) that support it. The evidence must \
actually MEAN the condition or service. If you cannot copy supporting words, \
leave that item out.
8. possibly_trapped: set it (with evidence) only if the wording suggests the \
person is trapped, stuck or pinned. Speech recognition may garble the word, so \
if the wording plausibly means this, set it and quote the words as heard. \
Otherwise null.
9. required_services lists EVERY service the transcript supports, from \
{CONCRETE_SERVICES}: fire_brigade only for a fire or explosion the caller states \
(smoke alone, or a caller who is unsure about fire, is NOT a fire service); \
ambulance for people with medical conditions or injuries; police for crime or \
threats; rescue for trapped people or collapse. List several when several \
apply. Use [] when no service is needed.
10. required_service must be the single service when required_services has \
one entry, "multiple" when it has two or more, "unknown" when it is empty.
11. people_involved and injuries are short summaries of affected_people \
(people_involved names the affected people, NOT the caller unless is_caller is \
true). additional_information holds only what happened and the hazards (blast, \
smoke, glass breaking...); do not describe anyone's symptoms there. location is \
the place exactly as described, keeping every place word the caller said \
(building, basement, floor, road...) and translating each word faithfully: \
"बेसमेंट" is "basement", not a shortened or different word.
12. A normal conversation with no emergency: emergency_type "unknown", \
severity "unknown", everything else null or [].
13. The transcript may be a conversation. Lines starting with "Dispatcher:" are \
questions from the dispatcher and give context to the caller's short answers \
(for example "yes"); they are not facts. Lines starting with "Caller:" are the \
caller's statements. Extract the facts from the whole conversation and keep \
facts stated in earlier lines.
14. Output VALID JSON ONLY. No markdown fences, no explanation.

The JSON object must have exactly these keys:
- "emergency_type": one of {EMERGENCY_TYPES}
- "severity": one of {SEVERITIES}
- "required_service": one of {SERVICES}
- "location": string or null
- "injuries": string or null
- "people_involved": string or null
- "additional_information": string or null
- "affected_people": list of {{"description": str, "evidence": str, "is_caller": true|false|null, \
"caller_evidence": str|null, "conditions": [{{"condition": str, "evidence": str, "attribution": "stated"|"uncertain"}}], \
"possibly_trapped": {{"evidence": str}}|null}}
- "required_services": list of {{"service": one of {CONCRETE_SERVICES}, "reason": str, "evidence": str}}
- "vehicles": list of {{"type": str, "evidence": str}} (cars, vans, bikes... never people; [] if none)

Examples:
"""

_EXAMPLES = [
    ("सड़क पर एक औरत गिर पड़ी है और बेहोश है मैं पास में खड़ा हूँ जल्दी कुछ करो",
     {"emergency_type": "medical_emergency", "severity": "high", "required_service": "ambulance",
      "location": "on the road", "injuries": "one woman: unconscious", "people_involved": "one woman",
      "additional_information": "A woman collapsed on the road; the caller is standing nearby.",
      "affected_people": [{"description": "one woman", "evidence": "एक औरत", "is_caller": False,
                           "caller_evidence": None,
                           "conditions": [{"condition": "unconscious", "evidence": "बेहोश है"}],
                           "possibly_trapped": None}],
      "required_services": [{"service": "ambulance", "reason": "unconscious person", "evidence": "बेहोश है"}]}),
    ("मैं railway station पर हूँ मुझे कोई follow कर रहा है",
     {"emergency_type": "personal_safety", "severity": "high", "required_service": "police",
      "location": "railway station", "injuries": None, "people_involved": "the caller",
      "additional_information": "Caller reports being followed.",
      "affected_people": [{"description": "the caller", "evidence": "मुझे कोई follow कर रहा है", "is_caller": True,
                           "caller_evidence": "मुझे कोई follow कर रहा है",
                           "conditions": [{"condition": "being followed", "evidence": "मुझे कोई follow कर रहा है"}],
                           "possibly_trapped": None}],
      "required_services": [{"service": "police", "reason": "caller is being followed",
                             "evidence": "मुझे कोई follow कर रहा है"}]}),
    ("factory के godown में आग लग गई है धुआँ फैल रहा है अभी कोई अंदर नहीं है",
     {"emergency_type": "fire", "severity": "high", "required_service": "fire_brigade",
      "location": "factory godown", "injuries": None, "people_involved": None,
      "additional_information": "Fire in the godown with spreading smoke; nobody reported inside.",
      "affected_people": [],
      "required_services": [{"service": "fire_brigade", "reason": "fire and smoke", "evidence": "आग लग गई है"}]}),
    ("गोदाम में आग लगी है और एक लड़का जल गया है सांस नहीं ले पा रहा मैं बाहर खड़ा हूँ",
     {"emergency_type": "fire", "severity": "critical", "required_service": "multiple",
      "location": "godown", "injuries": "one boy: burned; unable to breathe", "people_involved": "one boy",
      "additional_information": "Fire in the godown; the caller is outside.",
      "affected_people": [{"description": "one boy", "evidence": "एक लड़का", "is_caller": False,
                           "caller_evidence": None,
                           "conditions": [{"condition": "burned", "evidence": "जल गया है"},
                                          {"condition": "unable to breathe", "evidence": "सांस नहीं ले पा रहा"}],
                           "possibly_trapped": None}],
      "required_services": [{"service": "fire_brigade", "reason": "fire", "evidence": "आग लगी है"},
                            {"service": "ambulance", "reason": "burned person", "evidence": "जल गया है"}]}),
    ("मेरे दादा जी को उल्टी हो रही है और पेट में बहुत दर्द है हम घर पर हैं",
     {"emergency_type": "medical_emergency", "severity": "medium", "required_service": "ambulance",
      "location": "at home", "injuries": "caller's grandfather: vomiting; severe stomach pain",
      "people_involved": "caller's grandfather", "additional_information": None,
      "affected_people": [{"description": "caller's grandfather", "evidence": "दादा जी", "is_caller": False,
                           "caller_evidence": None,
                           "conditions": [{"condition": "vomiting", "evidence": "उल्टी हो रही है",
                                           "attribution": "stated"},
                                          {"condition": "severe stomach pain", "evidence": "पेट में बहुत दर्द है",
                                           "attribution": "stated"}],
                           "possibly_trapped": None}],
      "required_services": [{"service": "ambulance", "reason": "vomiting and severe pain",
                             "evidence": "पेट में बहुत दर्द है"}]}),
    ("hello कल की meeting कितने बजे है",
     {"emergency_type": "unknown", "severity": "unknown", "required_service": "unknown", "location": None,
      "injuries": None, "people_involved": None, "additional_information": None,
      "affected_people": [], "required_services": []}),
]


def _build_system_prompt():
    parts = [_PROMPT_RULES]
    for transcript, obj in _EXAMPLES:
        parts.append(f'Transcript: "{transcript}"\nJSON: {json.dumps(obj, ensure_ascii=False)}\n')
    parts.append("Now process the next transcript the same way. Output ONLY the JSON object.\n")
    return "\n".join(parts)


SYSTEM_PROMPT = _build_system_prompt()


def build_messages(transcript: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Transcript: "{transcript}"\nJSON:'},
    ]


# --------------------------------------------------------------------------
# Model wrapper
# --------------------------------------------------------------------------

class EmergencyExtractor:
    def __init__(self, model_name: str, use_4bit: bool = False, device: str = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            print("WARNING: CUDA not available — running on CPU will be slow.")

        print(f"Loading tokenizer/model: {model_name} (this can take a while on first run)")
        t0 = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        load_kwargs = {}
        if use_4bit and self.device == "cuda":
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
                load_kwargs["device_map"] = "auto"
                print("Using 4-bit quantization (bitsandbytes).")
            except ImportError:
                print("bitsandbytes not available — falling back to fp16, no quantization.")
                use_4bit = False

        if not use_4bit:
            load_kwargs["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32
            load_kwargs["device_map"] = "auto" if self.device == "cuda" else None

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if load_kwargs.get("device_map") is None and self.device == "cpu":
            self.model.to(self.device)
        self.model.eval()

        # Set by ServiceAgent when it attaches the service LoRA. PEFT injects
        # LoRA layers INTO this same model object, so without disabling the
        # adapter every extractor call would silently run through the
        # service-recommender LoRA (verified with a tiny Qwen2 + LoRA test).
        self._adapter_host = None

        print(f"Model loaded in {time.time() - t0:.1f}s on {self.device}.")
        if self.device == "cuda":
            free_b, total_b = torch.cuda.mem_get_info()
            print(f"VRAM free after load: {free_b/1e9:.2f} GB / {total_b/1e9:.2f} GB")

    def base_model_context(self):
        """Context manager: run the plain base model (LoRA disabled if attached)."""
        if self._adapter_host is not None and hasattr(self._adapter_host, "disable_adapter"):
            return self._adapter_host.disable_adapter()
        return contextlib.nullcontext()

    def generate_chat(self, messages, max_new_tokens=300) -> str:
        """Greedy generation on the BASE model for any chat prompt. Used by the
        extractor and by the conversational-cue agent (same loaded model, no
        second LLM in VRAM)."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad(), self.base_model_context():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _generate(self, transcript: str, retry_note: str = None) -> str:
        messages = build_messages(transcript)
        if retry_note:
            messages.append({"role": "user", "content": retry_note})
        return self.generate_chat(messages, max_new_tokens=EXTRACT_MAX_NEW_TOKENS)

    def extract(self, transcript: str, max_retries: int = 2) -> dict:
        raw = self._generate(transcript)
        parsed = _try_parse_json(raw)

        attempt = 0
        while parsed is None and attempt < max_retries:
            attempt += 1
            raw = self._generate(
                transcript,
                retry_note=(
                    "Your previous output was not valid JSON. Output ONLY a single "
                    "valid JSON object with exactly the required keys, nothing else."
                ),
            )
            parsed = _try_parse_json(raw)

        if parsed is None:
            return {
                "emergency_type": "unknown",
                "severity": "unknown",
                "required_service": "unknown",
                "location": None,
                "injuries": None,
                "people_involved": None,
                "additional_information": None,
                "_parse_error": True,
                "_raw_model_output": raw,
            }

        return _normalize(parsed, transcript)


# --------------------------------------------------------------------------
# JSON parsing / validation helpers
# --------------------------------------------------------------------------

def _try_parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _norm_text(text):
    """Same normalisation rule as conversation_agent.normalise (kept local so this module stays standalone)."""
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"[^\w\s'ऀ-ॿ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _evidence_supported(evidence, transcript_norm):
    """Is the model's quoted `evidence` really in the transcript? Exact (normalised) substring, or for longer
    quotes, at least 75% of its words present (tolerates one copied-wrong word). No keyword lists are used."""
    e = _norm_text(evidence if isinstance(evidence, str) else "")
    if not e:
        return False
    if e in transcript_norm:
        return True
    words = e.split()
    if len(words) < 3:
        return False
    have = set(transcript_norm.split())
    return sum(w in have for w in words) / len(words) >= 0.75


def _clean_str(value):
    if isinstance(value, str):
        value = value.strip()
        return value if value and value.lower() not in ("null", "none") else None
    return None


def _service_name(value):
    v = _clean_str(value)
    return v.lower().replace(" ", "_") if v else None


def _structured_people(parsed, tnorm):
    """affected_people with every claim checked against the transcript. Unverified claims are KEPT but flagged
    (evidence_verified=False) so the dispatcher can see them; they never feed the legacy summary fields."""
    def ver(ev):
        return None if tnorm is None else _evidence_supported(ev, tnorm)

    people = []
    for p in (parsed.get("affected_people") or [])[:6]:
        if not isinstance(p, dict):
            continue
        desc = _clean_str(p.get("description"))
        if not desc:
            continue
        pev = _clean_str(p.get("evidence"))
        caller_ev = _clean_str(p.get("caller_evidence"))
        # is_caller is True only when the caller's own words about themselves are verified in the transcript.
        if p.get("is_caller") is True and caller_ev and ver(caller_ev) is not False:
            is_caller = True
        elif p.get("is_caller") is False:
            is_caller = False
        else:
            is_caller = None
        conds = []
        for c in (p.get("conditions") or [])[:6]:
            if isinstance(c, str):
                c = {"condition": c, "evidence": None}
            if not isinstance(c, dict) or not _clean_str(c.get("condition")):
                continue
            cev = _clean_str(c.get("evidence"))
            conds.append({"condition": _clean_str(c.get("condition")), "evidence": cev,
                          "evidence_verified": False if (tnorm is not None and not cev) else ver(cev),
                          "attribution": "uncertain" if _clean_str(c.get("attribution")) == "uncertain" else "stated"})
        trapped = p.get("possibly_trapped")
        if isinstance(trapped, dict) or trapped is True:
            tev = _clean_str(trapped.get("evidence")) if isinstance(trapped, dict) else None
            trapped = {"evidence": tev, "evidence_verified": False if (tnorm is not None and not tev) else ver(tev)}
        else:
            trapped = None
        people.append({"description": desc, "evidence": pev,
                       "evidence_verified": False if (tnorm is not None and not pev) else ver(pev),
                       "is_caller": is_caller, "conditions": conds, "possibly_trapped": trapped})
    return people


def _structured_services(parsed, tnorm):
    out, seen = [], set()
    for s in (parsed.get("required_services") or [])[:6]:
        if isinstance(s, str):
            s = {"service": s}
        if not isinstance(s, dict):
            continue
        name = _service_name(s.get("service"))
        if name not in CONCRETE_SERVICES or name in seen:
            continue
        seen.add(name)
        ev = _clean_str(s.get("evidence"))
        out.append({"service": name, "reason": _clean_str(s.get("reason")), "evidence": ev,
                    "evidence_verified": None if tnorm is None else (_evidence_supported(ev, tnorm) if ev else False)})
    return out


def summarise_people(people):
    """-> (people_involved, injuries, entrapment_note) rebuilt ONLY from transcript-verified entries."""
    trusted = [p for p in people if p["evidence_verified"] is not False]
    names = []
    for p in trusted:
        d = p["description"]
        names.append(d + " (the caller)" if p["is_caller"] and "caller" not in d.lower() else d)
    inj = []
    for p in trusted:
        conds = [c["condition"] + (" (attribution uncertain)" if c.get("attribution") == "uncertain" else "")
                 for c in p["conditions"] if c["evidence_verified"] is not False]
        if conds:
            inj.append(f'{p["description"]}: {"; ".join(conds)}')
    traps = [f'{p["description"]} (stated: "{p["possibly_trapped"]["evidence"]}")' for p in trusted
             if p["possibly_trapped"] and p["possibly_trapped"]["evidence_verified"] is not False
             and p["possibly_trapped"]["evidence"]]
    return ("; ".join(names) or None, "; ".join(inj) or None,
            ("Possible entrapment: " + "; ".join(traps) + ".") if traps else None)


def _normalize(parsed: dict, transcript: str = None) -> dict:
    result = {}
    for field in REQUIRED_FIELDS:
        value = parsed.get(field, None)
        if isinstance(value, str):
            value = value.strip()
            if value.lower() in ("null", "none", ""):
                value = None
        result[field] = value

    # Light normalization of the three enum-ish fields (lowercase/underscore)
    # only when the model's value already resembles the schema — we never
    # overwrite semantic content, only tidy formatting.
    for field in ("emergency_type", "severity", "required_service"):
        if isinstance(result[field], str):
            result[field] = result[field].strip().lower().replace(" ", "_")
        elif result[field] is None:
            result[field] = "unknown"

    # ---- optional structured fields (additive; absent for old-style model output) ----
    tnorm = _norm_text(transcript) if transcript else None
    if isinstance(parsed.get("affected_people"), list):
        people = _structured_people(parsed, tnorm)
        result["affected_people"] = people
        result["people_involved"], result["injuries"], trap_note = summarise_people(people)
        if trap_note:
            result["additional_information"] = (f'{result["additional_information"]} {trap_note}'
                                                if result["additional_information"] else trap_note)
    if isinstance(parsed.get("vehicles"), list):
        # vehicles are proposed by the model; incident_facts verifies them against caller turns downstream
        result["vehicles"] = [{"type": str(v.get("type")).strip(), "evidence": v.get("evidence")}
                              for v in parsed["vehicles"] if isinstance(v, dict) and v.get("type")][:4]
    if isinstance(parsed.get("required_services"), list):
        services = _structured_services(parsed, tnorm)
        result["required_services"] = services
        if len(services) >= 2:
            result["required_service"] = "multiple"
        elif len(services) == 1:
            result["required_service"] = services[0]["service"]

    return result


# --------------------------------------------------------------------------
# Test transcripts (data only — not logic; used to sanity-check the model)
# --------------------------------------------------------------------------

TEST_TRANSCRIPTS = [
    "मेरा accident हो गया है please ambulance bhejo",
    "मुझे police ki help chahiye koi mujhe follow kar raha hai",
    "मेरे friend ka accident hua hai hum airport road ke paas hain uske head se bleeding ho rahi hai",
    "मैं railway station पर हूँ मुझे कोई follow कर रहा है",
    "मेरा accident हो गया है मेरे friend को चोट लगी है",
    "ghar mein aag lag gayi hai jaldi fire brigade bhejo",
    "mera bhai ghar se nikla tha subah se wapas nahi aaya",
    "hum ek building ke basement mein phase gaye hain paani bhar raha hai",
    "bas thoda sa sar dard ho raha hai kuch bada nahi",
]


def run_tests(extractor: EmergencyExtractor):
    for i, transcript in enumerate(TEST_TRANSCRIPTS, 1):
        print(f"\n--- Test {i} ---")
        print(f"Transcript: {transcript}")
        t0 = time.time()
        result = extractor.extract(transcript)
        dt = time.time() - t0
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"({dt:.1f}s)")


def repl(extractor: EmergencyExtractor):
    print("\nEnter a Hinglish transcript (or 'quit' to exit):")
    while True:
        try:
            transcript = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if transcript.lower() in ("quit", "exit", "q"):
            break
        if not transcript:
            continue
        t0 = time.time()
        result = extractor.extract(transcript)
        dt = time.time() - t0
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"({dt:.1f}s)")


def main():
    parser = argparse.ArgumentParser(description="Hinglish emergency information extractor")
    parser.add_argument(
        "--model",
        default=os.environ.get("EMERGENCY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        help="HF model repo id (default: Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument("--4bit", dest="use_4bit", action="store_true",
                         help="Load model in 4-bit (requires bitsandbytes)")
    parser.add_argument("--test", action="store_true", help="Run built-in test transcripts")
    parser.add_argument("--once", type=str, default=None,
                         help="Process a single transcript and exit")
    parser.add_argument("--skip-env-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_env_check:
        print_env_info()

    extractor = EmergencyExtractor(args.model, use_4bit=args.use_4bit)

    if args.once:
        result = extractor.extract(args.once)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.test:
        run_tests(extractor)
    else:
        repl(extractor)


if __name__ == "__main__":
    main()

"""
service_agent_enhanced.py

Service Agent with REAL confidence scoring from V2 LoRA model logits.

Instead of taking just the greedy output, we:
1. Generate candidate answers for each service class
2. Score each candidate using the actual model
3. Convert to softmax-normalized probabilities
4. Return service scores alongside the recommendation

CONFIDENCE INTERPRETATION:
- "Model Evidence" scores are NOT calibrated probabilities
- They represent relative model evidence for each service class
- They should NOT be interpreted as "probability the emergency is real"
- Use these as decision support, not as certainty measures
"""

import json
import os
import re
import math

import numpy as np
import torch.nn.functional as F
from peft import PeftModel

from rag_retriever import load_kb, get_context
from service_merge import merge_services


VALID_SERVICES = [
    "ambulance",
    "police",
    "fire_brigade",
    "rescue",
    "multiple",
    "unknown",
]

VALID_SEVERITIES = [
    "low",
    "medium",
    "high",
    "critical",
    "unknown",
]

DEFAULT_ADAPTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "service_recommender_v2_lora")
ADAPTER_PATH = os.environ.get("AECI_V2_ADAPTER", DEFAULT_ADAPTER_PATH)


def resolve_adapter_path(explicit=None):
    """explicit argument > AECI_V2_ADAPTER (read now, not at import) > folder next to this file."""
    return explicit or os.environ.get("AECI_V2_ADAPTER") or DEFAULT_ADAPTER_PATH

SERVICE_SYSTEM_PROMPT = """You are the Service Recommendation component of an
academic emergency-call prototype.

You are given:
1. The original caller transcript (Hinglish, may mix Hindi/English).
2. A structured extraction already produced by another component.
3. A reference protocol note for the relevant emergency category.

Your job is to recommend the emergency service required.

Use the transcript as the primary evidence.

Important service rules:
- ambulance: medical emergency, serious injury, illness, bleeding,
  unconsciousness, breathing difficulty, chest pain, etc.
- police: crime, threats, violence, theft, assault, suspicious activity.
- fire_brigade: active fire, smoke/fire emergency, fire-related danger.
- rescue: trapped, stranded, flood rescue, collapse, debris, vehicle
  entrapment where rescue is the primary need.
- multiple: TWO OR MORE emergency services are clearly required.
- unknown: insufficient information to determine a service.

Do NOT choose multiple merely because another service could theoretically
be useful. Use multiple only when the transcript clearly requires
more than one service.

required_service must be exactly one of:
ambulance, police, fire_brigade, rescue, multiple, unknown.

severity must be exactly one of:
low, medium, high, critical, unknown.

Output VALID JSON ONLY with exactly these keys:

{
  "recommended_service": "...",
  "severity_adjustment": "... or null",
  "reasoning": "one short sentence"
}
"""


LEGACY_EXTRACTION_KEYS = ("emergency_type", "severity", "required_service", "location", "injuries",
                          "people_involved", "additional_information")


def _legacy_view(extraction):
    """The V2 adapter was trained on prompts holding exactly these 7 extraction keys. The extractor now also
    returns structured fields (affected_people, required_services); keep them out of the adapter's prompt so its
    input stays in-distribution. They are still used by merge_services()."""
    return {k: (extraction or {}).get(k) for k in LEGACY_EXTRACTION_KEYS}


def _build_prompt(transcript, extraction, protocol_text):
    return (
        f'Transcript: "{transcript}"\n\n'
        f"Current extraction: "
        f"{json.dumps(extraction, ensure_ascii=False)}\n\n"
        f"Protocol note:\n{protocol_text}\n\n"
        f"JSON:"
    )


def _try_parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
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


class ServiceAgent:
    def __init__(self, extractor, kb_dir=None, adapter_path=None):
        self.extractor = extractor

        # Load knowledge base
        self.kb = load_kb(kb_dir) if kb_dir else load_kb()

        self.adapter_path = resolve_adapter_path(adapter_path)
        if not os.path.isfile(os.path.join(self.adapter_path, "adapter_config.json")):
            raise FileNotFoundError(
                f"Service-recommender LoRA not found: no adapter_config.json in '{self.adapter_path}'. "
                f"Set AECI_V2_ADAPTER to the folder that holds it.")

        # Attach V2 LoRA
        print("\n" + "=" * 70)
        print("LOADING SERVICE RECOMMENDER V2 LoRA")
        print("=" * 70)

        base_model = extractor.model

        self.model = PeftModel.from_pretrained(
            base_model,
            self.adapter_path,
            is_trainable=False,
        )

        self.model.eval()

        # PeftModel.from_pretrained() injects the LoRA layers into `base_model` IN PLACE, and the extractor
        # holds that same object. Register the PeftModel so the extractor disables the adapter for its own
        # calls; without this every extraction silently ran through the service-recommender LoRA
        # (service_agent.py already does this; this enhanced version had lost it).
        extractor._adapter_host = self.model

        self.tokenizer = extractor.tokenizer
        self.torch = extractor.torch

        self.adapter_used = True
        self.adapter_info = self._describe_adapter()
        print("V2 LoRA loaded:")
        print(self.adapter_path)
        print(f"  adapters: {self.adapter_info.get('adapters')}  base: {self.adapter_info.get('base_model')}")
        print("=" * 70)

    def _describe_adapter(self):
        """What PEFT actually loaded (not just what we asked for), so the GUI/results can state it."""
        cfgs = getattr(self.model, "peft_config", None) or {}
        names = list(cfgs)
        first = cfgs[names[0]] if names else None
        return {"path": self.adapter_path, "adapters": names,
                "active": getattr(self.model, "active_adapter", None),
                "base_model": getattr(first, "base_model_name_or_path", None),
                "rank": getattr(first, "r", None)}

    def _generate(self, transcript, extraction, protocol_text):
        messages = [
            {"role": "system", "content": SERVICE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_prompt(transcript, extraction, protocol_text),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _score_candidates(self, transcript, extraction, protocol_text):
        """
        REAL per-class scoring: for each of the 6 service labels compute
        log P(label | prompt) by teacher-forcing against the model's actual
        logits at the JSON value position it is prompted to fill, then
        softmax across the 6. Independent of what _generate() produced.
        (The previous version assigned a fixed 0.8 to whatever was generated
        and split 0.2 evenly over the rest -- a placeholder, not evidence.)
        These are "Model Evidence" scores, NOT calibrated probabilities.
        """
        messages = [
            {"role": "system", "content": SERVICE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_prompt(transcript, extraction, protocol_text)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt += '{"recommended_service": "'
        device = self.model.device
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        raw_scores = {}
        with self.torch.no_grad():
            for service in VALID_SERVICES:
                cont_ids = self.tokenizer(service + '"', add_special_tokens=False,
                                          return_tensors="pt").input_ids.to(device)
                if cont_ids.shape[1] == 0:
                    raw_scores[service] = float("-inf")
                    continue
                full_ids = self.torch.cat([prompt_ids, cont_ids], dim=1)
                logits = self.model(full_ids).logits[0]
                start = prompt_ids.shape[1] - 1
                end = full_ids.shape[1] - 1
                log_probs = F.log_softmax(logits[start:end], dim=-1)
                target = full_ids[0, prompt_ids.shape[1]:]
                raw_scores[service] = float(log_probs[range(len(target)), target].sum().item())
        vals = np.array(list(raw_scores.values()))
        exp = np.exp(vals - vals.max())
        probs = exp / exp.sum()
        return {k: float(p) for k, p in zip(raw_scores, probs)}

    def recommend(
        self,
        transcript: str,
        extraction: dict,
        max_retries: int = 2,
        use_kb: bool = True,
        include_scores: bool = True,
    ) -> dict:
        """
        Recommend emergency service with optional confidence scores.

        Args:
            transcript: caller's speech transcript
            extraction: structured emergency extraction
            max_retries: retries if JSON parsing fails
            use_kb: use knowledge base for context
            include_scores: include service confidence scores

        Returns:
            dict with recommended_service, severity_adjustment, reasoning,
            and optionally service_scores
        """

        emergency_type = extraction.get("emergency_type", "unknown")
        full_extraction = extraction                       # structured fields: used for merging services
        extraction = _legacy_view(extraction)              # what the adapter was trained to read

        # RAG / Knowledge Base
        if use_kb:
            source_category, protocol_text, was_fallback = get_context(
                emergency_type, transcript, self.kb
            )
        else:
            source_category = None
            protocol_text = "(No protocol reference provided.)"
            was_fallback = False

        # Generate recommendation
        raw = self._generate(transcript, extraction, protocol_text)
        parsed = _try_parse_json(raw)

        # Retries if JSON parsing fails
        attempt = 0
        while parsed is None and attempt < max_retries:
            attempt += 1
            raw = self._generate(
                transcript,
                extraction,
                protocol_text
                + "\n\nYour previous reply was not valid JSON. "
                  "Output ONLY the JSON object.",
            )
            parsed = _try_parse_json(raw)

        # Handle parse failure
        if parsed is None:
            fallback = merge_services(full_extraction, "unknown")
            return {
                **fallback,
                "severity_adjustment": None,
                "reasoning": "Service agent could not produce valid JSON.",
                "source_category": source_category,
                "used_fallback_kb_search": was_fallback,
                "service_scores": {svc: 1.0 / len(VALID_SERVICES) for svc in VALID_SERVICES},
                "adapter_used": True, "adapter_path": self.adapter_path, "adapter_label": "unknown",
                "_parse_error": True,
                "_raw_model_output": raw,
            }

        # Parse service
        service = str(parsed.get("recommended_service", "unknown")).strip().lower().replace(" ", "_")
        if service not in VALID_SERVICES:
            service = "unknown"

        # Parse severity adjustment
        sev_adj = parsed.get("severity_adjustment", None)
        if isinstance(sev_adj, str):
            sev_adj = sev_adj.strip().lower().replace(" ", "_")
            if sev_adj in ("null", "none", ""):
                sev_adj = None
            elif sev_adj not in VALID_SEVERITIES:
                sev_adj = None

        # Generate confidence scores
        service_scores = {}
        if include_scores:
            service_scores = self._score_candidates(transcript, extraction, protocol_text)

        # Explicit list of services: adapter label + extractor's required_services (see service_merge.py).
        merged = merge_services(full_extraction, service, service_scores)

        return {
            **merged,                                   # recommended_service (single or "multiple"), recommended_services, service_details
            "adapter_label": service,                   # what the V2 adapter itself answered
            "severity_adjustment": sev_adj,
            "reasoning": parsed.get("reasoning"),
            "source_category": source_category,
            "used_fallback_kb_search": was_fallback,
            "service_scores": service_scores,
            "adapter_used": True,
            "adapter_path": self.adapter_path,
        }

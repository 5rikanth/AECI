"""
service_agent.py

Service Agent: recommends the emergency service (and optionally a severity
correction), grounded in the knowledge_base/ protocol note for the
category, using the SAME base model the EmergencyExtractor already loaded.

Two modes, chosen automatically and always REPORTED in the output:

  adapter_used=True   the trained service-recommender V2 LoRA
                      (aeci_config.SERVICE_LORA_PATH) is attached
  adapter_used=False  the LoRA folder is missing -> prompt-only path, as in
                      the GitHub version (github.com/5rikanth/AECS)

Consolidated from service_agent.py (LoRA) and the GitHub prompt-only
version. service_agent_enhanced.py is retired to legacy/ because its
"service_scores" were hard-coded (0.8 for the chosen service), not model
evidence.

Important fix: PeftModel.from_pretrained() injects LoRA layers into the
base model IN PLACE. The extractor holds a reference to that same model,
so previously every extraction ran through the service LoRA as well.
We register the PeftModel on the extractor (extractor._adapter_host) and
the extractor now disables the adapter for its own calls.
"""

import json
import os
import re

import aeci_config as C
from rag_retriever import load_kb, get_context
from service_merge import merge_services

VALID_SERVICES = ["ambulance", "police", "fire_brigade", "rescue", "multiple", "unknown"]
VALID_SEVERITIES = ["low", "medium", "high", "critical", "unknown"]

ADAPTER_PATH = C.SERVICE_LORA_PATH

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


def _build_prompt(transcript, extraction, protocol_text):
    return (
        f'Transcript: "{transcript}"\n\n'
        f"Current extraction: {json.dumps(extraction, ensure_ascii=False)}\n\n"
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


LEGACY_EXTRACTION_KEYS = ("emergency_type", "severity", "required_service", "location", "injuries",
                          "people_involved", "additional_information")


def _legacy_view(extraction):
    """The V2 adapter was trained on prompts holding exactly these 7 extraction keys; the extractor now also
    returns structured fields (affected_people, required_services). Keep them out of the adapter's prompt so its
    input stays in-distribution; they are still used by merge_services()."""
    return {k: (extraction or {}).get(k) for k in LEGACY_EXTRACTION_KEYS}


class ServiceAgent:
    def __init__(self, extractor, kb_dir=None, adapter_path=None, use_adapter=True):
        self.extractor = extractor
        self.kb = load_kb(kb_dir) if kb_dir else load_kb()
        self.tokenizer = extractor.tokenizer
        self.torch = extractor.torch
        # precedence: explicit argument > AECI_SERVICE_LORA > AECI_V2_ADAPTER > default candidates (read NOW, not at import)
        configured = adapter_path is not None or C.service_lora_is_configured()
        if adapter_path is None:
            adapter_path, _ = C.resolve_service_lora()
        self.adapter_path = adapter_path
        self.adapter_used = False
        self.adapter_note = None

        has_adapter = bool(adapter_path) and os.path.isfile(os.path.join(adapter_path, "adapter_config.json"))
        # an adapter chosen explicitly but missing keeps the established contract (degrade to the prompt-only agent, say so
        # in the note - tests/test_text_agents.py) but is flagged so the GUI can show it as an ERROR, not a quiet warning.
        self.adapter_configured_missing = bool(use_adapter and configured and not has_adapter)
        if use_adapter and has_adapter:
            from peft import PeftModel
            print("=" * 70)
            print(f"LOADING SERVICE RECOMMENDER V2 LoRA: {adapter_path}")
            print("=" * 70)
            self.model = PeftModel.from_pretrained(extractor.model, adapter_path, is_trainable=False)
            self.model.eval()
            extractor._adapter_host = self.model   # extractor disables it for its own calls
            self.adapter_used = True
        else:
            self.model = extractor.model
            self.adapter_note = ("LoRA disabled by caller" if not use_adapter else
                                 (f"The service LoRA was configured explicitly ({adapter_path}) but NO adapter_config.json is there -- "
                                  "running the PROMPT-ONLY service agent instead. Fix AECI_V2_ADAPTER / AECI_SERVICE_LORA / adapter_path. "
                                  if self.adapter_configured_missing else "") +
                                 f"LoRA not found -- using prompt-only service agent. Searched: "
                                 f"{'; '.join(C.service_lora_candidates())}. Set AECI_SERVICE_LORA (or AECI_V2_ADAPTER) "
                                 "to the folder that holds adapter_config.json.")
            print(f"[service_agent] {self.adapter_note}")

    def _generate(self, transcript, extraction, protocol_text):
        messages = [
            {"role": "system", "content": SERVICE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_prompt(transcript, extraction, protocol_text)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
        """Per-class model evidence: log P(label | prompt) by teacher forcing, softmax over the 6 labels. These
        are NOT calibrated probabilities. Used only to name additional individual services when the adapter
        says "multiple" but the extractor named fewer than two (service_merge.py)."""
        import numpy as np
        import torch.nn.functional as F
        messages = [{"role": "system", "content": SERVICE_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_prompt(transcript, extraction, protocol_text)}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt += '{"recommended_service": "'
        device = self.model.device
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        raw = {}
        with self.torch.no_grad():
            for service in VALID_SERVICES:
                cont = self.tokenizer(service + '"', add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                full = self.torch.cat([prompt_ids, cont], dim=1)
                logits = self.model(full).logits[0]
                lp = F.log_softmax(logits[prompt_ids.shape[1] - 1:full.shape[1] - 1], dim=-1)
                target = full[0, prompt_ids.shape[1]:]
                raw[service] = float(lp[range(len(target)), target].sum().item())
        v = np.array(list(raw.values()))
        e = np.exp(v - v.max())
        return {k: float(x) for k, x in zip(raw, e / e.sum())}

    def recommend(self, transcript: str, extraction: dict, max_retries: int = 2, use_kb: bool = True,
                  include_scores: bool = True) -> dict:
        full_extraction = extraction                      # structured fields: used for merging services
        extraction = _legacy_view(extraction)             # what the adapter was trained to read
        emergency_type = extraction.get("emergency_type", "unknown")
        if use_kb:
            source_category, protocol_text, was_fallback = get_context(emergency_type, transcript, self.kb)
        else:
            source_category, protocol_text, was_fallback = None, "(No protocol reference provided.)", False

        raw = self._generate(transcript, extraction, protocol_text)
        parsed = _try_parse_json(raw)
        attempt = 0
        while parsed is None and attempt < max_retries:
            attempt += 1
            raw = self._generate(transcript, extraction, protocol_text
                                 + "\n\nYour previous reply was not valid JSON. Output ONLY the JSON object.")
            parsed = _try_parse_json(raw)

        base = {"source_category": source_category, "used_fallback_kb_search": was_fallback,
                "adapter_used": self.adapter_used, "adapter_path": self.adapter_path if self.adapter_used else None}
        if parsed is None:
            return dict(base, **merge_services(full_extraction, "unknown"), adapter_label="unknown",
                        severity_adjustment=None, reasoning="Service agent could not produce valid JSON.",
                        _parse_error=True, _raw_model_output=raw)

        service = str(parsed.get("recommended_service", "unknown")).strip().lower().replace(" ", "_")
        if service not in VALID_SERVICES:
            service = "unknown"
        sev_adj = parsed.get("severity_adjustment", None)
        if isinstance(sev_adj, str):
            sev_adj = sev_adj.strip().lower().replace(" ", "_")
            if sev_adj in ("null", "none", "") or sev_adj not in VALID_SEVERITIES:
                sev_adj = None
        else:
            sev_adj = None
        scores, score_error = {}, None
        if include_scores and self.adapter_used:    # always: lets the label be checked against the scores
            try:
                scores = self._score_candidates(transcript, extraction, protocol_text)
            except Exception as e:  # noqa: BLE001 -- scoring is optional evidence; recommendation still stands
                score_error = f"{type(e).__name__}: {e}"
        out = dict(base, **merge_services(full_extraction, service, scores), adapter_label=service,
                   severity_adjustment=sev_adj, reasoning=parsed.get("reasoning"))
        if scores:
            out["service_scores"] = scores
            out["adapter_agreement"] = merge_services(full_extraction, service, scores)["adapter_agreement"]
        if score_error:
            out["service_scores_error"] = score_error
        return out

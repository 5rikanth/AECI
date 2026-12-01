"""Service-recommender V2 LoRA (reused from the original AECI project, not retrained).

Base model Qwen/Qwen2.5-1.5B-Instruct (Hugging Face cache) + LoRA adapter (rank 16), trained with TRL SFT to answer
with JSON {"recommended_service": one of VALID_LABELS, "severity_adjustment": ..., "reasoning": ...}.

Inference here:
  * the prompt is built in the adapter's TRAINING format (system prompt, transcript, the 7-key "legacy" extraction,
    protocol note from the same knowledge base) so the input stays in-distribution;
  * ONE greedy generation in the trained output format ('{
  "recommended_service": "...", ...}'); the label is what
    the model wrote, and its confidence is the first-token probability of each label at that step (renormalised over
    the 6 labels; NOT calibrated). Teacher-forced scoring with a '{"recommended_service": "' prefix (as in the
    original project) was found to be off-distribution: it ranked "ambulance" over "fire_brigade" for a kitchen fire
    while the model itself generated "fire_brigade".
Runs on CPU (float32 ~6 GB RAM, ~25 s per call on this laptop; bfloat16 ~3 GB but ~6x slower). Every failure is reported in `status`/`error`, never hidden.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time

log = logging.getLogger(__name__)

VALID_LABELS = ["ambulance", "police", "fire_brigade", "rescue", "multiple", "unknown"]
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = r"C:\AECIfinal\service_recommender_v2_lora\service_recommender_v2_lora"
KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")

# Verbatim from the original project's service_agent.py (the prompt the adapter was trained with).
SYSTEM_PROMPT = """You are the Service Recommendation component of an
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

# our incident types -> knowledge-base category used by the original extractor
KB_CATEGORY = {
    "fire": "fire", "explosion": "fire", "gas_leak": "fire", "accident": "accident", "medical": "medical_emergency",
    "gunfire": "police_security", "violence": "personal_safety", "break_in": "police_security",
    "coded_distress": "domestic_emergency", "trapped": "trapped_person", "unspecified_emergency": "unknown_other",
}


def load_kb() -> dict[str, str]:
    kb = {}
    if os.path.isdir(KB_DIR):
        for f in os.listdir(KB_DIR):
            if f.endswith(".txt"):
                with open(os.path.join(KB_DIR, f), encoding="utf-8") as fh:
                    kb[f[:-4]] = fh.read()
    return kb


def _parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE).strip()
    for cand in (text, (re.search(r"\{.*\}", text, re.DOTALL) or [None])[0] if re.search(r"\{.*\}", text, re.DOTALL)
                 else None):
        if cand:
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                pass
    return None


class LoraServiceModel:
    def __init__(self, adapter_path: str | None = None, base_model: str = BASE_MODEL, threads: int = 8,
                 generate_reasoning: bool = True, dtype: str = "float32", max_new_tokens: int = 60):
        self.adapter_path = adapter_path or os.environ.get("AECI_SERVICE_LORA", DEFAULT_ADAPTER)
        self.base_model = base_model
        self.threads = threads
        self.generate_reasoning = generate_reasoning
        self.dtype = dtype                   # float32 is ~6x faster than bfloat16 on this CPU but needs ~6 GB RAM
        self.max_new_tokens = max_new_tokens
        self.kb = load_kb()
        self.status = "not loaded"          # not loaded | loading | ready | unavailable
        self.error: str | None = None
        self.load_s: float | None = None
        self._model = self._tok = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    def load(self):
        with self._lock:
            if self._model is not None:
                return
            self.status = "loading"
            t = time.time()
            try:
                if not os.path.isfile(os.path.join(self.adapter_path, "adapter_config.json")):
                    raise FileNotFoundError(f"no adapter_config.json in {self.adapter_path}")
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer
                torch.set_num_threads(self.threads)
                self._torch = torch
                self._tok = AutoTokenizer.from_pretrained(self.adapter_path)
                base = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=getattr(torch, self.dtype),
                                                            low_cpu_mem_usage=True, local_files_only=True)
                self._model = PeftModel.from_pretrained(base, self.adapter_path, is_trainable=False).eval()
                self.status, self.load_s = "ready", time.time() - t
                log.info("service LoRA loaded in %.1fs", self.load_s)
            except Exception as e:
                self.status, self.error = "unavailable", f"{type(e).__name__}: {e}"
                self._model = None
                log.error("service LoRA unavailable: %s", self.error)
                raise

    @property
    def ready(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ inference
    def build_prompt(self, transcript: str, extraction: dict, incident_type: str | None) -> tuple[str, str]:
        cat = KB_CATEGORY.get(incident_type or "", "unknown_other")
        note = self.kb.get(cat, "(No protocol reference provided.)")
        user = (f'Transcript: "{transcript}"\n\nCurrent extraction: {json.dumps(extraction, ensure_ascii=False)}\n\n'
                f"Protocol note:\n{note}\n\nJSON:")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        return self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), cat

    def predict(self, transcript: str, extraction: dict, incident_type: str | None) -> dict:
        """One greedy generation in the adapter's trained output format. The label is what the model actually wrote;
        `scores` are the probabilities of each label's first token at the step where the label is written
        (renormalised over the 6 labels - a confidence proxy, not a calibrated probability)."""
        if not self.ready:
            self.load()
        torch = self._torch
        t0 = time.time()
        prompt, cat = self.build_prompt(transcript, extraction, incident_type)
        enc = self._tok(prompt, return_tensors="pt")
        n_in = enc.input_ids.shape[1]
        with self._lock, torch.no_grad():
            g = self._model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                                     repetition_penalty=1.05, pad_token_id=self._tok.eos_token_id,
                                     output_scores=True, return_dict_in_generate=True)
        gen_ids = g.sequences[0][n_in:]
        text = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
        parsed = _parse_json(text)
        label = None
        if parsed:
            label = str(parsed.get("recommended_service", "")).strip().lower().replace(" ", "_")
        if label not in VALID_LABELS:
            m = re.search(r'"recommended_service"\s*:\s*"([a-z_ ]+)', text)
            label = m.group(1).strip().replace(" ", "_") if m and m.group(1).strip() in VALID_LABELS else "unknown"
        scores = self._label_scores(gen_ids, g.scores)
        return {"label": label, "scores": scores,
                "reasoning": (parsed or {}).get("reasoning"),
                "severity_adjustment": (parsed or {}).get("severity_adjustment"),
                "kb_category": cat, "raw_output": text, "parsed_ok": parsed is not None,
                "prompt_tokens": n_in, "latency_s": round(time.time() - t0, 1)}

    def _label_scores(self, gen_ids, step_scores) -> dict:
        """Find the generation step right after 'recommended_service": "' and read each label's first-token prob."""
        import numpy as np
        torch = self._torch
        for i in range(1, len(gen_ids)):
            so_far = self._tok.decode(gen_ids[:i], skip_special_tokens=True)
            if re.search(r'recommended_service"\s*:\s*"$', so_far):
                probs = torch.softmax(step_scores[i][0].float(), -1)
                ctx = so_far
                out = {}
                for lab in VALID_LABELS:
                    base = self._tok(ctx, add_special_tokens=False).input_ids
                    full = self._tok(ctx + lab, add_special_tokens=False).input_ids
                    tok = full[len(base)] if full[:len(base)] == base and len(full) > len(base) else full[-1]
                    out[lab] = float(probs[tok])
                tot = sum(out.values()) or 1.0
                return {k: round(v / tot, 4) for k, v in out.items()}
        return {}

# Victim extraction + multiple service recommendations

## Root causes found by tracing the code
1. `service_agent_enhanced.py` attached the V2 LoRA but never set `extractor._adapter_host`, so every extractor
   LLM call ran *through the service-recommender LoRA* (PEFT injects LoRA layers into the shared model in place).
   `service_agent.py` already had this fix; the enhanced version used by `gui_app_fixed.py` had lost it.
2. The extraction prompt defined `people_involved` with "caller" as its example and both few-shot examples
   were caller/friend cases; there was no reporter-vs-victim distinction and no per-person conditions.
3. Service output was one label from the V2 adapter, which was trained to emit a single class, so
   blast+smoke+unconscious person came out as `fire_brigade` only.

## Files
| file | change |
|---|---|
| `emergency_processor.py` | New prompt (reporter != victim, per-person conditions, entrapment only with wording, evidence quotes); additive fields `affected_people`, `required_services`; every claim checked against the transcript; legacy `people_involved` / `injuries` / `required_service` rebuilt from verified entries only |
| `service_merge.py` (new) | Pure helper: union of the adapter label and the extractor's services, with provenance; `recommended_service` stays a single string ("multiple" when 2+) and `recommended_services` names them |
| `service_agent_enhanced.py` | Registers the adapter on the extractor (leak fix); verifies adapter folder and reports what PEFT loaded; explicit `adapter_path`; returns `recommended_services`, `service_details`, `adapter_label`, `adapter_used`; adapter prompt still gets only the 7 original keys |
| `gui_app_fixed.py` | Shows each service as its own box with its sources/quote, per-person condition rows, "possibly trapped" with the quoted words, "No emergency service recommended" for normal talk; carries the new keys in `final` (display only) |
| `tests/test_victim_services.py` (new) | 25 tests (mocked LLM, real surrounding code, real GUI) |
| `tests/run_victim_service_real_check.py` (new) | Real-model check to run on the GPU machine |

Not changed: `fusion_agent.py`, `risk_scoring.py`, CRCS weights, `gui_app.py`, `implicit_help_agent.py`, SER code,
the follow-up panel, the V2 service prompt (the adapter was trained on it).

## Behaviour notes
- Unverified model claims are kept but flagged (`evidence_verified: false`) and never copied into the
  summary strings. `is_caller` is `true` only when the caller's own quoted words are in the transcript.
- Extraction now generates up to 700 tokens (was 300) because of the structured output. Override with
  `AECI_EXTRACT_MAX_NEW_TOKENS`. Expect extraction to be slower than before.
- A missing adapter folder now raises a clear error instead of a Hugging Face path error.

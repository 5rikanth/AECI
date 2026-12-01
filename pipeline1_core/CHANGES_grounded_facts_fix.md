# AECI — transcript-grounded facts, identity-aware victims, false-positive covert-help fix

Decision support only. A human dispatcher decides. Not production-ready. CRCS is a weighted evidence-strength score, never a probability.

## Root causes (all reproduced on the failing GUI run)
| # | Symptom | Root cause | Fix |
|---|---------|-----------|-----|
| 1 | 6 victim records for a 3-person car; vehicle and head-counts listed as people | `merge_extractions` keyed people by exact lowercase description string, every paraphrase became a new person; nothing filtered vehicles or "two people" | `incident_facts.reconcile_incident`: people keyed by role/slot (driver, front_passenger, rear_passenger, child, caller, witness) with stable ids; vehicles → `vehicle_details`; head-count → `occupant_count` |
| 2 | Fabricated "injured/unconscious" | `_evidence_supported` accepted ≥75 % word overlap anywhere in the WHOLE text incl. dispatcher lines, and never checked meaning | evidence must sit inside ONE caller turn (ordered, gap-tolerant, fuzzy for ASR) AND mean the condition (bilingual concept + negation/uncertainty); else moved to `unverified_claims`. Source turn recorded |
| 3 | `delivery` in "delivery van" = benign pretext | PRETEXT regex | `pretext_hits`: vehicle compounds and crash reports are not pretexts |
| 4 | A descriptive answer counted as "question avoided" | `reply_answers` needed yes/no tokens | substantive scene description (domain words, ≥3 words, no social chat/pretext) is an answer |
| 5 | Stage-2 LLM judge said "strong" for an accident | judge consulted on any weak score | not consulted for an ordinary incident report; judge prompt told accidents/victims/children/trapped are not covert; conversation_agent records (never scores) an LLM implicit flag on ordinary reports |
| 6 | SIL-01 + VIO-DV-01 retrieved for an accident | one cue ⇒ `silent_caller`+`violence` | `rag_retriever.signal_categories`: only real covert cues (cannot_speak_freely, coded_request, silent_call_pattern, repeated_evasion, supported LLM flag) |
| 7 | FIRE-01 (structure fire) from "trapped"/"smoke" | isolated keyword match, dispatcher text included | context gate on CALLER words: confirmed fire/flame/explosion, or smoke in a building/unknown setting; vehicle smoke / "unsure about fire" ⇒ suppressed + audited; caller-stated entrapment ⇒ RES-01 |
| 8 | adapter label `multiple` with scores ambulance 0.94 / multiple 0.05 | label = greedy generation, scores = teacher-forced log-probs, scored only when label=="multiple" | scores always computed; `adapter_agreement` reports the contradiction; `multiple_unresolved` cleared only when the scores single out a service the evidence supports; score-only services flagged `inferred_from_scores_only` |
| 9 | implicit help 68 vs 30 | detector score = 1-∏(1-w) over all signals incl. LLM judge (display-only); CRCS component = max+corroboration over the projected rule cues | explained in `risk_confidence.implicit_help_reconciliation` and in the GUI; the false cue that caused both is removed |
| 10 | Location lost flyover / pillar | last-turn LLM string wins | `aggregate_location` across caller turns, source turn per component, ASR-heard proper nouns kept verbatim + flagged, corrections supersede (history kept), caller position vs incident location |

## Files
New: `incident_facts.py` (pure, no model imports), `tests/test_accident_regression.py` (88 tests), `examples/accident_scenario_corrected.json`.
Modified: `emergency_processor.py` (prompt: one entry per human, vehicles separate, caller-only evidence, fire only if stated; `vehicles` key), `incident_session.py` (grounded merge; caller-only protocol matching; new fields surfaced), `aeci_pipeline.py` (same grounding for single-shot path; signal categories), `implicit_help_agent.py`, `conversation_agent.py`, `rag_retriever.py`, `service_merge.py`, `service_agent.py` (always score), `risk_scoring.py` (`implicit_reconciliation`, no score changes), `gui_app.py` (display of ids/roles/vehicles/prompts/unverified claims/location parts/reconciliation; caption corrected: only auditable rule cues feed CRCS).
Test edit: `tests/test_workflow.py::test_services_do_not_change_without_new_evidence` — the scripted transcript now contains the words the scripted extraction quotes (previously the quotes were in no caller turn, which the new rule correctly rejects). Assertions unchanged.
Backups of every touched original: `_backup_before_grounding_fix/`.

## New / preserved JSON fields
Additive: `vehicle_details`, `occupant_count`, `unverified_claims`, `assessment_prompts`, `hazard_status`, `location_details`, `adapter_agreement`, `implicit_help.ordinary_incident_report`, `risk_confidence.implicit_help_reconciliation`, per-person `id/role/identity_key/source_turn/medical_condition/entrapment_status/superseded_conditions`. All previous fields remain.

## Test results (this sandbox — see limits)
Same environment, original vs fixed: failures identical (16, all environmental: no torch/streamlit/PANNs label file); passed 274 → 362 (+88 new tests in `tests/test_accident_regression.py`; nothing previously passing now fails). Scripted end-to-end through the real `IncidentSession` refresh: 3 people, 0 judge calls, protocols ACC-GEN-01 + RES-01 only, implicit-help 0.
**Not verified here (run on your Windows machine):** the 380 / 2 / 3 baseline, `test_panns_real.py [C]/[G]` (PANNs thresholds untouched), real Qwen extraction on the new prompt, V2 LoRA loading and live scoring, Streamlit GUI behaviour. SER is still "unavailable" (QnAce weights missing) — documented, not faked.

## Known limitations
* Concept lists are bilingual rule-based and finite: unusual phrasings of a symptom are *not* promoted to facts (they stay in `unverified_claims`) — fail-safe, but a real condition can be missed.
* A seat-less "child" is merged into the rear passenger when both exist (children are assumed rear); a second rear adult is not separately modelled.
* Location parser covers pillar/road/flyover/sector/gate/house/cross and "X ke paas/near X"; other place grammar falls back to the model string.
* Services inferred from adapter scores alone are still listed (existing contract) but flagged; they are not caller-grounded.
* Rescue is recommended on caller-stated entrapment; whether to send it is the dispatcher's call (an assessment prompt is also shown).
* The new Qwen prompt rules are untested against the real model.

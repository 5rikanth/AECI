# Emergency service recommendations

## Why recommendations were missing

The conversational agent never had a service-recommendation component. The reasoner (`reasoning/fusion.py`) only set
a yes/no `escalation_recommended` flag, and nothing produced or displayed a service. There was no model call, mapping
or dashboard field to fail, so no exception was being swallowed. The gap was missing functionality, not a crash.

## What exists to reuse

The original project's **service recommender V2 LoRA** (`C:\AECIfinal\service_recommender_v2_lora\service_recommender_v2_lora`,
rank 16 on Qwen/Qwen2.5-1.5B-Instruct, trained with TRL SFT). It was reused as is and **not retrained**.

What inspecting and running it showed:

| Check | Finding |
|---|---|
| Output | ONE label: ambulance / police / fire_brigade / rescue / multiple / unknown, plus a one-sentence reasoning. It cannot express "police, and ambulance if injuries are confirmed" or give per-service reasons. |
| Prior validation | The original project's own report: accuracy never measured (one example checked). |
| Label scoring in the original code | Teacher-forced scoring used the prefix `{"recommended_service": "`, but the adapter writes `{\n  "recommended_service": "`. Off-distribution: for a kitchen fire it ranked *ambulance* 0.74 over *fire_brigade* while the model itself generated *fire_brigade*. Replaced by reading the label the model actually generates, with the first-token probability at that step as a confidence proxy. |
| Speed on this laptop's CPU | bf16 ~160 s per call; **float32 ~22-30 s** (prompt ~1,040 tokens); load ~17 s; ~6 GB RAM. Too slow to run on every turn, so it runs in the background when its inputs change. |
| Reasoning text | **Not grounded**: in the 7 test cases it sometimes mentioned facts the caller never said ("a weapon is mentioned", "unconsciousness", "being alone"). Only its label is used. |

## Design (`aeci_agent/services/`)

* `rules.py`: **transparent rule-based recommendations, always labelled "rule-based"**. Per-service cards
  (Fire and Rescue / Ambulance and EMS / Police) with role (primary, additional, conditional, provisional), reason,
  evidence, confidence (evidence strength, not a probability), priority, missing information and human-confirmation
  status. Gating:
  * no emergency indicated and no alarming sound → no recommendation;
  * not yet confirmed by the caller, or a coded-call question still pending → **clarification needed**, services
    shown only as *provisional*;
  * glass breaking alone → Police *provisional, investigate further*, never assumed to be a crime;
  * gunfire or assault with unknown injuries → Ambulance *conditional: if injuries are confirmed*.
* `lora_model.py`: the reused model (training prompt format, same knowledge-base protocol notes copied from the
  original project). `required_service` is passed as "unknown" so the model is not told the rules' answer; detected
  sounds are given in `additional_information`.
* `engine.py`: combines the two. Rules give the cards immediately. The model runs in a background thread whenever its
  inputs change, and its label is compared with the cards:
  * "rule-based; model agrees" when it names the same service;
  * a real disagreement is shown and flags human review;
  * the model **never creates a card on its own**;
  * model states are always visible: disabled, loading, running, ready, outdated, or unavailable with the error text.
* Integration: `ConversationManager.refresh_services()` runs after every caller turn and acoustic update. The result
  is stored in `IncidentState.service_recommendation`, saved with the session and shown on the dashboard. What the
  agent says is unchanged.

## Results: the 7 required cases (`tools/run_service_cases.py`, `docs/eval/service_cases.md`)

| Case | Rule-based result | V2 LoRA label (first-token conf.) | Agreement |
|---|---|---|---|
| 1 Fire | Fire and Rescue, primary | fire_brigade (0.49) | agrees |
| 2 Road accident + injuries (siren audio) | Ambulance, primary | ambulance (0.83) | agrees |
| 3 Gunshot audio + threat nearby | Police primary; Ambulance conditional (if injuries) | police (0.43) | agrees |
| 4 Glass breaking only | clarification needed; Police *provisional - investigate* | police (0.72) | agrees on service; rules still clarifying |
| 5 Medical (collapse, chest pain) | Ambulance, primary | ambulance (0.59) | agrees |
| 6 Normal pizza order | no service indicated | unknown (0.73) | agrees |
| 7 Pizza call + glass audio | clarification needed (agent asks the coded-call question); Police *provisional* | police (0.72) | agrees on service; rules still clarifying |

7/7 as expected with rules only and with the model. Seven cases are behaviour checks, not an accuracy estimate.

## Limitations

* The rules are hand-written and cover Fire and Rescue, Ambulance/EMS and Police only (no coast guard, disaster or
  animal services). Unusual wording can be missed, as with the NLU.
* The model adds ~25 s of CPU time per update and ~6 GB of RAM; with less free memory, use `dtype: bfloat16`
  (~3 GB, ~6x slower) or switch it off in the sidebar. Rule-based recommendations remain.
* The model's confidence is a first-token probability, not calibrated. Its reasoning text can be hallucinated.
* Recommendations are decision support. Confirmation by a human is recorded only; nothing is contacted or dispatched.

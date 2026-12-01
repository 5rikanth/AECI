# The trained V2 LoRA is now the primary service recommender (11 Nov 2026)

Originals are in `_backup_before_lora_primary_nov11/`. `config/default.yaml` -> `services.primary: rules` restores the
earlier behaviour (rules decide, the LoRA is only a second opinion).

## Why
On the project's independent test (`independent_test_600.jsonl` = 60 distinct sentences, each repeated 10 times;
English / Hindi / Hinglish) the LoRA chose the right service for **47/60**, the rule-based recommender for **38/60**.
The rules found only 3/10 police cases (stalking, "following me", dhamki, domestic violence, forced entry) and missed
floods / trapping. They were better on vague requests ("please send help": unknown 10/10 vs 7/10) and they see
evidence the LoRA does not (sounds, yes/no answers, explicit requests).

## How it works now
1. **The LoRA decides.** Its label comes from the agent's own copy (`services.model`) when that is on, otherwise from
   the bridge, which already runs the same LoRA on the GPU every turn (`agents.service.label` in the older
   assessment) - so it costs no extra memory or time.
2. **Until the first LoRA result arrives** (~25-30 s), or if it is invalid / unavailable / the bridge is down, the
   rule cards are shown and the recommendation says `decided_by: rules fallback - <reason>`.
3. **Safety net:** rules may ADD a service, never remove the LoRA's choice, on hard evidence: the caller asked for it;
   a gunshot or fire-alarm/explosion sound; a weapon mentioned or the threat still nearby; someone not breathing /
   unconscious; injuries confirmed in an answer; the caller said fire/smoke; someone trapped. An added service is
   labelled "rules safety net", explained, and flags human review.
4. **"multiple"**: the services are named from the bridge's merged set, the rule cards and the safety net, and if
   still fewer than two, from the caller's words.
5. **"unknown"**: no service is recommended; rule candidates stay visible as provisional while the agent asks more.
6. If the caller denied an emergency, or a possible coded call is not yet clarified, the LoRA's services are shown as
   provisional (clarification first), as before.
7. Dashboard: "Decided by" under the explanation, card source badges ("V2 LoRA (via bridge, GPU)", "rules safety
   net"), and the model panel shows the LoRA's label and what the rules alone would have chosen.

## Results (text level, no audio; LoRA answers taken from your saved evaluation files)
| Set | LoRA alone | New system |
|---|---|---|
| Independent test, 60 sentences | 47/60 | **51/60** (no sentence lost) |
| Challenge set, 20 sentences (not looked at while building) | 12/20 | **14/20** |

The 60-sentence figure is optimistic: three fixes (naming services for "multiple", Hindi negation after "injury",
safety net trusting only confirmed injuries) were made while looking at those sentences. The challenge set is the
fairer number. Known loss on it: "I cannot tell you whether this is a medical, fire, police or rescue problem" ->
the safety net adds fire because "fire" is not negated.

## Files
`aeci_agent/services/engine.py` (decision logic), `aeci_agent/bridge/link.py` (extra result listeners),
`aeci_agent/engine/live_engine.py` (bridge LoRA label -> recommender), `aeci_agent/nlu/slots.py` (Hindi negation after
the injury word), `dashboard/components.py` (who decided), `config/default.yaml` (`services.primary`),
`tests/test_services_lora_primary.py` (15 tests). Full suite: 195 passed, 19 skipped (audio/model files).

## Not verified here
The live path on the laptop (bridge running the real LoRA during a call). A real older-project result
(`tests/data/older_result_breakin.json`) does carry the fields used (`adapter_used: true`, `label: police`).

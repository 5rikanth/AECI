# AECI final fix: ghost victim, entrapment, service reason, narrative, RES-01, ASR preservation, CRCS v2

**Honest scope.** Everything below was implemented and tested with **unit, mocked and pipeline-level tests** (scripted model outputs
through the real AECI grounding / merge / protocol / scoring / fusion code; the GUI test uses `streamlit.testing` with stub
backends). **No real Qwen, V2 LoRA, PANNs weights or real microphone/GUI run was possible in the build sandbox.** Real-model and real-GUI
validation must be run on your machine (commands at the end). AECI remains decision support; nothing here is a probability or calibrated.

## 1. Root causes (from the real GUI JSON of 4 Nov 2026) and fixes

| # | Observed failure | Root cause | Fix (file) |
|---|---|---|---|
| 1 | 4 people, ghost "P1: one person" | A generic LLM entry with no role slot became `other:one person`; no head-count reconciliation; ids not reused | `incident_facts.reconcile_incident` step 2/4: generic entries (`is_generic_person`) are not kept once identified occupants fill the stated total; surplus unattached entries are dropped and *disclosed*; freed ids are reused so ids stay P1..P3. This is in the **merge**, not a final filter |
| 2 | Entrapment verified in the person and also in `unverified_claims` | `_UNCERTAIN` matched "नहीं पता" anywhere in the clause, so the later "medical condition ... नहीं पता" hedged the entrapment; ASR "बहर" unknown | hedges now apply only within 3 tokens before / 6 after a concept and never inside a *medical-unknown* statement; many entrapment phrasings (incl. ASR variants) added; consistency pass removes any open "trapped" claim for a person with verified entrapment; the entrapment quote is trimmed before the medical-unknown sentence |
| 3 | Ambulance reason "smoke inhalation" | model `reason` text was kept while only the evidence was swapped | reasons are generated from the grounded condition ("Reported forehead bleeding following a vehicle collision"); the model's reason is disclosed in `unverified_claims` if it names an unsupported medical concept; `inhalation` is a medical concept, smoke stays a hazard |
| 4 | "multiple injuries" / "medium severity" prose in `additional_information` | `fusion_agent` appended `Service agent: <reasoning>` | `additional_information` is generated from canonical facts (`build_narrative`); the service agent's text is a separate `service_agent_opinion` field with `validate_narrative` results; rule-based severity untouched |
| 5 | RES-01 missing | `rag_retriever` re-detected "trapped" from raw text with the same polarity bug | retrieval uses reconciled `facts` (and the fixed text check), adds `retrieval_reason`, `retrieval_only: true` (retrieval is not dispatch), de-duplicates; both the session and the single-shot path pass `facts`; single-shot now matches on caller words only (as the session already did) |
| 6 | Vehicle with null evidence; garbled delivery phrase lost; metro-pillar relation shared; no "slightly away"; no witness | vehicle entries with unverified evidence blocked caller-word detection; no uncertain-vehicle handling; relation window overlapped | grounded vehicles only; `delivery_vehicle_unclear` keeps raw ASR words, flagged, never a person; a relation word belongs to one landmark; "silkboard flyover" as heard (flagged); `slightly_away_from_incident`; `caller_role: witness`; `hazard_status.smoke_source` kept verbatim ("बार्नेट") |
| 7 | child's "condition unknown" lost; "breathing difficulty" label rejected | `child` slot popped into `rear_passenger`; label concept patterns | `resolve_slot` alias; explicit medical-unknown capture (`medical_status_unknown`); extra breathing patterns; possessive tokens ("passenger's") |
| 8 | CRCS 39.3 "Weak" for a clearly reported accident | weighted mean mixed evidence, ASR reliability, protocol metadata and zero-valued optional detectors | CRCS v2 (section 3) |

## 2. Files modified
`incident_facts.py`, `rag_retriever.py`, `fusion_agent.py`, `risk_scoring.py`, `aeci_config.py`, `aeci_pipeline.py`, `incident_session.py`, `gui_app.py`,
`tools/evaluate_crcs.py`; new `tests/test_final_fixes.py`, `PERFORMANCE_REPORT.md`, this file, `examples/accident_scenario_final.json`.
Backups of the pre-change files: `_backup_before_crcs_redesign/` (earlier backup directories untouched).

## 3. CRCS v2 - three separate measurements

### 3.1 Incident Evidence Strength (IES)
Meaning: how strongly **grounded, de-duplicated** evidence supports the existence and nature of an incident.
```
IES = 100 x ( 1 - prod_i (1 - s_i) )         over the fact-level evidence ledger   (noisy-OR)
```
* `s_i` = strength of one independent fact (`aeci_config.EVIDENCE_STRENGTH`): incident report 0.40; unconscious / breathing difficulty 0.60;
  burn / inhalation 0.50; fracture, bleeding 0.45; injured 0.35; pain 0.30; trapped 0.50; confirmed fire 0.70; **smoke with fire unconfirmed 0.30**;
  police-type crime/threat need 0.45; other service need 0.35. A hedged statement counts at half strength (`HEDGED_FACTOR`).
* Optional corroboration, only when it exists: PANNs distress/hazard probability x 1.0; whisper / long pause / level jump x 0.5; conversation cues x 0.5; implicit-help cues x 0.5.
* **Ledger and de-duplication.** Each entry has channel, kind, subject, quoted evidence, source turn, strength, effective weight (`s_i / sum s`) and attribution points
  (`IES x s_i / sum s`, summing to IES). Same dedupe key (person + concept) counts once; a *secondary* restatement (service summary, conversational cue) of text already counted is dropped
  and listed in `duplicates_removed`. Protocol retrieval never creates entries.
* **Applicability / missing data.** Each channel is exactly one of: *contributing*, *measured_zero* (ran, nothing found), *unavailable* (could not be measured), *not_applicable*
  (e.g. no audio; implicit help with no covert indicators). Only contributing channels add to IES; the others add nothing **and subtract nothing**: absence is never evidence against an
  ordinary emergency. They are listed in `excluded_components` with the reason. `evidence_coverage` (share of *applicable* channels that could be measured, partial channels fractionally)
  is reported next to the score and never enters it.
* **Bands** (`EVIDENCE_BANDS`): Strong >= 75, Moderate >= 50, Weak >= 25, Insufficient < 25. Why: with this formula a bare report alone = 40 (Weak); a report plus one stated injury = 61-67
  (Moderate); a report plus an injury plus entrapment or a confirmed hazard >= 75 (Strong); below 25 there is no grounded emergency fact. They are wording bands, not decision thresholds, not calibrated.
* **ASR reliability and protocol matching are not evidence** and never appear in IES.

### 3.2 Extraction Confidence (EC)
Meaning: how reliably AECI extracted and attributed the information. `EC = sum(w_k c_k) / sum(w_k over applicable k)` with `fact_confidence` 0.40, `claim_agreement` 0.20,
`identity_stability` 0.15, `location_confidence` 0.15, `consistency` 0.10; components that do not apply (e.g. no location) are excluded and weights renormalised (effective weights shown).
* `fact_confidence`: strength-weighted mean over text facts of `grounding x ASR reliability of that fact's own source turn` (turn-level mean token probability; call-level only as a labelled
  fallback; typed text = no ASR, factor 1). Poor ASR therefore lowers only the facts from that turn.
* `claim_agreement`: extracted claims that survived grounding vs. rejected as unsupported. `identity_stability`: people with unique ids and caller-quoted evidence.
* `location_confidence`: share of location components not flagged ASR-uncertain - **affects location only, never the injury facts**. `consistency`: disclosed contradictions / corrections.
* Bands (`EXTRACTION_BANDS`): High >= 80, Moderate >= 55, Low < 55. A structural indicator; **not** validated against extraction accuracy.

### 3.3 Severity
The existing rule-based severity, passed through unchanged (`measurements.severity`). It is not derived from, and does not change, IES or EC.

### 3.4 Compatibility
`risk["components"]` (old per-component scores) and `risk["legacy_composite"]` (old weighted mean) are kept; `risk["composite"]` keeps its keys (`name, score, band, evidence_coverage, low_coverage, rows, formula, disclaimer`)
with new meaning plus `version: 2`, `ledger`, `measurements`, `excluded_components`, `duplicates_removed`, `strongest_evidence`, `conflicts_and_unsupported`. Old functions (`compute`, `composite`, `format_table`
for v1 results) behave as before, so the existing scoring tests are unchanged. `not_a_probability: true`, `calibrated: false` are in the output.

### 3.5 GUI
Tiles: *Incident evidence strength* (band + number), *Extraction confidence*, *Severity (rule-based)*, *Measurement coverage*; "Component contributions" now shows the evidence ledger (fact, strength,
share, points, turn, caller words / provenance), channel statuses with exclusions, duplicates counted once, and an expander with extraction-confidence components, per-fact ASR and uncertainty.
Section titles used by the existing GUI tests are unchanged.

## 4. Limitations
Strengths, bands and weights are heuristic priors with documented rationale; there is no labelled dataset to calibrate or validate them. The noisy-OR assumes independent facts (de-duplication reduces,
but cannot remove, correlated evidence). Entrapment / medical-unknown / ASR-variant recognition is pattern-based and will miss unseen phrasings (hence the fallbacks and the unverified-claim audit trail).
`caller_role` and `smoke_source` are lexical. Real-model behaviour is unverified in this build.

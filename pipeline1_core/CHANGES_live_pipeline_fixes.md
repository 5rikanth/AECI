# AECI - targeted live-pipeline bug fixes (Phase 3)

Backups: `_backup_before_live_fixes/` holds the pre-change files; all earlier `_backup_*` folders are untouched.

## Files changed
`incident_facts.py`, `risk_scoring.py`, `fusion_agent.py`, `incident_session.py`, `aeci_pipeline.py`, `rag_retriever.py`, `aeci_config.py`, `gui_app.py`
New: `tests/test_live_fixes.py` (86 tests), this file. Updated: `PERFORMANCE_REPORT.md`.
Existing tests with changed assertions (documented contract changes): `tests/test_accident_regression.py` (fire_status now "unconfirmed" + `fire_status_detail`;
caller-position landmarks no longer in the incident location), `tests/test_final_fixes.py` (metro pillar checked in `caller_position`; `crcs()` helper builds a transcript).

## Root causes and fixes
1. **Injury** - concept matching treated "koi chot lagi hai ya nahi" as a positive mention; "nahi pata ki ... ya nahi" was read as either a negation or nothing.
   Polarity is now present | negated | uncertain, with uncertain kind hedge vs unknown. Unknown-lead frames ("nahi pata ki", "I don't know if") and whether-tails
   ("ya nahi", "or not") yield `medical_unknown`, not `injured`. Quotes are re-read in the caller's full sentence so a truncated model quote cannot smuggle in a fact.
   Entrapment and driver bleeding are preserved. Tests in EN/HI/Hinglish, positive and negative.
2. **Smoke/fire** - smoke or "aag" anywhere implied confirmed fire. Now `smoke`, `flame_observed`, `fire_status` (none/unconfirmed/confirmed) and
   `fire_status_detail` (smoke_only/uncertain/suspected/confirmed) are separate; negation distributes over "ya/or"; smoke origin (position) is separate from cause
   (unknown/stated). FIRE-01 gate and fire-brigade logic use the detail. Explicit flames/confirmed fire still detected.
3. **Caller vs incident location** - sentences where the caller states their own position (first-person + standing verb, not stating the incident) route to
   `caller_position` with relation, components and evidence. If no incident place exists the caller's places appear only as a labelled proxy. Whole flyover names kept.
4. **Typed provenance** - `input_mode` ("typed"/"asr") flows pipeline -> turns -> grounding; typed text is not ASR-flagged and not confidence-penalised. Missing mode stays conservative (ASR).
5. **CRCS/evidence** - ledger entries must pass an independent support check; `non_answer`/`qa_non_answer` cues are shown but not counted; dispatcher turns are
   rejected as evidence; duplicates counted once. IES = 100(1 - prod(1-s_i)); per-item evidence mass -ln(1-s_i), effective weight and attribution points sum exactly to IES;
   leave-one-out drop and `ies_audit` added. Coverage is reported separately from strength. EC agreement counts rejected claims. Severity rules unchanged.
6. **Service consistency** - one overall `agent_agreement` plus `agent_agreement_detail`; unsupported service reasoning (fire/"multiple injuries") flagged inconsistent;
   adapter label no longer overrides grounded services; rescue/fire_brigade appear in `services_to_assess` (not recommendations); opinion kept apart from canonical facts.
7. **Tests** - `tests/test_live_fixes.py` covers every item plus the invariants (3 occupants, ACC-GEN-01 + RES-01 and no FIRE-01, implicit help 0, multi-turn merge, legacy fields, real fire and real injury cases).

## Results (sandbox, UNIT/MOCKED)
Targeted 181 passed (previous two files); 267 with the new file; full 600 passed / 13 failed / 20 skipped (same 13 environmental failures). Windows run not measured.

## Remaining known limitations
- Regex semantics for English/Hindi/Hinglish are heuristic; unseen phrasings can be missed.
- Caller-sentence routing (first-person + "main/hoon") and the proxy fallback are heuristics.
- IES/EC strengths and bands are uncalibrated priors; no labelled validation.
- No validation with real Qwen, V2 LoRA, PANNs or the real GUI; PANNs C/G glass failures unchanged and unverified.
- Windows full-suite result for this package is unmeasured.

## Follow-up: Windows full-suite failure (long_pause in the GUI test)
Windows: 627 passed / 3 failed / 3 skipped; new failure `test_gui_shows_separate_caller_position_unconfirmed_fire_and_agreement_parts` (ledger had an extra `long_pause`).
- **Source of the entry:** `risk_scoring._acoustic_entries` -> `score_acoustic` sub-score `long_pause` from the VAD `silence` stage on the real `A_speech_only.wav` (4 speech segments, longest between-speech pause 2.6 s). It is an acoustic-context entry, not text extraction.
- **Numbers:** mapped score 19.2 (32 x 60% cap), ledger strength 0.096 (x0.5 acoustic_context discount), IES 88.45 -> 89.6 (+1.1).
- **Meaning:** an ordinary pause between phrases; the design allows a capped, discounted supporting cue for pauses the VAD agent calls long (>= 2.0 s), so it was not removed.
- **Source fix (`risk_scoring.py`, `score_acoustic`):** pauses below `LONG_PAUSE_S` (2.0 s) now score 0 (before, anything over 1.0 s scored and could enter the ledger). Caps, discounts, map, PANNs thresholds, severity and CRCS structure unchanged.
- **Tests (`tests/test_live_fixes.py`):** GUI test now requires the four text concepts exactly among text entries and validates acoustic entries separately; new `TestPauseCue` (6 tests): sub-threshold pauses are not cues, 2.6 s is a capped cue (19.2), ledger entry only for a real long pause with strength 0.096, small IES effect, typed-only has no acoustic/long_pause entry and acoustic row `not_applicable`, and unsupported injuries / confirmed fire / non-answer cues still cannot enter the ledger alongside a long pause.
- **Results (sandbox, Silero installed):** failing test passes; module 92 passed; targeted 181 passed (273 with the module); full 615 passed / 4 failed (PANNs checkpoint, environmental) / 20 skipped. Windows re-run not measured.
- Files changed in this follow-up: `risk_scoring.py`, `tests/test_live_fixes.py`, `PERFORMANCE_REPORT.md`, this file.

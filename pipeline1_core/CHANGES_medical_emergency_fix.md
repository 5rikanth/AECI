# AECI - medical-emergency voice extraction fix (Phase 4)

Backups: `_backup_before_medical_fix/` holds the pre-change copies of every changed source file and of `PERFORMANCE_REPORT.md`. All earlier `_backup_*` folders are untouched.
The real JSON of the failing run was not available; the tests use transcripts written from the facts the caller reported (English, Hindi, Hinglish).

## Files changed
`incident_facts.py` (main), `rag_retriever.py`, `risk_scoring.py`, `aeci_config.py`, `fusion_agent.py`, `asr_agent.py`, `aeci_pipeline.py`, `gui_app.py`,
`PERFORMANCE_REPORT.md`. New: `tests/test_medical_emergency.py` (72 tests), `examples/medical_scenario_scripted.json`, this file.
No existing test was edited.

## Root causes and fixes
1. **Patient identification.** People were created only from vehicle roles (driver / passenger / child) or from model entries with caller-verified wording. "An elderly man" matched
   neither, and the model's bare "person" entry was reported as "not found". New `patient_mentions()` creates one stable `patient` record from an explicit age word + person noun
   ("elderly man", "old woman", "ek bujurg aadmi", "बुजुर्ग आदमी") or the word "patient"; a bare "man"/"person" never creates one; "elderly driver" ages the driver instead.
   A model entry that is the same person (or a generic "one person" when exactly one person is identified) maps onto the record instead of becoming a claim or a duplicate.
2. **Structured medical facts.** New typed, evidence-carrying fields per person: `age_group`, `sex`, `symptoms`, `signs` (with location), `consciousness`, `responsiveness`, `breathing`,
   `position`, `onset_events` (fell / collapsed), `medical_history`, `visible_injury`, plus `denied_symptoms` / `symptoms_unknown`. Built by sentence-level `medical_findings()`
   (person = the one named in the sentence, else the last one named in the turn, else the only person; caller-about-themselves sentences are skipped).
   `chest_pain` is its own concept (a symptom): it suppresses generic "pain", is in `CLAIM_CONCEPTS` (can justify an ambulance) but NOT in `INJURY_CONCEPTS`, and is excluded from `injuries`
   (new `symptoms` summary field; legacy fields remain).
3. **Summary.** `incident_setting` counted the negated word "accident" and the word "floor", giving setting "both" and the line "Road/vehicle incident.". Negated road words no longer count; the narrative
   is built field by field from stored facts ("Medical emergency reported by the caller. Elderly man: chest pain; sweating (forehead); conscious; ...").
4. **Service-agent validation.** `validate_narrative` now distinguishes sitting / fell / collapsed: claiming "collapsed" or "fell" needs the caller to have said it; chest pain is validated like any other
   medical claim (supported here, so it is NOT flagged). The same check audits the model's own `additional_information`.
5. **Negated protocol retrieval.** Keyword hits were plain substring matches. A keyword now counts only in a non-negated, non-"I don't know" occurrence within its sentence (the negator window never crosses a sentence).
   "There was no accident" / "no fire" / "accident nahi hua" / "I don't know if there was an accident" do not retrieve ACC-GEN-01 / FIRE-01; MED-GEN-01 remains. Devanagari chest-pain aliases added.
   Also: "no accident" no longer makes the caller "at the incident".
6. **ASR and location.** (a) The model's location is no longer shown when it contains a proper noun the caller was never recorded saying (the model "corrected" the ASR text); it is kept as
   `location_details.model_location_unverified`. Descriptive phrases are used as before. (b) "We are at X" / "X mein hain" places are captured verbatim; ASR-heard ones are flagged unverified, and a phrase containing a
   function word (e.g. "लेकिन उमाल") is marked low-confidence with a "verify with the caller" note. (c) Caller position now also understands "information desk" landmarks and a stated distance ("15 metres from me").
   Nothing is fabricated when the caller did not say it. (d) New `asr.data.completeness` diagnostics separate audio capture vs decoder truncation vs ASR decoding as possible causes (see PERFORMANCE_REPORT 11a).
7. **CRCS.** No scoring formula changed. `chest_pain` has an evidence strength equal to generic pain (0.30; heuristic prior). Unsupported claims never reach the ledger (condition support check) and are counted in EC claim_agreement.
   Scripted replay: IES 58.0 (ledger chest_pain + incident_report, noisy-OR), EC 96.7 (typed; claim_agreement 83.3 because of the rejected "collapsed" claim). Severity rules and PANNs thresholds untouched.
8. **GUI.** Shows the symptoms row, the per-person structured fields, the caller distance, a "verify with the caller" warning for mis-heard places, the unverified model location, and transcript-completeness hints.

## Results (sandbox, Silero installed; UNIT/MOCKED/PIPELINE)
new medical suite 72 passed; existing targeted (accident_regression + final_fixes) 181 passed; test_live_fixes (incl. pause tests) 92 passed; full 686 passed / 4 failed / 20 skipped
(4 = PANNs checkpoint / real-architecture, environmental). Windows run not measured. No real-model, real-voice or real-GUI validation was performed.

## Known limitations
- Patient detection needs an explicit age word or "patient"; "a man has chest pain" (no age) creates no patient record (the symptom is attached only if exactly one person is otherwise identified).
- Sentence-to-person attribution is heuristic (named in sentence, else last named, else the only person); with several unnamed people findings stay unattributed rather than guessed.
- English / Hindi / Hinglish regex vocabulary is limited to the phrasings tested; other words for the same findings are missed (reported as missing, not invented).
- Chest-pain evidence strength (0.30) is a heuristic prior, not calibrated. Severity is the existing rule set and was not changed.
- "collapsed" and "fell" are kept distinct and strict: a caller who says "collapsed" does not by that alone support prose saying "fell" (flagged for the dispatcher).
- The cause of the lost Gate 2 / 15 m sentence in the real recording is undetermined; only the diagnostics to find it were added.
- PANNs real-audio cases C and G (16 kHz glass) are unchanged and unverified. The dispatcher remains the final decision-maker.

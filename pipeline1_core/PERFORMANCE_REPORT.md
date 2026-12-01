# AECI - structured performance and evidence report

Built from the project's "Complete historical metrics and experimental results ledger" (up to 4 Nov 2026) plus the
test runs of this delivery. **Every row carries its source type. Rows from different sources are never merged, averaged or
presented as one experiment.** Anything that cannot be traced to a log is reported as *unavailable*.

Source types: **INT-MEASURED** (measured in the AECI implementation) - **EXT-PUBLISHED** (upstream model card) -
**CONFIG** (threshold / architecture value, not a result) - **UNIT** (unit/regression test) - **MOCKED** (scripted
model outputs through real AECI logic) - **REAL-MODEL** (real Qwen/LoRA/PANNs/ASR run) - **REAL-GUI** (real Streamlit run) -
**HISTORICAL** (older prototype/hardware; superseded).

AECI is decision support. The human dispatcher decides. None of the numbers below is a probability of an emergency.

## 1. Current measured metrics

| Metric | Value | Unit | Test / model / dataset | n | Date / version | Source | Limitation |
|---|---|---|---|---|---|---|---|
| Latest Windows full suite (before this delivery) | 449 passed / 2 failed / 3 skipped | tests | `pytest tests` on user's machine | 454 | 4 Nov 2026 | INT-MEASURED (UNIT/MOCKED) | counts tests, not model quality |
| Latest accident regression suite (before this delivery) | 88 passed | tests | `tests/test_accident_regression.py` | 88 | 4 Nov 2026 | INT-MEASURED (UNIT/MOCKED) | scripted model outputs |
| Qwen2.5-1.5B load time | ~4.0 | s | one real load | 1 | recorded run | REAL-MODEL | single run |
| Free VRAM after Qwen2.5 load | 2.21 (one check) / 0.32 (later full E2E check) of 6.44 GB | GB | RTX 3050 6 GB | 1 each | recorded runs | REAL-MODEL | tight margin; models run sequentially |
| ASR reliability shown in real GUI JSON | 94.6 / 91.4 / 94.1 | 0-100 | mean token probability, three accident outputs | 3 | Oct-Nov 2026 | REAL-GUI | **not** WER, not calibrated |
| Latest GUI service-adapter result | ambulance p=0.9866, label ambulance, consistent | prob. | V2 LoRA, one accident conversation | 1 | 4 Nov 2026 | REAL-GUI | one example, not accuracy |

## 2. Historical measurements (superseded - do not combine with section 1)

| Metric | Value | Source | Note |
|---|---|---|---|
| Single-run sequential latency: ASR 18.55 s, acoustic 5.89 s, text agents 32.15 s, total 56.62 s | seconds | HISTORICAL, REAL-MODEL, 1 run | prototype; not real-time; no repeated-run statistics |
| Earlier CRCS outputs: 39.4, 44.8 (false-positive implicit help), 39.3, 46.2 (acoustic unavailable) | 0-100 | HISTORICAL, REAL-GUI | produced by the **old weighted-mean CRCS**; not comparable to CRCS v2 |
| Earlier E2E CRCS: 40.4 / 53.1 / 51.9 (clips A / G / V) | 0-100 | HISTORICAL | same speech content three ways, not three cases; old design |
| October evaluation: 86 previously passing tests (17 audio I/O, 25 acoustic, 21 text, 16 scoring, 7 E2E+GUI) | tests | HISTORICAL | superseded by the expanded suite |
| Windows baseline before the previous patch | 380 passed / 2 failed / 3 skipped | HISTORICAL | |
| Older hardware note (RTX 3050 Ti 4 GB, 16 GB RAM) | - | HISTORICAL | do not merge with the 6.44 GB measurements |

## 3. Published upstream benchmarks (not AECI measurements)

| Metric | Value | Dataset | Source | Limitation |
|---|---|---|---|---|
| Srota (Qwen3-ASR-0.6B Hinglish) WER | 15.85 % | HiACC conversational test (1,036 utt.) | EXT-PUBLISHED | not emergency speech; jiwer normalisation |
| Srota WER | 35.06 % | OpenSLR-104 test (3,132 utt.) | EXT-PUBLISHED | different domain |
| Base Qwen3-ASR WER | 24.73 % / 50.66 % | HiACC / OpenSLR-104 | EXT-PUBLISHED | |
| Srota adult / child WER | 15.41 % (664) / 16.66 % (372) | HiACC cohorts | EXT-PUBLISHED | |
| PANNs Cnn14 AudioSet mAP | 0.431 | AudioSet, 527 classes | EXT-PUBLISHED | **not** AECI emergency-audio mAP |
| PANNs Cnn14 parameters | 80,753,615 | - | CONFIG/EXT | |

## 4. Configuration and engineering thresholds (CONFIG - not results)

Silero VAD: start p>=0.50, end p<0.35, min speech 250 ms, min silence 100 ms, long pause 2 s, silent call <15 % speech over >=5 s.
dBFS flags: low volume < -35, possible whisper < -45. PANNs: 32 kHz, 2 s windows, 0.5 s hop, 39 retained labels,
glass/shatter/breaking onset 0.20 / offset 0.10, shout/yell onset 0.35. Qwen2.5: FP16, 300 max new tokens, repetition penalty 1.05,
greedy. Service LoRA: rank 16, alpha 32, dropout 0.05, 3 epochs, lr 5e-5, ~18.5 M trainable parameters (~1.2 %).
These are initial engineering values, not statistically calibrated. **CRCS v2 strengths, bands and weights** (`aeci_config.py`)
are likewise heuristic priors (section 8 of `CHANGES_final_crcs_redesign.md`).

## 5. Unit / regression / mocked test results

| Run | Result | Where | Source |
|---|---|---|---|
| This delivery - sandbox, full suite, streamlit installed | **514 passed / 14 failed / 19 skipped** | Linux sandbox, no torch, no PANNs weights | UNIT + MOCKED (+ stubbed-backend GUI AppTest) |
| Phase-1 tree, same sandbox | 421 / 14 / 19 | same | UNIT + MOCKED |
| Original uploaded project, same sandbox | 333 / 14 / 19 | same | UNIT + MOCKED |
| Failure set sandbox old vs new | identical 14 (all `ModuleNotFoundError: torch` / no PANNs data) | | environmental |
| `tests/test_accident_regression.py` | 88 passed | | UNIT + MOCKED |
| `tests/test_final_fixes.py` (new) | 93 passed | | UNIT + MOCKED + pipeline-level |

The sandbox numbers are **not** the Windows numbers and must not be compared with 449/2/3 as if they were the same environment.
The Windows result for this delivery is *not yet measured* (see the commands in the final report).

## 6. Real-model observations (qualitative, REAL-MODEL, no aggregate accuracy)

ASR recognised English, Hindi and Hinglish emergency utterances; Hinglish words sometimes normalised; digital silence blocked by the speech gate;
non-speech glass audio produced the unrelated Hindi text "अब इसे बंद करें" (non-speech hallucination).
V2 LoRA loaded on CUDA (7-scenario check: adapter used for service calls, off for extraction); this proves loading, not classification accuracy.
Qwen extraction: some earlier combined scenarios lost conditions / location words; hallucinated details observed. VAD functional cases (A, V, P, J, F, N, S)
behaved as designed (controlled fixtures, not a naturalistic dataset). PANNs: 32 kHz fixtures separate positives from negatives
(Shatter 0.303, Glass 0.138 vs <=0.001 on negatives); 16 kHz fixtures C and G fail to produce glass/breaking.

## 7. Real GUI observations

Latest real GUI accident run (4 Nov 2026, before this delivery): severity high, ambulance, adapter consistent, implicit help 0/none (correct),
CRCS 39.3 "Weak evidence" (old design). Remaining failures at that time: ghost "one person", trapped claim both verified and unverified,
"smoke inhalation" reason, service prose with "multiple injuries"/"medium severity", RES-01 missing. **This delivery fixes them in code and in
mocked tests; it has NOT been re-run with real Qwen, the real LoRA, real PANNs or the real GUI.**

## 8. Known failures

`tests/test_panns_real.py::test_expected_background_events_found[C]` and `[G]` (16 kHz glass fixtures). Unchanged; thresholds not touched.
Non-speech ASR hallucination on glass audio. 16 kHz master WAV limits PANNs to <=8 kHz information.

## 9. Metrics that remain unmeasured (do not invent)

ASR: internal WER/CER, per-language, emergency-term and location recognition. Extraction: type/severity accuracy, victim/condition precision-recall,
grounding accuracy, hallucination rate. PANNs: AECI precision/recall/F1/FPR/mAP, telephone-bandwidth robustness. VAD: dataset precision/recall,
natural whisper sensitivity. Service recommender: accuracy, macro/weighted F1, confusion matrix, calibration, false-recommendation rates.
Implicit help: precision/recall/F1/FPR on real covert-help calls. RAG: Recall@k, Precision@k, MRR, nDCG, protocol false-positive rate.
**CRCS v2: calibration, ROC-AUC, PR-AUC, sensitivity/specificity, correlation with annotated evidence strength, ablation, band validation.**
System: repeated-run latency (mean/median/p95), streaming latency, throughput, concurrency, long-run stability, operator usability study.
Extraction Confidence in particular is a heuristic structural indicator and has **not** been compared with extraction accuracy.

## What the ledger does and does not justify for CRCS v2

It contains no labelled data that could fit or validate an evidence-strength formula, so no CRCS v2 constant was derived from it.
It does justify two design decisions: (a) ASR reliability is a mean token probability, "not WER and not calibrated", so it is used only to qualify
the facts of its own turn; (b) zero acoustic / implicit-help values in ordinary accidents are expected behaviour, so absence must be neutral.

## 10. Live-pipeline bug-fix phase (Phase 3)

| Run | Result | Where | Source |
|---|---|---|---|
| `tests/test_accident_regression.py` + `tests/test_final_fixes.py` | **181 passed** | Linux sandbox | UNIT + MOCKED |
| Same two files + new `tests/test_live_fixes.py` (86 tests) | **267 passed** | Linux sandbox | UNIT + MOCKED (+ stubbed-backend GUI AppTest) |
| Full suite `pytest tests -q -p no:cacheprovider` | **600 passed / 13 failed / 20 skipped** | Linux sandbox, no torch, no PANNs weights | UNIT + MOCKED |
| Failure set | 11 `test_acoustic` + 2 `test_pipeline`: VAD download HTTP 400 / no PANNs checkpoint | | environmental, unchanged |
| Windows full suite for this delivery | **NOT MEASURED** (expected roughly 628 / 2 / 3 if only the two known PANNs failures remain) | user's machine | - |

Replay of the live accident transcript through the real grounding/scoring/fusion code with scripted model output (MOCKED, not real Qwen/LoRA):
passenger and child medical-unknown (not injured); driver conscious + bleeding forehead; passenger trapped; smoke only -> fire_status unconfirmed,
smoke cause unknown, no FIRE-01; ACC-GEN-01 + RES-01 retrieved; incident location "service road; Silk Board flyover", caller position "opposite
side of the road, near Metro pillar 45"; no ASR flags on typed turns; IES 88.5 over 4 ledger entries, EC 93.3, severity high (unchanged rules);
`agent_agreement` False with detail; rescue and fire_brigade listed as services to ASSESS, not recommended.
These numbers describe one scripted scenario; they are not accuracy measurements and IES/EC remain uncalibrated heuristics.

NOT re-run with real Qwen, the real V2 LoRA, real PANNs or the real Streamlit GUI. PANNs C/G 16 kHz glass failures are unchanged and unverified;
no PANNs threshold was touched.

### 10a. Windows full-suite finding and follow-up (long_pause)

Windows run of the Phase-3 package (user's machine): **627 passed / 3 failed / 3 skipped** (REAL environment, UNIT/MOCKED tests). Failures: PANNs real-audio cases C and G (known, unchanged)
and `tests/test_live_fixes.py::test_gui_shows_separate_caller_position_unconfirmed_fire_and_agreement_parts` (new).

Cause: the GUI test analyses the real `A_speech_only.wav`, so VAD runs and a legitimate `acoustic_context` ledger entry `long_pause` appears next to the four text concepts.
My earlier sandbox pass was an artefact: Silero VAD was not installed there, so the acoustic channel was unavailable. With Silero installed (sandbox, `silero-vad` pip package) I reproduced the failure.

| Quantity (A_speech_only.wav, 17.32 s, REAL VAD, sandbox Silero pip package) | Value |
|---|---|
| VAD speech segments | 4 (0.93-3.71, 4.00-6.91, 9.51-12.38, 12.51-15.87 s); speech ratio 0.688 |
| Between-speech pauses | 0.29 s, **2.60 s** (6.91-9.51), 0.13 s |
| Longest pause / has_long_pause (>= 2.0 s) | 2.6 s / True |
| Mapped cue score | linmap(2.6; 1-6 s) = 32 -> cap 60% = 19.2 |
| Ledger strength | 19.2/100 x acoustic_context discount 0.5 = **0.096** |
| IES effect | text-only 88.45 -> 89.6 (**+1.1 points**) |

Assessment: a 2.6 s gap between two phrases is an ordinary pause, not evidence of distress; the existing design nevertheless treats a pause >= 2.0 s as a capped, discounted supporting cue, and its effect is ~1 IES point.
Source fix: a pause the VAD agent itself does not call long (< `LONG_PAUSE_S` = 2.0 s) previously still scored (from 1.0 s) and could enter the ledger; it now scores 0. Nothing else in the scoring, caps, discounts, PANNs thresholds or severity changed.
GUI test corrected: the four text concepts must be exactly the text-channel entries; acoustic entries are validated separately (supporting kinds only, long_pause only when real VAD data shows >= 2 segments and a pause >= 2.0 s, strength within cap x discount); injured / fire_confirmed / non-answer cues must be absent.
Typed-only tests stay strict (acoustic `not_applicable`, no acoustic or long_pause entry).

| Run (sandbox, Silero installed, UNIT/MOCKED) | Result |
|---|---|
| Previously failing GUI test | 1 passed |
| `tests/test_live_fixes.py` (92 tests, 6 new `TestPauseCue`) | 92 passed |
| `test_accident_regression.py` + `test_final_fixes.py` | 181 passed |
| Those two + `test_live_fixes.py` | 273 passed |
| Full suite | 615 passed / 4 failed / 20 skipped (4 = PANNs checkpoint/real-architecture cases, environmental) |
| Windows after this fix | NOT MEASURED (expected 633 passed / 2 failed / 3 skipped if only PANNs C and G remain) |

Caveat: the sandbox used the Silero pip package; Windows may load Silero via a different route and segment slightly differently. The test therefore validates behaviour (not an exact 2.6 s value).

## 11. Medical-emergency voice extraction fix (Phase 4)

Trigger: a real voice-only single-recording medical call (elderly man, chest pain, sweating, conscious, breathing, sitting on the floor) was classified correctly
(medical emergency, ambulance) but produced `people_involved = null`, `affected_people = []`, a "person not found" claim, the summary "Road/vehicle incident.",
unsupported "collapsed" service prose, ACC-GEN-01 despite "There was no accident", and a mis-heard place name (Lakeview Mall -> "लेकिन उमाल").
The JSON of that run was not available to this phase; the fixtures are written from the facts the caller reported (REAL-VOICE run itself: not re-run).

| Run (sandbox, Silero installed; UNIT / MOCKED / PIPELINE-LEVEL) | Result |
|---|---|
| New `tests/test_medical_emergency.py` (EN, HI, Hinglish; 72 tests incl. 1 stubbed-backend GUI AppTest) | **72 passed** |
| Existing targeted: `test_accident_regression.py` + `test_final_fixes.py` | **181 passed** (unchanged) |
| `tests/test_live_fixes.py` (includes the pause tests) | **92 passed** (unchanged) |
| Full suite | **686 passed / 4 failed / 20 skipped** (the 4 are PANNs checkpoint / real-architecture cases, environmental, same as before) |
| Windows after this fix | **NOT MEASURED** (expected 692 passed / 2 failed / 3 skipped if only PANNs C and G remain) |

Scripted replay of the reported facts (English text, typed; `examples/medical_scenario_scripted.json`): one patient record "Elderly man" (elderly, male) with symptom chest pain,
sign sweating (forehead), consciousness conscious, responsiveness responding, breathing breathing, position sitting on floor, medical history unknown, visible injury none reported;
`injuries` = null, `symptoms` = "Elderly man: chest pain; sweating (forehead)"; summary "Medical emergency reported by the caller. Elderly man: ..."; MED-GEN-01 retrieved, ACC-GEN-01 not;
service prose "collapsed" flagged INCONSISTENT (chest pain not); ledger = chest_pain 0.30 + incident_report 0.40 -> **IES 58.0** (noisy-OR, verified equal to the ledger);
**EC 96.7** with claim_agreement 83.3 (the unsupported "collapsed" claim is counted); severity high (rules untouched).
These numbers belong to ONE scripted typed scenario. They are not comparable with the real voice run's IES 62.3 / EC 65.3 (that run had ASR token confidences,
a different ledger and no patient record) and are not accuracy measurements. The IES went DOWN from the pre-fix ~61 because the ambulance recommendation quoting the same
words as the symptom is now correctly counted once.

Not measured: real Qwen/LoRA/ASR/PANNs behaviour on this call; why the real recording lost the Gate 2 / 15 m sentence (needs that run's `completeness` diagnostics, section below).

### 11a. Where does a missing or garbled transcript detail come from?
The cause for the real recording cannot be decided from code; the pipeline now records evidence for each of the three candidates in `asr.data.completeness`
(shown in the GUI as "Transcript may be incomplete"): `audio_capture` (speech still detected at the very start/end of the recording), `asr_truncation`
(decoder reached `max_new_tokens`), `asr_decoding` (very few words for the amount of detected speech, or >=20% low-probability tokens). Re-run that call and read these hints.
Text is never edited or completed; a missing detail stays missing.

## 12. False-emergency, occupant-count and contextual-help fix (Phase 5)

Trigger: a real voice test (caller wants a pizza for two people; dispatcher "Do you need help?" -> caller "yes ... jaldi karo"; dispatcher "how many people are with you" ->
caller "do logon ke liye pizza chahiye tha") was reported as medical_emergency / High / ambulance (MED-GEN-01), with two invented "Car occupant" records, SIL-01, IES 45.5 / EC 86.3.
The JSON of that run was not available to this phase; the fixtures are written from the conversation quoted in the task, and the extractor / service-agent output is scripted to
reproduce the reported wrong labels (REAL-VOICE run itself: not re-run).

| Run (sandbox, Silero installed; UNIT / MOCKED / PIPELINE-LEVEL) | Result |
|---|---|
| New `tests/test_false_emergency.py` (A food order, B supplied conversation, C covert help, D medical, unit, not-special-cased, 1 stubbed-backend GUI AppTest; 94 tests) | **94 passed** |
| `tests/test_medical_emergency.py` (Phase 4, unchanged) | **72 passed** |
| Existing accident / final-fixes (`test_accident_regression.py` + `test_final_fixes.py`) | **181 passed** (unchanged) |
| `tests/test_live_fixes.py` (pause / live-pipeline tests) | **92 passed** (unchanged) |
| Full suite | **781 passed / 4 failed / 20 skipped** (the 4 are the same PANNs checkpoint / real-architecture cases as before: 3 in `test_acoustic.py`, `test_pipeline.py::test_end_to_end_audio_file`) |
| Windows after this fix | **NOT MEASURED** |

Scripted replay of the supplied conversation (`examples/false_emergency_scenario_scripted.json`, labelled scripted):

| Field | Before (scripted reproduction of the reported output) | After |
|---|---|---|
| emergency_type / severity | medical_emergency / high | unknown / unknown (model proposal kept in `model_proposal`, marked REJECTED) |
| recommended_service | ambulance | unknown; "ambulance" is a `service_suggestion` (requires clarification); adapter score kept in `service_agent_audit` |
| affected_people / occupant_count | 2 x "Car occupant (not yet identified)", vehicle "car" | none; head-count ignored ("for two people" is an errand quantity); vehicle never defaults to car |
| service prose "difficulty breathing" | shown | audit only, marked INCONSISTENT |
| help signal | CRCS coded_request 70 vs detector 0 (conflict) | one adjudication: detector moderate 48 (question avoided + benign errand); CRCS cues safety_question_avoided 30 + coded_request 25 (the detector's weight); `help_assessment` = "Possible ambiguous request for assistance - dispatcher clarification required." |
| the caller's "yes ... jaldi" | lost | preserved in `help_assessment.direct_help_affirmation` (urgent = true), not an incident |
| protocols | MED-GEN-01 + SIL-01 | SIL-01 only (accepted contextual pattern); no MED-GEN-01, ACC-GEN-01 or VIO-DV-01 |
| IES / band | 45.5 | 0.0 Insufficient (the context-only cues are in `non_evidence_cues`, effect on IES none, because nothing grounds an incident) |
| EC | 86.3 (identity stability 100 % on invented people) | 33.3 Low (identity_stability excluded: no people; claim_agreement 0 because the model's ambulance claim was rejected) |
| location | "home" | none; "home" kept as `model_location_unverified` |

These are numbers from ONE scripted typed scenario, not accuracy measurements; they are not comparable with the real run's 45.5 / 86.3 (different inputs, ASR confidences, ledger).
Severity RULES and PANNs thresholds are unchanged: the severity rule is simply not applied when no incident is established (a PANNs distress/hazard event still raises severity as before - tested).

Not measured: real Qwen / LoRA / ASR / PANNs behaviour on this call; the real GUI. Whether the real extractor would produce this exact wrong output on other food orders.


## 13. Panel-review fixes (Phase 6)

Source: an external review of the AECI system (16 issues). Items already fixed in earlier phases were not re-done; the five that were
still real in the code were fixed here. Everything below is UNIT / MOCKED / PIPELINE-LEVEL (stub ASR, stub or Silero VAD, scripted
extractor); **no real Qwen, V2 LoRA, Qwen3-ASR, PANNs, QnAce SER, microphone or real-GUI run was performed.**

| # | Problem (verified in the code before the fix) | Fix | Test class |
|---|---|---|---|
| 1 | "I am a passerby, not a relative" -> caller role `unknown` | `caller_role`: passer-by / bystander / stranger / "not related" / "don't know him" (EN, Hindi, Hinglish) -> `witness` (`relationship=bystander_or_not_related`); "my father / mere pita / मेरे पिता" -> `family_member`; victim wording still wins; dispatcher words never count | `TestCallerRole` |
| 2 | `उसके chest में pain हो रहा है` -> generic `pain`, so the validator said "mentions pain which no caller statement supports" | `chest_pain` patterns for mixed-script "chest में/मे pain/दर्द/तकलीफ", "चेस्ट पेन", "सीने/छाती में ... pain" | `TestMixedScriptMedical` |
| 3 | "Umall ground floor footcourt entrance par hain" -> no location (earlier: "footcourt के entrance") | `venue_phrases` + component type `venue` with `hierarchy` [venue (ASR-uncertain only for the name), floor, area]; a bare floor or one stray area word is not a place | `TestLocationHierarchy` |
| 4 | A caller's "yes" to a specific dispatcher question confirmed nothing | `answer_confirmation`: a bare yes/no to ONE affirmatively-phrased, alternative-free question about a confirmable fact (conscious, breathing, bleeding, chest pain, fire, smoke, ...) becomes caller evidence for exactly that fact, with the question stored (`confirmed_by_answer`); "Do you need help?", "Is anyone hurt?", "A or B?", negated questions, non-adjacent answers confirm nothing | `TestAnswerConfirmation` |
| 5 | ASR invents text on non-speech audio | `asr_guard.py` + pipeline: VAD runs BEFORE ASR (whisper retry at threshold 0.35 on level-normalised audio); no speech -> ASR not run (`no_speech_detected`); ASR hears only speech regions padded 300 ms (original timestamps kept in `pre_asr_vad.regions`); `max_new_tokens` ~ 5 tokens/s of speech + 32; greedy decoding + repetition penalty 1.15; transcript graded afterwards: no VAD speech / impossible speech rate / decoder loop / token limit on a short clip -> `asr_unverified` (text kept and shown, `asr_unverified_text`, excluded from facts, occupant counts and IES; loops collapsed in a COPY `text_deduplicated`); the Silero model is now behind a lock (ASR and acoustic threads share it) | `TestAsrGuardUnits`, `TestAsrPipeline` |

Existing tests that had to change (both are the intended new behaviour, not regressions):
* `test_asr_speech_gate.py::test_incident_session_records_a_silent_turn...` - a stub ASR that returned text although the stub VAD found no speech used to become a caller turn with a warning; it is now `asr_unverified` and is not a caller turn.
* `test_live_fixes.py::test_gui_shows_separate_caller_position...` - the scripted full-dialogue transcript on a short fixture clip is (correctly) an impossible speech rate; that test switches the rate check off, it is about rendering.

| Run (sandbox, Silero installed) | Result |
|---|---|
| New `tests/test_panel_fixes.py` | **112 passed** |
| `tests/test_false_emergency.py` (Phase 5) | **94 passed** (unchanged) |
| `tests/test_medical_emergency.py` (Phase 4) | **72 passed** (unchanged) |
| accident regression + final fixes | **181 passed** (unchanged) |
| `tests/test_live_fixes.py` | **92 passed** (one test adjusted, see above) |
| Full suite | **893 passed / 4 failed / 20 skipped** - the same 4 environmental cases as before (3 `test_acoustic.py` real-architecture cases and `test_pipeline.py::test_end_to_end_audio_file`: PANNs checkpoints / package missing) |
| Windows | **NOT MEASURED** |

### Known limitations (cannot be closed by code; say so to the panel)
* No real-model validation: Qwen extractor, V2 LoRA, service adapter, Qwen3-ASR, PANNs and the GUI with a real microphone were not run here. The Windows run is the first real check.
* QnAce SER weights are missing; SER stays experimental and is never evidence.
* CRCS / IES / EC are heuristic and uncalibrated (hand-set priors, noisy-OR assumes independent evidence). They are decision support, not probabilities.
* The protocol knowledge base has not been reviewed by a certified emergency-dispatch instructor.
* ASR accuracy (Hinglish/Hindi, noise, accents) and speaker diarisation are not benchmarked. The token budget (5 tokens/s + 32) may truncate very fast Devanagari speech; a truncation is flagged (`hit_token_limit`), not hidden.
* Grounding is regex/vocabulary based: type validation covers medical / accident / fire only; patient detection needs an age word or "patient"; wording outside the vocabulary is not recognised (it fails safe: unverified, not invented).
* Service-agent and extractor hallucinations are quarantined (audit / `model_proposal` / unverified), not prevented.
* PANNs thresholds and severity rules are unchanged by design; PANNs cases C and G remain unverified.
* The human dispatcher is the final decision-maker.


## 14. Phase 6 final - review of the Phase 6 ZIP (confirmation, ASR guard, provenance, location, relationship)

Details, reproduction table and per-fix description: `CHANGES_phase6_final.md`. Scope: UNIT / MOCKED / PIPELINE-LEVEL. **No real Qwen, V2 LoRA, Qwen3-ASR, PANNs, QnAce SER, microphone or real-GUI run was performed; the Windows run is not measured.**

| Run (sandbox, Silero installed) | Result |
|---|---|
| New `tests/test_phase6_final.py` (confirmation 1A/1B/1C, VAD reconciliation 2A, VAD unavailable 2B, fallback decoding 2C, provenance 3, location 4, relationship 5) | **125 passed** |
| `tests/test_panel_fixes.py` (4 of its own tests rewritten, see changelog) | **112 passed** |
| `tests/test_false_emergency.py` / `tests/test_medical_emergency.py` | **94 / 72 passed** (unchanged) |
| accident regression + final fixes | **181 passed** (unchanged) |
| `tests/test_live_fixes.py` / `tests/test_asr_speech_gate.py` | **92 / 22 passed** (unchanged) |
| Full suite | **1018 passed / 4 failed / 20 skipped** |
| Blocked by environment (the 4 failures) | 3 x `test_acoustic.py` real-architecture (no `panns_inference` / checkpoints), `test_pipeline.py::test_end_to_end_audio_file` (acoustic stage "partial": PANNs missing) - identical to before this step |
| Skipped (20) | PortAudio / virtual mic (3), PANNs checkpoints (14), QnAce SER weights (1), `qwen-asr` not installed (1), `peft` not installed (1) |
| Needs real models / hardware, NOT executed | Qwen extractor, V2 LoRA, service adapter, Qwen3-ASR, real PANNs, QnAce SER, microphone capture, the real GUI, the Windows run |

Safety properties now tested: a leading / compound / hypothetical dispatcher question plus "yes" confirms nothing; a confirmed fact keeps its subject and lands on that person only (ambiguous pronouns attach to nobody); a denial is `false`, not an injury; whispered speech seen only by the sensitive VAD is kept; a failed VAD never silently verifies text; unverified ASR text cannot reach facts, occupant counts, IES or services; fallback decoding is reported with the safeguards it lacked; session turn ids never drift; every level of an ASR-heard location is uncertain; friend / known person / relative / stranger are distinct.


## 15. QnAce SER restored (see CHANGES_qnace_ser.md)

The original package (`pytorch_model.bin`, 381 MB) was inspected safely (`weights_only=True`), strict-loaded into `EmotionModel`, label-checked, and run on real recordings **on CPU in the cloud sandbox: operational there**. **GPU (RTX 3050) inference was NOT run** (no GPU in the sandbox; the laptop helper could not start for lack of disk space) - run `python tools\verify_qnace_ser.py <wav> --device cuda` to verify it. SER remains evidence only; no retraining or fine-tuning.

| Run (sandbox) | Result |
|---|---|
| `tests/test_ser_real_checkpoint.py` (real checkpoint, CPU) + `tests/test_ser_qnace.py` | **11 + 13 passed**, 1 skipped (a test hard-coded to a different upload path) |
| Full suite | **1030 passed / 3 failed / 20 skipped**; the 3 are the `test_acoustic.py` real-architecture cases (no `panns_inference`). `test_pipeline.py::test_end_to_end_audio_file` passed this time after `librosa` / `transformers` were installed in the sandbox (it failed before; I did not investigate further) |


## 16. Distress indicators and GPU-memory policy (Nov 2026)
See `CHANGES_distress_vram.md`. Distress indicators are rule-based evidence from existing acoustic outputs, uncalibrated and
not validated on emergency calls; no accuracy is claimed. ASR defaults to the CPU on cards under 10 GB; the claim that this
removes the out-of-memory crash is reasoned from the code and has NOT been measured on the RTX 3050. Run `nvidia-smi` during
a call and record peak VRAM and per-stage latency before quoting any number.

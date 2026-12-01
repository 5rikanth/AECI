# Phase 6 final - fixes from the independent review of the Phase 6 ZIP

Backup of every touched file and of `tests/`: `_backup_before_phase6_final/` (all earlier `_backup*` folders are kept).
Method: each reported problem was FIRST reproduced against the Phase 6 code (script output below), then fixed. Nothing was changed on trust.

## Reproduced before the fix (Phase 6 code, scripted inputs)
| # | Reported | Reproduced? | Observed |
|---|---|---|---|
| 1A | leading questions accepted | YES | "He is conscious, right?" / "You agree he is conscious?" / "He has chest pain, correct?" / "Would he be conscious if I called?" all returned a confirmation |
| 1B | subject lost | YES | "Is the front passenger conscious?" "Yes." -> fact had no subject; nothing said WHO |
| 1C | negative case | partly | "Is the driver conscious?" "No." gave polarity "no" but no subject / value |
| 2A | sensitive-only speech invalidated | YES | speech found by the pre-ASR VAD, none by the acoustic VAD -> `asr_unverified = True` |
| 2B | VAD unavailable | YES | no VAD at all -> `asr_unverified` was never set (text silently treated as verified); a VAD exception in `_pre_asr_vad` silently fell back |
| 2C | fallback decoding | YES (by reading) | `model.transcribe()` ignored the token budget, preferred the full file over the trimmed audio, and nothing said which path ran |
| 3 | provenance misalignment | YES | verified, unverified, dispatcher, typed caller: the typed "yes" was labelled `asr`, the first turn disappeared from the provenance list |
| 4 | location uncertainty | YES | `Umall` uncertain, `ground floor` and `footcourt entrance` marked certain |
| 5 | friend -> family | YES | "He is my friend" -> `family_member`; "he is not my father" -> `family_member` |

## Fixes
**1. Dispatcher confirmation (`incident_facts.py`)**
* A: only neutral, specific, closed questions: must START with an interrogative auxiliary (is/are/does/do/has/can/was/kya/क्या). Rejected: tag questions and asking for agreement ("right?", "correct?", "isn't he", "you agree", "you sure", "na?", "है ना"), assumptions ("so he", "I think", "just to confirm"), statement-form questions ("He is conscious?"), compound ("and", "or", "aur", "ya", commas, two questions), hypothetical ("would/could/if/suppose/agar/अगर"), negated, generic ("Do you need help?"), two people in one question.
* B: the fact carries `subject` (role, slot, descriptor), `concept`, `value` (true/false), `evidence` (caller's exact words), `context` (exact question), `source_turn` and `question_turn`, `provenance` (`caller_affirmation_to_dispatcher_question` / `..._denial_...`), `attribution`. The downstream text names the subject ("the front passenger is conscious"), so the existing role-clause machinery attaches it to THAT person. A pronoun-only question ("Is he conscious?") asked after the caller has described several people is recorded with `attribution = ambiguous_multiple_people` and attached to nobody.
* C: "Is the driver conscious?" "No." -> `conscious = false` on the driver; no injury, condition, symptom or diagnosis is created (tested against a baseline extraction).

**2. ASR guard (`aeci_pipeline.py`, `asr_agent.py`, `asr_guard.py`)**
* A: `reconcile_vad(pre, sil)` has explicit rules: both found speech -> verified; ONLY the sensitive pre-VAD -> verified + flagged `speech_detected_only_by_sensitive_vad` (a later negative normal-VAD result does not invalidate speech already detected and transcribed; the other checks - rate, loop, token limit - still apply); only the normal VAD -> verified + flagged; neither -> unverified; neither could run -> see B. The rule used is stored in `asr.data.speech_verification` and shown in the GUI.
* B: `_pre_asr_vad` always returns a status (`ok` / `disabled` / `not_supported` / `error` + message). A VAD that raised or is missing, with no other check, gives `speech_verification_failed`: the audio and text are preserved and visible, `asr_unverified = True`, nothing reaches facts, occupant counts, IES or service recommendations. If the VAD is switched off BY CONFIGURATION (`ASR_PRE_VAD = False`, acoustic analysis disabled) the text is not rejected but carries a visible "not checked" warning and `speech_verification_not_run`.
* C: `decoding_path` (`generate_with_scores` | `public_transcribe_fallback` | `public_transcribe`), `decoding_safeguards` (token_budget, greedy_decoding, repetition_penalty, post_hoc_reliability_check), `decoding_fallback_reason`, `decoding_warning`. The fallback now applies the token budget (the model's own limit is lowered for the call and restored), hears the same trimmed audio as the primary path, and says plainly that the repetition penalty and greedy decoding were NOT applied; the transcript is still graded afterwards.

**3. Session provenance (`incident_session.py`, `implicit_help_agent.py`)**: each evidence-buffer turn carries the session's stable turn id (`meta_n`); `turns` exposes it as `turn` (the number the GUI shows as #n - also fixes evidence turn numbers drifting from the GUI when a turn is skipped); `turns_with_provenance()` looks the meta record up BY ID, never by position, and returns speaker, turn, input_mode, `asr_verified`, `evidence_status` (`evidence` / `dispatcher_words_not_evidence` / `excluded_unverified_asr` / `no_transcript`), source. `all_turns_with_provenance()` lists every turn including unverified ones with their visible text. A buffer filled directly without ids (legacy / old tests) keeps the old positional pairing. Unverified clips are also left out of the merged ASR stage and per-turn ASR reliability.

**4. Location**: every level of an ASR-heard hierarchy is `asr_uncertain`; each level keeps `raw` wording; component has `uncertain_levels`. Typed text has none.

**5. Relationship**: classes `victim_or_involved`, `witness` (stranger / passer-by / not related / observer), `family_member`, `friend`, `known_person` (neighbour, colleague, "I know him"), `unknown`; negated ("not my father", "dost nahi") and third-party ("my friend's father") relations are not asserted; the narrative says "friend" / "knows the patient" rather than "relative".

## Existing tests changed (intentional behaviour change; original requirement still covered)
No test outside `tests/test_panel_fixes.py` was modified in this step. Four of MY Phase 6 tests there encoded the superseded behaviour and were rewritten:
* `test_asr_heard_name_is_flagged_but_floor_and_area_are_not` -> now asserts every level uncertain (requirement 4); typed still certain.
* `test_confirmed_fact_becomes_caller_evidence_with_the_question_kept` -> compares the key fields (the record is richer now); the question, answer and turn are still asserted.
* `test_acoustic_agent_without_vad_spans_keeps_the_old_path` -> the stage now reports `pre_asr_vad.status = "not_supported"` instead of omitting the key; ASR still runs on the whole recording.
* `test_session_shows_unverified_text_but_keeps_it_out_of_the_evidence_buffer` -> sets `ASR_PRE_VAD = False`: with the pre-VAD on, "no speech" now means ASR does not run at all, and sensitive-only speech is (correctly) verified.

## Not changed
CRCS methodology and formulas, service-selection logic, PANNs thresholds, severity rules, protocol retrieval; no new agents.

## Commands run (sandbox, /home/claude/r3/aeci_fixed_merged)
```
python -m pytest tests/test_phase6_final.py -q                 # 125 passed
python -m pytest tests/test_panel_fixes.py -q                  # 112 passed
python -m pytest tests/test_false_emergency.py -q              #  94 passed
python -m pytest tests/test_medical_emergency.py -q            #  72 passed
python -m pytest tests/test_accident_regression.py tests/test_final_fixes.py -q   # 181 passed
python -m pytest tests/test_live_fixes.py -q                   #  92 passed
python -m pytest tests/test_asr_speech_gate.py -q              #  22 passed
python -m pytest tests -q -rs                                  # 1018 passed, 4 failed, 20 skipped
```

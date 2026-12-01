# Phase 6 - panel-review fixes

Backup of every touched file: `_backup_before_panel_fixes/` (all earlier `_backup*` folders kept).

## Changed
* `incident_facts.py` - `caller_role` (bystander / not-a-relative / family wording, `relationship`, `matched`); `chest_pain` mixed-script patterns;
  `venue_phrases` + `venue` location component with `hierarchy`; `answer_confirmation`, `confirmed_facts`, `CONFIRMABLE`, caller turns carry
  `raw_text` / `answered_question` / `confirmed_fact`; extraction gets `confirmed_by_answer`; narrative lines for bystander / relative.
* `asr_guard.py` (new) - speech regions + padding, trim with original-time map, token budget, whisper normalisation, reliability grading.
* `aeci_pipeline.py` - `_pre_asr_vad`, `_call_asr`, `apply_asr_guard`, `no_speech_detected` state; unverified text never becomes the transcript.
* `asr_agent.py` - `transcribe(max_new_tokens=)`, greedy decoding, `repetition_penalty=1.15`.
* `acoustic_agent.py` - `speech_spans(threshold)`; Silero VAD calls serialised by a lock.
* `aeci_config.py` - `ASR_PRE_VAD`, `ASR_SKIP_IF_NO_SPEECH`.
* `incident_session.py` - `asr_unverified` turns are shown but not added to the evidence buffer.
* `fusion_agent.py`, `gui_app.py` - `caller_role` / `confirmed_by_answer` passed through and shown; "UNVERIFIED ASR" badge; `no_speech_detected` message.
* `tests/test_panel_fixes.py` (new, 112 tests); two existing tests adjusted (see PERFORMANCE_REPORT.md section 13).

## Not changed
PANNs thresholds, severity rules, CRCS formulas, protocol retrieval, Phase 4/5 behaviour. Turn off the pre-ASR VAD with `AECI`-config `ASR_PRE_VAD = False`.

## Validation
Unit / mocked / pipeline-level only. No real model, microphone or GUI validation. Windows run not measured.

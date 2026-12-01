# CHANGES: distress detection replaces SER, and GPU-memory optimisation

Backup of every touched file: `_backup_before_distress_vram/` (all `*.py`, the old `.bat`, and `tests/`).

## 1. Voice distress indicators replace SER in the GUI and session
* New `distress_agent.py`. It is **not a model** and loads nothing. It reads the acoustic measurements AECI already makes
  on the CPU (PANNs distress sounds, speech-level jumps, loudness, pauses, whisper/voicing) plus the word count of the
  *verified* transcript, and lists the cues present.
* Levels: `indicated` (>= 4 points), `possible` (>= 2), `none_detected`, `unavailable`. Strong cue (PANNs distress sound
  with probability >= 0.50) = 3, moderate = 2, weak = 1. Whisper/quiet speech is a 0-point *context* cue pointing to SIL-01.
* Evidence only: it never changes emergency type, severity, CRCS, the recommended service or any PANNs threshold
  (tests prove the final result is identical when the module's verdict is switched off). It never says "safe".
* Weights are uncalibrated starting points and were NOT validated on emergency calls or on real recordings.
* Session: every caller turn gets `turn["distress"]`; the final result gets `distress_evidence` (strongest turn) and
  `distress_by_turn`. Typed turns have no audio, so they are `unavailable`.
* GUI: the "Experimental SER" checkbox and card are gone; a "Voice distress indicators (evidence only)" card replaced it
  and each caller turn shows its level.
* SER code (`ser_qnace_agent.py`, `tools/verify_qnace_ser.py`, the SER tests) is **kept but no longer wired into the GUI**.
  `final["ser_evidence"]` is still present and reads "unavailable", so existing tests and consumers keep working.
  `run_aeci_with_ser.bat` was replaced by `run_aeci.bat`.

## 2. GPU memory (RTX 3050, 6 GB)
Cause found by reading the code, not measured: at start-up the ASR model and the Qwen2.5 + LoRA model were both on the GPU,
and each call unloaded and then reloaded ASR next to the LLM, so peak use was ASR + LLM + decoding buffers.
* `AECI_ASR_DEVICE` = `auto` (default) | `cpu` | `cuda`. `auto` uses CUDA only when the card has >= 10 GB total VRAM,
  so a 6 GB card runs ASR on the CPU. The GPU then holds only the LLM + LoRA.
* ASR accuracy is unchanged: same weights and same decoding settings. CPU uses float32 (slightly more precise than the
  bfloat16 used on CUDA). Only speed changes, and the CPU time on your laptop is **not measured**.
* An ASR model that lives on the CPU is no longer unloaded and reloaded on every call (that only helps when it is on the GPU).
* `AECI_LLM_4BIT=1` loads the extractor in 4-bit if `bitsandbytes` is installed (falls back to fp16 otherwise).
  Off by default; it was not tested on real models.
* `run_aeci.bat` sets `AECI_ASR_DEVICE=cpu`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and the adapter folder.

## 3. Existing tests I changed (intentional behaviour change)
`tests/test_workflow.py`, GUI test only: the section heading "...and voice emotion" is now "...and voice distress", and the
SER-card assertion now checks the "Voice distress indicators" card and the same "never changes CRCS, severity or the service
recommendation" sentence. Nothing else in existing tests was touched.

## 4. What was and was not verified
Executed (sandbox, CPU, no GPU): the full unit/mocked/pipeline/stubbed-GUI suite and the new `tests/test_distress_and_vram.py`.
NOT done: real-model, real-GPU, microphone or real-GUI runs; real PANNs on scream/cry audio (the real `panns_inference`
package is not installed here); any measurement of VRAM, latency or distress accuracy.

## 5. Distress evaluation tool (`tools/evaluate_distress.py`)
Subcommands: `fetch` (RAVDESS + ESC-50 into a manifest), `folders` (your own recordings: `<root>/distress/*.wav`, `<root>/none/*.wav`),
`score` (real acoustic stages + `distress_agent.assess`, one CSV row per clip), `report` (level-vs-label table, recall,
false-alarm rate, points sweep, per-cue firing rate, AUC, group-split 5-fold logistic calibration of points -> P(distress),
Brier and expected calibration error). The report prints its own limits.
Tested here (`tests/test_evaluate_distress.py`, 19 tests): manifest parsing, scoring loop, all metrics on constructed data,
calibration maths, report CLI, and the real VAD/loudness stages with a scripted (oracle) PANNs scream.
NOT tested: the `fetch` downloads (no network access from the sandbox), `score` with the real PANNs model, any result on real audio.
The class balance is chosen by the manifest builder, so calibrated probabilities hold for that set only; acted speech and
environmental sound are not emergency calls. Weights/thresholds in `distress_agent.py` are NOT changed by this tool; change them
only after reading a report, and confirm on clips you did not tune on.

## 6. Fix found by the pizza-order test: "yes" to "are you in danger?" was ignored
Case: caller "I had to order a pizza" -> dispatcher "are you in danger" -> caller "Yes yes I am. I need a pizza for two people."
Before: the yes was recorded only for "do you need help?", so the call showed no affirmation, no dispatcher flag, and the pizza
request was suppressed as benign. (Type, severity and service were already correctly left UNKNOWN; that did not change.)
Now (`implicit_help_agent.py`): a yes to a danger-polarity question ("are you in danger/trouble", "is someone hurting/threatening you",
"are you being threatened/hurt/forced", "are you unable to talk freely", and the Hinglish / Devanagari forms) is kept as conversational
evidence, counts as suspicious context for a benign request, and the call is classified `possible_ambiguous_request` with the
dispatcher message "Possible ambiguous request for assistance - dispatcher clarification required."
* A yes to a SAFE-polarity question ("are you safe / okay / alright?") means safe and is NOT treated as danger. "No" to a danger question is not an affirmation.
* It never sets an emergency type, severity or service. Weights (`SIGNAL_WEIGHTS`) and thresholds are unchanged, so the level is still `weak`.
* Not changed: SIL-01 is still NOT retrieved for this case (it needs a stronger cue by the existing design). Whether it should be is a design decision for you.
Tests: `tests/test_danger_affirmation.py` (13), including a comparison against the pre-change detector for the cases that must not change.

## 7. Speech-prosody study (tools only; the detector is NOT changed by this step)
The 824-clip run showed the distress detector hears non-verbal distress sounds (crying 40/40) but almost no distressed SPEECH
(angry/fearful acted speech 2%, AUC 0.56). To see whether speech cues are worth adding, we measure and test them first:
* `prosody.py` - pure measurements per clip: pitch median/spread/range/frame-to-frame change (in semitones, relative to the clip's own
  median), voiced fraction, loudness variation (dB std/range), speech level, high-frequency balance, spectral centroid/flatness.
* `tools/extract_prosody.py` - measures every speech clip of a manifest (VAD speech regions only; no PANNs, no GPU). Resumable.
* `tools/fetch_cremad.py` - a balanced sample of CREMA-D (acted speech, 91 actors) as a SECOND dataset.
* `tools/analyse_prosody.py` - per feature: direction and threshold chosen on RAVDESS (dev), then applied unchanged to CREMA-D (test, different
  actors), with 95% intervals that resample whole actors. A feature is recommended only if it holds on the test actors, keeps false alarms
  on calm test speech <= 15%, and is neither gain-dependent (speech level) nor speaker-dependent (absolute pitch).
Tested here with synthetic signals, constructed tables and the real VAD on a repo test clip (`tests/test_prosody.py`, 16 tests).
NOT tested: the CREMA-D download (no network in the sandbox; `--from-dir` is the fallback), any result on real recordings.
Nothing is added to `distress_agent.py` until the held-out result supports it.

## 8. Two speech cues added to the distress indicators (after the held-out study)
Study result (RAVDESS tuning set 670 clips; CREMA-D held-out set 540 clips, 91 other actors; features, direction and thresholds were
chosen on RAVDESS only and applied unchanged to CREMA-D):
| feature | held-out AUC [95% CI] | held-out recall | held-out false alarm on calm speech | decision |
|---|---|---|---|---|
| db_range (loudness range) | 0.77 [0.73-0.80] | 58% | 6% | used: `loudness_variation` (weak, 1 point), threshold 24.7 dB |
| db_std | 0.76 [0.72-0.79] | 51% | 7% | not counted separately (rank correlation 0.93 with db_range) |
| f0_delta_st (frame-to-frame pitch change) | 0.65 [0.61-0.70] | 35% | 11% | used: `pitch_agitation` (weak, 1 point), threshold 0.218 semitones |
| f0_median_hz, speech_level_db | 0.74 / 0.79 | - | - | NOT used: depend on who is speaking / on microphone gain |
| f0_std_st, f0_range_st, voiced_fraction, hf_ratio, centroid, flatness | <= 0.67 or failed the rule | - | - | not used |
What this does and does not give you: the loudness cue separates ANGRY speech well (held-out AUC 0.94-0.95) but barely separates FEARFUL speech
(0.57-0.58). Frightened-but-quiet speech is still not detected. Both cues are weak (1 point each): one alone never raises the level; both together,
or one plus another cue, can reach "possible"; a distress sound plus one weak cue reaches "indicated".
Code: `distress_agent.assess(acoustic, transcript, prosody)`, `distress_agent.measure_prosody(wav_path, acoustic)`; `incident_session` measures
prosody for every caller audio clip. Typed turns and clips without usable speech get no speech cue. Tests: `tests/test_distress_prosody_cues.py` (12).
NOT verified: phone-line compression / automatic gain control / background noise, Hindi and Hinglish speech, real emergency calls, and the combined
detector (sound + speech cues) on the 824 + 546 clips (rerun `tools/evaluate_distress.py score` with both manifests to measure it).

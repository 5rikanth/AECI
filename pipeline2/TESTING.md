# AECI Pipeline 2: team testing guide

Pipeline 2 = voice-only distress detection (stress, emotion, screams, whispers, background sounds) with a
conversational location step. Built separately from the frozen AECI app. See README.md for the design.

## What is in this zip

| Folder | Contents |
|---|---|
| `AECI_Pipeline2/` | All code, config, the trained stress model (`models/stress/stress_clf.joblib`), tests, .bat launchers |
| `results/` | Our results: stress-model evaluation, Pipeline 1 vs 2 vs fused comparison, whisper tuning, learned vs hand-set fusion |
| `samples/` | 7 short clips for quick testing + `samples.csv` (path, label) |

Not included (too large / licensed): the datasets, the older AECI project, the QnAce weights, WavLM (auto-downloads, ~380 MB).

## Setup (once)

1. Conda env **`indicconformer`** (the older AECI env: torch 2.5.1+cu121, transformers 4.57, scikit-learn, librosa,
   soundfile, sounddevice, qwen-asr, panns-inference, silero-vad, pytest). Use `indicconformer_packages.txt` from
   the frozen app if you need to recreate it.
2. The older AECI project (`aeci_fixed_merged`, from the submission zip) somewhere on your PC.
3. Edit `AECI_Pipeline2/config.yaml`:
   - `aeci_root`: path to your `aeci_fixed_merged`
   - `qnace_model_dir`: path to the QnAce folder (if missing, the emotion cue shows as unavailable; everything else works)
   - `datasets`: only needed if you retrain or rerun the comparison
4. Put the `AECI_Pipeline2` folder anywhere (e.g. `D:\AECI_Pipeline2`). Close the AECI app while testing (GPU).

## Tests to run (tick each one)

| # | Test | How | Expected |
|---|---|---|---|
| 1 | Unit tests | double-click `run_tests.bat` | `52 passed` (CPU only, a few seconds) |
| 2 | Models load | `run_pipeline2.bat --file ..\samples\ravdess_neutral.wav` | log shows `stress=ok, emotion=ok, acoustic=ok` (first run downloads WavLM) |
| 3 | Calm clips | `--file` on `ravdess_neutral.wav`, `ravdess_calm.wav`, `asvp_laugh.wav` | mostly NO_ACTION, low voice score |
| 4 | Distressed clips | `--file` on `ravdess_fearful.wav`, `ravdess_angry.wav` | MONITOR or ESCALATE, reasons mention stressed voice / emotion |
| 5 | Scream | `--file` on `asvp_scream_1.wav`, `asvp_scream_2.wav` | ESCALATE (scream trigger or stress), reasons shown |
| 6 | Live call | `run_pipeline2.bat` (no arguments). Enter -> speak -> Enter; answer the location question; say "yes" | decision card, location read back, log line `ASR unloaded=True` with VRAM before/after |
| 7 | Your own voice | live call: one calm sentence, then one panicked one (or whisper) | calm -> NO_ACTION; panicked -> MONITOR/ESCALATE |
| 8 | Hinglish location | live call, answer the location in Hinglish ("main Koramangala 5th block pe hoon") | location extracted and read back |
| 9 | Batch on samples (optional) | `run_compare.bat --manifest ..\samples\samples.csv --skip-p1` | report in `work\compare\samples\` |

Write down for each: the decision, voice score, and anything wrong (wrong decision, crash, slow, wrong location).
Saved sessions: `work\sessions\<time>\session.json`. Logs: `logs\live_latest.log`.

The individual clips are single, short acted utterances, so expect some disagreement on single clips (the
stress model is ~86-93% AUC, not perfect). Report patterns, not one-off misses.

## Our headline results (details in `results/`)

| Same 100 RAVDESS clips (never trained on) | AUC | Distressed flagged | Calm left alone |
|---|---|---|---|
| Pipeline 1 (ASR + LLM) | 0.29 | 4% | 74% |
| Pipeline 2 (voice only, whisper 0.25) | 0.96 | 92% | 94% |
| Fused (P1 + P2, most-severe decision) | 0.82 | 94% | 66% |

Stress model alone (AUC): CREMA-D unseen speakers 0.93, RAVDESS unseen corpus 0.86, ASVP-ESD screams 0.92.

## Known limits

- Stress labels are acted/collected emotions, not measured stress (VerBIO real-stress test pending).
- Cue weights and thresholds are hand-set (whisper weight tuned on CREMA-D validation, kept at 0.25 by choice).
- Pipeline 1's own whisper cue fires on quiet calm voices; the fused system inherits those false alarms.
- No text-to-speech in this env: the agent's questions are printed.

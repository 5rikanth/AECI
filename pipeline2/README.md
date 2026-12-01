# AECI Pipeline 2: voice-only distress detection

Built separately from the frozen app (`D:\AECI_FROZEN_2026-11-12`). Nothing in AECI_English, AECI_Hinglish or
`aeci_fixed_merged` is changed; Pipeline 2 only imports a few of its modules.

## What it does

```
caller audio ──┬─ stress model (NEW: WavLM + classifier) ─────────┐
               ├─ emotion (QnAce, existing) ──────────────────────┤
               ├─ scream / crying sounds (PANNs, existing) ───────┼─> voice score 0-100 ─> ESCALATE / MONITOR / NO_ACTION
               ├─ background hazards: gunshot, glass, alarm ──────┤      (+ the reasons)
               └─ whisper, sudden shouting (existing) ────────────┘
location: "Where are you?" -> ASR loaded -> transcribe, read back, confirm -> ASR unloaded (VRAM freed)
scoring:  fused = Pipeline 1's Incident Evidence Strength + Pipeline 2's voice score (one extra noisy-OR channel)
```

No ASR is used for the decision. ASR (Qwen3-ASR Hinglish) is used only for the location question and unloaded
straight after.

| Teacher's requirement | Where |
|---|---|
| Emotion-based, no ASR | `p2/voice_analyser.py`, `p2/fusion.py` |
| Stress detection from voice, with background sounds | `p2/stress_model.py`, PANNs cues in `p2/fusion.py` |
| Screaming and whispering | `scream_or_cry` and `whisper` cues; screams are also in the stress training data |
| Combine the scores, act if high | `p2/fusion.py`: noisy-OR voice score -> decision + action + reasons |
| Integrate at the scoring part | `p2/scoring.py`: voice score added to Pipeline 1's IES |
| Location by conversation | `p2/location.py` (ASR load -> use -> unload) |
| Comparative study, same audio | `compare/compare_pipelines.py` |

## Data

| Dataset | Role |
|---|---|
| CREMA-D (`D:\archive (1)\AudioWAV`) | train / validation / test, split by speaker |
| ASVP-ESD (`D:\Final_year_project\...`) | screams, panic, pain, crying (+ English speech), split by actor |
| RAVDESS (`D:\archive`) | external test only: never trained on, never used for a choice |
| VerBIO (pending) | future test on real (not acted) stress |

Labels are a stress proxy: anger / fear / scream / panic / pain / crying = stressed; neutral / calm / happy /
excited / pleasure = not stressed; sad speech, disgust, surprise, boredom and breathing are left out of training.

The stress model uses WavLM, not QnAce's network, on purpose: QnAce was trained partly on RAVDESS, so a
QnAce-based stress model could not be tested fairly on RAVDESS.

## How to run (conda env `indicconformer`)

1. **Train once:** double-click `train_pipeline2.bat` (about 30-60 min). Keep the charger in. The PC is kept
   awake automatically. If it stops, run it again and it continues. The first run downloads WavLM (about 380 MB).
   Results: `work\stress_eval\report.md`, `roc.png`, `by_emotion.png`.
2. **Live call:** `run_pipeline2.bat` (press Enter to start and stop speaking). One file: `run_pipeline2.bat --file x.wav`.
   Sessions are saved to `work\sessions\`.
3. **Comparative study:** close the AECI app first, then `run_compare.bat`. Results: `work\compare\<name>\report.md`
   plus `roc.png`, `scores.png`, `decisions.png` and `results.csv`.
4. **Tests:** `run_tests.bat` (CPU only, about 2 s).

Settings (paths, cue weights, thresholds, ASR device) are in `config.yaml`.

## Honest limits (put these in the report)

- Stress labels come from acted and collected emotion audio, not measured stress. VerBIO will test real stress.
- Cue weights and decision thresholds are hand-set and not calibrated. The stress model's own threshold is chosen
  on validation speakers only.
- If the QnAce weights folder (`qnace_model_dir`) is missing, the emotion cue is reported as unavailable and the
  other cues still decide.
- GPU use: stress model and QnAce about 0.4 GB each; ASR about 1.5 GB only while asking for the location.
  Don't run it at the same time as the AECI app.

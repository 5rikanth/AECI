# AECI v3 English = AECI English + Pipeline 2 voice add-on

Copy of `D:\AECI_English` (unchanged there) with the useful parts of Pipeline 2 built in.
`D:\AECI_FROZEN_2026-11-12` stays the untouched baseline; `D:\AECI_Pipeline2` keeps training, the comparison study and
the console demo.

## What was added (and only this)

| Where | What |
|---|---|
| `bridge\voice_addon\` | WavLM stress model (`models\stress_clf.joblib`) + QnAce emotion + Pipeline 2's signal fusion and decision. **CPU only.** |
| `bridge\aeci_bridge.py` | `/distress` (already called for every caller utterance) now also returns `voice` (this utterance) and `voice_call` (most severe utterance so far). It reuses the PANNs / whisper / loudness analysis the bridge already runs, so nothing is computed twice. `--no-voice` turns it off. |
| `conversational_agent\aeci_agent\voice\` | The decision rules (pure Python) for the dashboard. |
| Dashboard | New **Voice analysis** panel (top right in drive mode): call decision = most severe of the older evidence strength (IES), the voice decision and the fused score; the reasons; the per-signal table. |

Not added (not needed here): Pipeline 2's own location step and its ASR loading (the app already asks for the location),
the console call script, training and comparison scripts.

## Run

Same as before: `start_aeci.bat`. The bridge window prints `[voice] stress=ok emotion=ok on cpu` at start-up.
Each caller utterance takes about 2-4 s more on the CPU in the background; the conversation never waits for it.

Settings: `bridge\voice_addon\voice_config.yaml` (weights, thresholds, QnAce folder).
Tests: bridge `python -m pytest -q bridge\tests` (env indicconformer); agent `python -m pytest -q` in
`conversational_agent` (env aeci_conv).

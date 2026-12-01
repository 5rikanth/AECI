# AECI old-code update: contextual implicit help + QnAce SER

> **Merged layout:** these files now live in the project root next to the consolidated code (`gui_app.py`, `aeci_pipeline.py`). `gui_app_fixed.py` / `service_agent_enhanced.py` here are the updated old-code versions and run separately (`python -m streamlit run gui_app_fixed.py`); the retired copies in `legacy/` are untouched. New tests are in `tests/`.


Drop these into `D:\Final_year_project\claude_finetune\files\` (overwrites `gui_app_fixed.py`, `service_agent_enhanced.py`).

## New / changed files
| File | What |
|---|---|
| `implicit_help_agent.py` | NEW. Contextual implicit/covert-help evidence (EN / Romanized Hinglish / Devanagari), multi-turn, optional bounded LLM Stage 2. |
| `ser_qnace_agent.py` | NEW. QnAce speech-emotion evidence using YOUR `qnace_emotion_model.py` + `pytorch_model.bin` unchanged. |
| `eval_ser_dataset.py` | NEW. Evaluate QnAce on a local labelled dataset (e.g. ASVP-ESD). Layout is not assumed. |
| `gui_app_fixed.py` | CHANGED. Call-context panel, Implicit Help panel, Voice Emotion panel, browser-mic fallback when `parec` is missing, multi-service display, 3 bug fixes. |
| `service_agent_enhanced.py` | CHANGED. Adapter path fixed (was WSL path + missing separator); fake 0.8/0.04 "scores" replaced by real log-likelihood scoring. |
| `tests/`, `demo_implicit_help.py` | 86 tests; demo of the spec scenarios. |

## Setup
1. Make a folder `qnace_model\` next to `gui_app_fixed.py` containing `config.json`, `pytorch_model.bin`, `qnace_emotion_model.py` (or set env `QNACE_MODEL_DIR`).
2. `pip install librosa soundfile scipy` (and `streamlit>=1.39` for the browser mic).
3. V2 adapter is read from `service_recommender_v2_lora\` next to the files (or env `AECI_V2_ADAPTER`).
4. `python -m streamlit run gui_app_fixed.py`

## Tests
`python -m pytest tests -q` (needs pytest, streamlit, numpy, scipy, soundfile; no GPU/torch needed).
`python demo_implicit_help.py` prints the spec scenarios.

## Limits (read before demoing)
* `implicit_help_score` is an evidence-strength score from hand-set weights, NOT a probability and NOT calibrated.
* Stage 2 (Qwen) is tested only with a stub here; never run against the real model.
* SER was never run against the real checkpoint here (no torch in the build sandbox). QnAce was trained on acted corpora; its 77.29% is on its own split.
* Neither signal is wired into any risk score or fusion. They are shown as separate evidence.

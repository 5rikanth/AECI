# AECI final submission notes (7 Nov 2026)

AECI (Adaptive Emergency Call Intelligence) listens to an emergency call in English, Hindi or Hinglish and gives a human dispatcher
evidence, suggested questions and a recommended service. It is **decision support only**: nothing is dispatched automatically.
`README.md` is the long engineering audit; this file is the short current guide.

## Run

```
run_aeci.bat                                  (Windows; starts the Streamlit dispatcher console, gui_app.py)
streamlit run gui_app.py                      (same, from an activated conda env "indicconformer")
python -m pytest tests -q                     (full test suite; real PANNs model needed for tests/test_panns_real.py)
```

Requirements: Python env with the packages in `requirements.txt`; the PANNs checkpoints in `~/panns_data`; an NVIDIA GPU with 6 GB
is enough (Qwen2.5-1.5B extractor on GPU, speech recognition on CPU).

## What happens to a call

audio -> speech recognition -> acoustic analysis (silence, loudness, PANNs sound events, voice-distress indicators) -> incident turns
-> language-model extraction -> **grounding**: a fact is accepted only if the caller said it (verbatim evidence) -> type validation ->
service recommendation -> implicit-help detection -> protocol cards -> severity scores -> fusion -> dispatcher console.

## Features added in the final week

| Feature | Files | What it does |
|---|---|---|
| Question planner | `question_planner.py`, panel in `gui_app.py` | Lists the next questions to ask (English + Hinglish), from what is still unknown. Never repeats an answered question. Gives no medical or fire instructions. |
| Caller-cannot-leave detection | `incident_facts.py` (rules), `self_state_agent.py` (model judgement, quote-verified, filtered) | Detects when the caller says they are trapped, in any wording the rules or the model recognise. |
| Incident type validation | `incident_facts.py`, `fusion_agent.py` | Corrects a wrong crime label when the caller described only a medical or hazard situation; police becomes a suggestion, not a recommendation. |
| Mixed-script tokenizer | `incident_facts.py` | Splits Latin from Devanagari when the recogniser glues them ("onenessसाँस"). |
| Voice-distress evaluation | `tools/evaluate_distress.py`, `tools/train_distress_clf.py` | Measures the rule-based detector and a rejected learned alternative on acted speech and sounds. |
| Implicit / coded help detector (English only) | `implicit_help_agent.py` (rules), `implicit_learned.py` + `models/implicit_clf` (roberta-base classifier), `tools/gen_implicit_data.py`, `tools/train_implicit_clf.py`, `tools/eval_implicit_help.py` | Flags callers whose words hide a request for help (for example a pizza order while someone listens). Rules look at the dispatcher's question, whether it was answered, cue families and pretext; a classifier trained on synthetic conversations adds evidence. Flags are evidence for the dispatcher, never a decision. |
| Call stages panel | `call_flow.py`, `gui_app.py` | Shows the stages of a real 911 call (address, what happened, triage, dispatch, pre-arrival from protocol cards, scene prep, closure). |
| Prosody fix | `prosody.py` | Removed false distress flags on non-speech sounds (ESC-50 false alarms 0 of 112). |

## Evaluation and limits

See `REPORT_SECTION_evaluation_and_limits.md` for every measured number and the honest limits. In short: all test data is acted speech,
author-written sentences or environmental sound; no real emergency-call audio was available; the system must not be used for real
dispatch without validation on real calls.

## Implicit-help model files

`models/implicit_clf/` (about 250 MB, the round-4 model; `implicit_clf_v1..v3` are earlier rounds kept for comparison) is excluded from the ZIP.
Without it the app still works with the rules only. To recreate it: `run_train_implicit_v4.bat` (generates the data, trains roberta-base for
3 epochs, about 5-10 minutes on the RTX 3050, writes `models\implicit_clf_v4` and `eval_data\implicit_clf_v4_report.md`), then copy that folder to
`models\implicit_clf`; or copy the folder from the project laptop. Set `AECI_IH_CLF=off` to disable it, or `AECI_IH_CLF=<folder>` to use another.
Round 5 (`run_train_implicit_v5.bat`, writes `models\implicit_clf_v5` and `eval_data\compare_v4_v5.md`) is a candidate that fixes the water-board
false alarm at a cost of one hand100 conversation. `run_aeci.bat` still loads `models\implicit_clf` (round 4). `run_aeci_v5.bat` starts the app with
`AECI_IH_CLF=models\implicit_clf_v5` and prints the model it uses; each learned result also records its model folder name (`learned.model`).
To make v5 the default, copy `models\implicit_clf_v5` over `models\implicit_clf` after keeping a copy of the old one.
The learned model is English only; Hindi/Hinglish calls use the rules. The training data is synthetic, so treat the numbers as behaviour
checks (report section 3b). A rule-side veto lets the model cap weak rule-only flags when it is at least 95% sure the call is ordinary.

## Tools

```
python tools\evaluate_distress.py folders --root my_clips --out eval_data\manifest_own.csv
python tools\evaluate_distress.py score   --manifest eval_data\manifest_own.csv --out eval_data\scores_own.csv
python tools\evaluate_distress.py report  --scores eval_data\scores_own.csv
python tools\eval_self_state.py                       (caller-cannot-leave: rules vs rules + model; needs the model on the GPU)
python tools\make_submission_zip.py                   (builds the submission ZIP, keeps every _backup* folder)
```

## Folders

* `_backup_before_*` : snapshots of the files before each change. They are part of the submission on purpose; do not delete.
* `eval_data/` : evaluation scores and reports. Raw datasets (RAVDESS, CREMA-D, ESC-50) are not included in the ZIP; the fetch
  commands in `tools/evaluate_distress.py` and `tools/fetch_cremad.py` download them again.
* `tests/` : automated tests (laptop, 8 Nov 2026, after Round 5: 1313 passed, 11 skipped, 2 failed; the 2 are the 16 kHz glass-breaking mixtures C and G in `test_panns_real.py`, a known sound-event limitation, see the report section 4; `tests/test_round5.py` alone: 40 passed with `AECI_IH_CLF_TEST=models\implicit_clf_v5`). Any later change needs a fresh laptop run.

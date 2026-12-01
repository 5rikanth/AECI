# AECI merge report: Codex project + Claude fixes -> `aeci_fixed_merged`

Built from two archives, plus the common ancestor used to prove there are no conflicting edits:

| Role | Archive | Files |
|---|---|---|
| **Foundation** | `aeci_fixed.zip` (Codex project) | 221 (+5 vs ancestor) |
| Source of fixes | `aeci_fixes_triton_glass_adapter_asr.zip` (Claude) | 225 (26 vs ancestor: 9 new + 17 modified) |
| Common ancestor (read-only reference) | `aeci_fixed__2_.zip` (your previous upload) | 216 |
| **Result** | `aeci_fixed_merged` | 231 (= 216 + 5 Codex + 9 new Claude + this report) |

## 1. Method (three-way merge, verified by hash)
* Codex's project is the ancestor **plus 5 new files and nothing else**; no existing file was modified.
* Claude's project is the ancestor **plus 26 changed/added files**; nothing deleted.
* SHA-256 comparison of every path: **0 paths changed by both sides, 0 deletions on either side.** There is therefore nothing to
  hand-resolve; the merge is the Codex tree with Claude's 26 files overlaid, then 3 reconciliation edits (section 3).
* The originals (both ZIPs) were only read. Recordings, model weights, checkpoints and adapters were never touched.

## 2. What came from where
### From Codex (5 files, kept byte-identical)
| File | Purpose | Note |
|---|---|---|
| `threat_context_agent.py` | Evidence-grounded threat-context classification (explicit / implicit / non-threat / uncertain) | **Standalone by design**: stdlib-only imports; uses the LLM only through `generate_chat` of an `EmergencyExtractor`. **Not wired** into the pipeline, incident session, GUI or CRCS (confirmed by grep). |
| `evaluate_threat_context.py` | Dataset profiling, group split, metrics, evaluation runner for the detector | Real evaluation needs the ThreatCore CSV and the real LLM: **not run**. |
| `test_threat_context.py` | 19 tests (scripted generator) | Root level; see section 3 |
| `aeci_dashboard.py` | Streamlit visual prototype | **Fictional demonstration data**, not the application. Entry point remains `gui_app.py`. |
| `pytest_results.txt` | Codex's recorded pytest run (277 tests, 41 failed) | Historical, **pre-fix**; left untouched. |

### From Claude (26 files)
| Area | Files | Change |
|---|---|---|
| Full-suite isolation | `tests/stubbing.py` (new), `tests/test_stub_isolation.py` (new), `tests/test_gui_smoke.py`, `tests/test_victim_services.py`, `tests/test_workflow.py` | Tests no longer destroy real `torch` etc. in `sys.modules` (cause of "Only a single TORCH_LIBRARY ... triton") |
| Recordings guard | `tests/conftest.py` | Autouse fixture: no test writes into the real `recordings/` |
| Adapter lookup | `aeci_config.py`, `service_agent.py`, `tests/test_workflow.py` | Env vars read at construction; explicit path > `AECI_SERVICE_LORA` > `AECI_V2_ADAPTER` > defaults; configured-but-missing adapter is flagged (sidebar **error**), never swapped for another copy; lookup patchable so tests use temp folders |
| ASR silence gate | `audio_io.py`, `aeci_pipeline.py`, `incident_session.py`, `gui_app.py`, `tests/test_asr_speech_gate.py` (new) | Second layer behind ingestion validation, same -60 dBFS threshold; distinguishable ASR states; VAD cross-check flag; reasons shown in the conversation log |
| PANNs glass / bandwidth | `acoustic_agent.py`, `gui_app.py`, `tools/make_test_audio.py`, `tools/diagnose_panns.py` (new), `tests/test_panns_events_logic.py` (new), `tests/test_panns_real.py`, `tests/audio/*_32k.wav` (3 new), `tests/audio/manifest.json` | Input-bandwidth metadata + GUI caution; native 32 kHz glass fixtures; per-window diagnostic tool; mocked-score regression tests. **No threshold changed.** |
| Real-model checks | `tests/run_model_checks.py` | ASR silence probes added to `--only asr` |
| Stale test | `tests/test_pipeline.py` | `test_gui_smoke_fake_mode` asserted headings that never existed; corrected |
| Docs | `PROGRESS_LOG.md`, `CHANGES_fullsuite_glass_adapter_asr.md` | |

### Reconciliation edits made during the merge (the only hand edits)
1. `pytest.ini`: `testpaths = tests` -> `testpaths = tests test_threat_context.py`. Without it the root-level threat tests are **never collected** by a plain `python -m pytest` (Codex's own recorded run shows `testpaths: tests`).
2. `README.md`: short "Merged project" section. 3. `PROGRESS_LOG.md`: merge entry appended. This report was added.

## 3. Preservation evidence
Byte-identical to the Codex project (hash-verified): `risk_scoring.py` (CRCS), `fusion_agent.py`, `implicit_help_agent.py`, `conversation_agent.py`,
`rag_retriever.py`, `emergency_processor.py`, `service_merge.py`, `followup_support.py`, `service_agent_enhanced.py`, `ser_qnace_agent.py`, `ser_agent.py`,
`eval_ser_dataset.py`, `orchestrator.py`, `voice_pipeline.py`, `gui_app_fixed.py`, `knowledge_base/`, and the 3 threat-context files.
Changed relative to Codex (all from Claude, all listed above): `gui_app.py`, `aeci_pipeline.py`, `incident_session.py`, `service_agent.py`, `audio_io.py`, `acoustic_agent.py`, `aeci_config.py`.
CRCS formula and weights are untouched.

## 4. Validation performed (this sandbox: no torch, no GPU, no model weights, no checkpoints)
All results below are from **mocked / scripted models and real code paths**, not real models.

| Check | Result |
|---|---|
| Root-level threat-context tests, run explicitly (`python -m pytest test_threat_context.py -v`) | **19 passed** (scripted generator) |
| Targeted: stub isolation 7, workflow 35, victim/services 25, follow-up 17, implicit-help 66, ASR gate 22, PANNs logic 20, CRCS evaluator 36, scoring 16, GUI smoke 6, SER 13+1 skipped, audio I/O 14+3 skipped | all passed |
| **Full suite** `python -m pytest -q --tb=short` from the project root | **334 passed, 19 skipped, 14 failed** (367 collected, includes the 19 root threat tests) |
| Same suite on Claude's tree / Codex's tree (scratch copies) | 14 failed (315 passed, 19 skipped) / 15 failed (248 passed, 14 skipped) |
| Failures introduced by the merge | **0** (merged failing set == Claude tree failing set). The one extra Codex failure, `test_gui_smoke_fake_mode`, is fixed. |
| `recordings/` | **77 files, SHA-256 identical** to the Codex project before and after every run, including the launch checks |
| GUI launch from the merged folder | Fake-model server: health ok, HTTP 200. Real mode with no models: no exception, missing components shown UNAVAILABLE/ERROR |

### The 14 failures and their actual causes
Every one traces to runtime components absent from this sandbox. The acoustic agent itself reports: Silero VAD not installed, `panns_inference` missing,
Cnn14 checkpoints not found, `No module named 'torch'`. They are **not** merge defects.
| Tests | Count | Actual cause |
|---|---|---|
| `test_acoustic.py`: vad_finds_speech, vad_long_pause_located, vad_silence_and_noise_have_no_speech, whisper_level_flagged, noise_only_gets_no_invented_speech_level, speech_level_jump | 6 | Silero VAD needs torch -> VAD unavailable -> VAD-dependent results `None` / energy-gate fallback |
| `test_acoustic.py`: real_cnn14_architecture_runs_windowed, background_event_under_speech_detected_with_oracle, missing_checkpoint_is_unavailable_not_zero, sed_method_mechanics_real_architecture[sed], [both] | 5 | Direct `import torch` / Cnn14 architecture |
| `test_pipeline.py::test_end_to_end_audio_file`, `::test_silent_call_path` | 2 | Pipeline error list contains `acoustic.silence: No module named 'torch'`; silent-call pattern needs the VAD result |
| `test_text_agents.py::test_asr_token_path_with_mocked_transformers_backend` | 1 | Test itself imports torch |
The 19 skips: 14 real-PANNs tests (checkpoint absent) and 5 `importorskip` / dependency skips (incl. the real tiny-Qwen2 LoRA-leak test, which needs torch+peft+transformers).
**Caveat:** I could not run these on a machine with torch, so "environmental" is established from the error messages and the agent's own availability report, not by seeing them pass.

## 5. Real-model checks still OUTSTANDING (not executed anywhere in this merge)
1. Full suite on your machine (`conda activate indicconformer`): confirms the triton fix with real torch and that the 14 sandbox failures pass. The 41-failure run in `pytest_results.txt` pre-dates the fix.
2. `tests\test_panns_real.py`: glass cases C and G (16 kHz) plus the new C32k / G32k / SG32k and the clean-speech / rain negatives. Whether native-rate glass is detected is **unknown**.
3. `python tests\run_model_checks.py --only panns | asr | llm | e2e` (the asr check now probes silence on the real model).
4. `python tests\run_victim_service_real_check.py` and `python tests\run_workflow_real_check.py --turn1 a.wav --turn2 b.wav`: real extraction, V2 LoRA loading, multi-turn flow.
5. Threat-context detector on the **real LLM** (all 19 tests use a scripted generator) and its evaluation on the ThreatCore data (`evaluate_threat_context.py`, needs the dataset).
6. Real-model GUI session (microphone/upload -> ASR -> pipeline -> follow-up -> second turn), including the sidebar adapter message with your real folders.
7. CRCS: no human labels exist, so the evaluator reports no validity metrics (`evaluation/`).
**This project is NOT fully validated.** It is merged, internally consistent and regression-tested with mocks.

## 6. Known limitations / decisions left to you
* The threat-context detector is standalone; whether it should feed the dispatcher UI or the incident session is a design decision I did not make.
* `aeci_dashboard.py` is a fictional-data prototype; do not confuse it with `gui_app.py`.
* Consolidated `service_agent.py` degrades to prompt-only (with an error banner) when a configured adapter is missing; `service_agent_enhanced.py` raises.
* Digital silence is rejected at ingestion ("microphone muted"), so a silent caller turn is not recorded in the conversation.
* Glass-detection root cause (16 kHz fixtures band-limit broadband glass) is measured on the audio, **not confirmed on the model**.

## 7. Run it
```
:: copy the folder next to your adapters, e.g. D:\Final_year_project\claude_finetune\aeci_fixed_merged
conda activate indicconformer
cd /d D:\Final_year_project\claude_finetune\aeci_fixed_merged
setx AECI_V2_ADAPTER "D:\Final_year_project\claude_finetune\files\service_recommender_v2_lora"   (then open a new CMD)
python -m pytest -q --tb=short
python -m pytest test_threat_context.py -v
python -m streamlit run gui_app.py
```

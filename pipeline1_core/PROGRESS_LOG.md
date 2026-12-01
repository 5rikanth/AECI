# AECI progress log (resume point if the context limit is hit again)

## Environment limits (this sandbox)
No GPU, torch, transformers, HF access or adapter weights. Real-model tests can only be run on the user's machine.

## Phase 1 - workflow in gui_app.py
- [x] backup of working files -> `_backup_before_workflow/`
- [x] service_merge.py: adapter "multiple" reconciled with extractor evidence (+ unresolved flag)
- [x] emergency_processor.py: prompt (separate/faithful conditions, attribution, location, dialogue); summarise_people()
- [x] aeci_config.py: service LoRA lookup (env x2 + project/parent/files candidates)
- [x] service_agent.py (the one gui_app.py uses): merge, legacy 7-key adapter prompt, guarded score fallback
- [x] aeci_pipeline.py: analyse_clip() (ASR+acoustic for ONE clip)
- [x] followup_support.py (verbatim from gui_app_fixed.py), incident_session.py (multi-turn engine, headless smoke-tested)
- [x] gui_app.py part 1: session state, sidebar toggles, status helper, incident-based input flow, empty state
- [x] gui_app.py part 2: summary tile, details, briefing, conversation log, follow-up section, contextual-IH + SER panels
- [x] tests/test_workflow.py (18 pass, scripted models); [x] real-check scripts written (NOT RUN here), launch verified (fake server + real-mode degrade)
## Phase 2 - CRCS evaluation (not started)
## Phase 2 - CRCS evaluation: started (reading risk_scoring.py first)
- [x] tools/evaluate_crcs.py written (untested yet)
- [x] tests/test_crcs_eval.py (35 pass); evaluation/ assets + baseline run + findings written
- [x] Phase 2 complete; delivered aeci_workflow_crcs.zip
- [x] 1. triton duplicate registration: root cause = tests/test_gui_smoke _stub popped real modules; fixed via tests/stubbing.py (+ tests/test_stub_isolation.py)
- [x] 2. glass: fixture analysis done; native-rate fixtures + bandwidth flag + logic tests + diagnose tool (real-model verification pending, NOT run here)
- [x] 4. adapter: configured path authoritative + fail-loud in service_agent.py; lookup tests isolated (lora_sandbox)
- [~] 5. ASR gate implemented (aeci_pipeline._asr_stage + classify_asr_stage + VAD cross-check); tests/test_asr_speech_gate.py + SG32k fixture still to write
- [x] 5. ASR gate: tests/test_asr_speech_gate.py (22 pass, mutation-checked). NOTE existing ingestion guard audio_io.validate_audio already rejects peak<-60

## Merge (Codex foundation + Claude fixes)
- [x] three-way merge verified by hash (0 overlapping paths); pytest.ini now collects root-level test_threat_context.py
- [x] full suite 334 passed / 19 skipped / 14 failed (all 14 need torch / Silero / PANNs, absent in the merge sandbox); recordings identical
- [ ] real-model checks outstanding: see MERGE_REPORT.md section 5

# Workflow integration + CRCS evaluation (this delivery)

Run the GUI:            python -m streamlit run gui_app.py
Real-model checks:      python tests\run_victim_service_real_check.py
                        python tests\run_workflow_real_check.py --turn1 first.wav --turn2 answer.wav
CRCS baseline:          python tools\evaluate_crcs.py
CRCS with labels:       python tools\evaluate_crcs.py --labels evaluation\labels.csv --split dev
Annotation template:    python tools\evaluate_crcs.py --make-template evaluation\labels_template.csv
Unit/mocked tests:      python -m pytest tests -q

New files: incident_session.py, followup_support.py, tests/test_workflow.py, tests/test_crcs_eval.py,
           tests/run_workflow_real_check.py, tools/evaluate_crcs.py, evaluation/*, PROGRESS_LOG.md
Modified:  gui_app.py, aeci_pipeline.py (+analyse_clip only), aeci_config.py (service LoRA lookup only), service_agent.py,
           service_merge.py, emergency_processor.py, tests/run_victim_service_real_check.py, tests/fakes.py (FakeASR.unload)
Unchanged in this delivery: risk_scoring.py + fusion_agent.py (byte-identical to the original upload: CRCS formula, weights,
           fusion), gui_app_fixed.py (reference GUI), implicit_help_agent.py, ser_qnace_agent.py
Backups:   _backup_before_workflow/, _backup_before_victim_service_fix/

Note: the existing test tests/test_pipeline.py::test_gui_smoke_fake_mode writes fake-model results into recordings/.
tools/evaluate_crcs.py excludes (and lists) any result produced by a fake/scripted ASR model.

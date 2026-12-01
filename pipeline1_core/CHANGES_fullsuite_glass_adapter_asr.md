# Full-suite isolation, glass (PANNs), adapter lookup, ASR silence gate

## Root causes
1. **Full suite: "Only a single TORCH_LIBRARY ... triton"** - tests/test_gui_smoke.py `_stub()` overwrote sys.modules["torch"]
   (and fusion_agent, acoustic_agent, qwen_asr, ...) with fakes WITHOUT saving the originals, and teardown `pop`ped them. Once
   real torch had been imported by an earlier test it was deleted from sys.modules; the next `import torch` re-ran PyTorch's init.
   Fix: tests/stubbing.py saves/restores the exact original module objects. Reproduced with a probe that raises like torch does.
2. **Glass (cases C, G)**: NOT a threshold/grouping/hysteresis bug (events are per-label, speech only annotates, no cross-class
   suppression: tests/test_panns_events_logic.py). Your scores (0.029/0.022/0.013) are model outputs far below onset 0.20.
   Measured: the fixtures are 16 kHz (make_test_audio.py SR=16000) so the 44.1 kHz glass clip loses 22.5% of its power and has a
   ~50 dB hole in PANNs' 8.5-14 kHz mel bins; the resampler itself is clean (0.00 dB passband loss). Tonal siren/alarm survive
   that, broadband glass may not. NOT yet confirmed on the real model: use tests/test_panns_real.py (C32k/G32k/SG32k) and
   tools/diagnose_panns.py. No threshold was changed.
3. **Adapter test**: the test asserted "not found" but the real folders (copies A and B) exist among the default candidates.
   The lookup is now fully patchable (aeci_config.WSL_DEFAULT_SERVICE_LORA, PROJECT_DIR, _PARENT) and tests use temp dirs.
   Also fixed in service_agent.py: path resolved at construction (not import), explicit env vars are authoritative (a typo is
   reported, never swapped for another copy), misconfiguration shown as an ERROR in the sidebar.
4. **ASR silence**: a guard already existed at INGESTION (audio_io.validate_audio rejects peak < SILENT_PEAK_DBFS=-60 as
   InvalidRecording) but nothing in aeci_pipeline / asr_agent / incident_session. Added a second layer in _asr_stage with the SAME
   threshold plus distinguishable statuses and a VAD cross-check flag.
5. tests/test_pipeline.py::test_gui_smoke_fake_mode asserted headings that never existed in gui_app.py; corrected the two names.

## Modified
aeci_config.py, acoustic_agent.py (input_bandwidth metadata), aeci_pipeline.py, audio_io.py, gui_app.py, incident_session.py,
service_agent.py, tools/make_test_audio.py (+ --native-events), tests/test_gui_smoke.py, tests/test_pipeline.py,
tests/test_victim_services.py, tests/test_workflow.py, tests/test_panns_real.py,
tests/run_model_checks.py, tests/conftest.py (recordings leak guard), PROGRESS_LOG.md
## Added
tests/stubbing.py, tests/test_stub_isolation.py, tests/test_panns_events_logic.py, tests/test_asr_speech_gate.py,
tools/diagnose_panns.py, tests/audio/{C_speech_glass_32k,G_speech_siren_glass_alarm_32k,S_silence_glass_32k}.wav (+ manifest entries)
Neither real adapter folder nor any model weight was read or modified. recordings/ is exactly the 77 files of your upload.

## Run on your machine
python -m pytest -q --tb=short
python tests\run_model_checks.py --only panns
python tests\run_model_checks.py --only asr
python tests\run_model_checks.py --only llm
python tests\run_model_checks.py --only e2e
python tools\diagnose_panns.py tests\audio\C_speech_glass.wav tests\audio\C_speech_glass_32k.wav --at 9 --window 4
python tools\diagnose_panns.py tests\audio\A_speech_only.wav tests\audio\F_speech_rain_noise.wav tests\audio\C_speech_glass_32k.wav --margin
setx AECI_V2_ADAPTER "D:\Final_year_project\claude_finetune\files\service_recommender_v2_lora"    (then open a NEW CMD window)

# AECI Conversational Emergency Intelligence Agent

A real-time, audio-based emergency detection and conversational agent (academic prototype). It listens to
environmental audio, detects emergency-related sounds **independently of speech recognition**, understands what the
caller says, recognises implicit / coded requests for help, asks one short (preferably yes/no) question at a time,
speaks its responses, decides when it has enough information, and asks the caller's permission to finish.

> **Safety.** Decision support only. It never contacts emergency services or dispatches responders. Escalation is a
> *recommendation* that needs human confirmation. Detections are evidence, not proof; uncertain sounds are always
> worded as "may be" / "consistent with". Silence is never treated as "safe".

This project is independent of the original AECI project (`C:\AECIfinal\aeci_submission_2026-11-08_final\aeci_fixed_merged`),
which was only read, never modified. Its ESC-50 test fixtures were copied (read-only copy) into `tests/audio/original_fixtures`.

## Folder structure

```
AECI_Conversational_Agent/
├─ aeci_agent/
│  ├─ config.py                  settings loader (config/default.yaml + optional config/local.yaml)
│  ├─ cli.py                     command line: devices | analyze | live | file
│  ├─ acoustic/
│  │  ├─ events.py               cue taxonomy (AudioSet labels → cue groups, thresholds, confusers, wording)
│  │  ├─ cnn14.py                PANNs Cnn14 network (architecture; weights from ~/panns_data)
│  │  ├─ panns_detector.py       windowed tagging, hysteresis events, confuser handling
│  │  ├─ dsp_cues.py             model-free impulse / beeping-alarm / siren-sweep detectors
│  │  ├─ vocal_effort.py         shout/scream vs loud speech (pitch, spectral tilt; not volume)
│  │  ├─ aggregator.py           fusion: corroboration, composites (aggression, repeated impacts, distressed voice)
│  │  └─ streaming.py            live detector on a continuous 32 kHz stream
│  ├─ audio/   capture.py (microphone, file source) · vad.py (Silero VAD end-pointing) · io.py
│  ├─ speech/  asr.py            faster-whisper small.en, CPU int8 (optional)
│  ├─ nlu/     text.py · yesno.py · slots.py · implicit_cues.py · analyzer.py
│  ├─ reasoning/ fusion.py       evidence fusion → hypotheses, classification, escalation recommendation
│  ├─ dialogue/  incident_state.py · question_bank.py · policy.py · manager.py
│  ├─ services/  rules.py (transparent rules) · lora_model.py (reused V2 LoRA) · engine.py · knowledge_base/
│  ├─ tts/       speaker.py      Windows SAPI TTS + interruptible playback
│  └─ engine/    live_engine.py · session_store.py
├─ dashboard/   app.py · components.py        Streamlit dashboard
├─ config/      default.yaml
├─ tests/       test_acoustic_real.py · test_nlu.py · test_dialogue.py · test_silence_mic.py ·
│               test_e2e_audio.py · test_dashboard_smoke.py · audio/original_fixtures/
├─ tools/       fetch_test_audio.py · make_mixtures.py · evaluate_acoustic.py · run_scenarios.py
├─ docs/        IMPLEMENTATION_PLAN.md · ARCHITECTURE.md · MODEL_EVALUATION.md · eval/ (measured results)
├─ data/        (downloaded test audio: ESC-50, Commons clips, mixtures - not part of the code)
├─ sessions/    (saved conversations: summary JSON, state JSON, transcript, 32 kHz recording)
├─ setup.ps1 · run_dashboard.ps1 · run_tests.ps1 · requirements.txt · requirements.lock.txt
```

## Installation (Windows, PowerShell)

```powershell
cd C:\AECIfinal\AECI_Conversational_Agent
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` does exactly this (the manual equivalent):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt          # CPU PyTorch; the GPU is not needed
# models + test data (each step is skipped if already present)
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')"
.\.venv\Scripts\python.exe tools\fetch_test_audio.py                   # Wikimedia Commons clips
.\.venv\Scripts\python.exe tools\make_mixtures.py                      # speech + event mixtures (needs ESC-50)
```

Note: `python` on this laptop is Python 3.14; the project uses **Python 3.12 via `py -3.12`** inside `.venv`.

### Required model downloads

| Model | Size | Where | Status on this laptop |
|---|---|---|---|
| PANNs Cnn14 `Cnn14_mAP=0.431.pth` + `class_labels_indices.csv` | 327 MB | `%USERPROFILE%\panns_data` | already present (reused) |
| faster-whisper `small.en` (CTranslate2) | ~480 MB | Hugging Face cache | downloaded during this build |
| Silero VAD (ONNX) | 2 MB | inside the `silero-vad` pip package | installed |
| Qwen2.5-1.5B-Instruct (base of the service model) | 3.1 GB | Hugging Face cache | already present (reused) |
| Service recommender V2 LoRA adapter | 74 MB | `C:\AECIfinal\service_recommender_v2_lora\service_recommender_v2_lora` (path in `config/default.yaml`) | already present (reused, not retrained) |
| Windows SAPI voices (David, Zira) | - | Windows | built in |

No GPU memory is used: PANNs (~70 ms per 2 s window), Whisper (int8) and VAD all run on the CPU.
To try the GPU for PANNs, install a CUDA build of PyTorch and set `acoustic.device: cuda` (about 300 MB of VRAM).

### Datasets

No training was done, so no training dataset is needed. Test audio (not redistributed):
* **ESC-50** (Piczak 2015, CC BY-NC 3.0, ~600 MB): `data/esc50_extract` - used for evaluation and mixtures.
* **Wikimedia Commons** clips (CC BY-SA 4.0 / CC0, licences recorded in `data/test_clips/manifest.json`): a 9 mm
  gunshot recording, a crowd, and spoken-word negatives.
* **Original project fixtures** (team speech recordings + ESC-50 mixtures), copied to `tests/audio/original_fixtures`.
* ASVP-ESD is **not** used.
* Missing: verified real **screaming, shouting and explosion** recordings. With a free Freesound API key:
  `$env:FREESOUND_API_KEY="..."; .\.venv\Scripts\python.exe tools\fetch_test_audio.py --freesound` (CC0 clips only).

## Running

```powershell
# Dashboard (live microphone, file upload, saved sessions) -> http://localhost:8501
.\run_dashboard.ps1
#   = .\.venv\Scripts\streamlit.exe run dashboard\app.py

# Live conversation in the terminal (microphone + speakers)
.\.venv\Scripts\python.exe -m aeci_agent.cli devices                 # list microphones
.\.venv\Scripts\python.exe -m aeci_agent.cli live                    # default microphone
.\.venv\Scripts\python.exe -m aeci_agent.cli live --device 14        # a specific microphone

# Recorded audio through the full engine (VAD -> ASR -> dialogue), or acoustic analysis only
.\.venv\Scripts\python.exe -m aeci_agent.cli file tests\audio\original_fixtures\sources\speech_english.wav
.\.venv\Scripts\python.exe -m aeci_agent.cli analyze data\mixtures\speech_glass_snr+0.wav

# Tests and evaluations
.\run_tests.ps1
.\.venv\Scripts\python.exe tools\evaluate_acoustic.py esc50          # ~15-25 min on CPU
.\.venv\Scripts\python.exe tools\evaluate_acoustic.py mixtures
.\.venv\Scripts\python.exe tools\run_scenarios.py                    # writes docs\eval\scenario_transcripts.md
```

**Microphone note (measured on this laptop):** every input device (Intel microphone array through MME, DirectSound
and WASAPI, and the Rockerz 110 headset) delivered pure digital silence (-97 dBFS). That pattern means Windows is
blocking desktop apps from the microphone: *Settings → Privacy & security → Microphone → "Let desktop apps access
your microphone" = On* (and check the mute key). The engine detects this and shows "microphone delivers digital
silence ... muted or blocked" instead of treating the room as quiet. Use a headset: laptop speakers leak the agent's
voice into the microphone (an echo guard ignores audio that starts during the agent's speech unless it is a barge-in).

## Configuration

`config/default.yaml` (override in `config/local.yaml`): capture rate and devices, PANNs window/hop/device, VAD
end-of-turn silence, ASR model, TTS voice/rate/barge-in, the **silence policy** (`silence_reprompt_s` 8 s,
`silence_yesno_hint_s` 16 s, `silence_review_s` 30 s), and the reasoning thresholds.

## Emergency service recommendations

Each incident gets per-service cards (Fire and Rescue, Ambulance and EMS, Police) with role, reason, evidence,
confidence, priority, missing information and human-confirmation status. They come from **transparent rules**
(always labelled "rule-based"), corroborated by the **reused V2 LoRA service model**, whose opinion is shown
separately. The model runs in the background (~25 s on CPU, ~6 GB RAM) and can be switched off in the sidebar.
Ambiguous situations get *provisional* cards and clarification first. See
[docs/SERVICE_RECOMMENDATIONS.md](docs/SERVICE_RECOMMENDATIONS.md).

```powershell
.\.venv\Scripts\python.exe tools
un_service_cases.py            # the 7 required cases, rules + model
.\.venv\Scripts\python.exe tools
un_service_cases.py --no-model # rules only
```

## Emergency service recommendations

Each incident gets per-service cards (Fire and Rescue, Ambulance and EMS, Police) with role, reason, evidence,
confidence, priority, missing information and human-confirmation status. They come from **transparent rules**
(always labelled "rule-based"), corroborated by the **reused V2 LoRA service model**, whose opinion is shown
separately. The model runs in the background (~25 s on CPU, ~6 GB RAM) and can be switched off in the sidebar.
Ambiguous situations get *provisional* cards and clarification first. Details:
[docs/SERVICE_RECOMMENDATIONS.md](docs/SERVICE_RECOMMENDATIONS.md).

```powershell
.\.venv\Scripts\python.exe tools\run_service_cases.py              # the 7 required cases, rules + model
.\.venv\Scripts\python.exe tools\run_service_cases.py --no-model   # rules only
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)
for the measured results and model limitations.

## Test results (actual run, 9 Nov 2026, `docs/eval/pytest_results.txt`)

**107 passed, 2 skipped, 0 failed** in 4 min 10 s (`.\run_tests.ps1`, including the real service-model tests).

| # | Required test | Test(s) | Audio used | Result |
|---|---|---|---|---|
| 1 | Shouting | `test_loud_ordinary_speech_is_not_shouting`, `test_shout_proxy_fixture_not_overclaimed`, `test_real_shouting_detected` | real speech at +14 dB; original proxy fixture | 2 pass; **real-shouting detection skipped (no verified recording)** |
| 2 | Screaming | `test_real_screaming_detected`, `test_crying_detected_esc50`, `test_crying_under_speech` | ESC-50 | crying pass; **scream skipped (no verified recording)** |
| 3 | Glass breaking | `test_glass_in_silence`, `test_glass_under_speech_32k`, `test_glass_mixture[0,-6,-12]`, `test_glass_esc50_rate` | ESC-50 | pass |
| 4 | Gunshot | `test_gunshot_real_clip`, `test_gunshot_under_speech[0,-6]`, `test_spoken_word_gunshot_is_not_gunfire` | Commons 9 mm recording | pass |
| 5 | Siren | `test_siren_under_speech_fixture`, `test_siren_mixture` (2 clips × 2 levels) | ESC-50 | pass |
| 6 | Alarm | `test_clock_alarm_under_speech`, `test_smoke_alarm_beeps` | ESC-50; synthetic T3 beeps | pass |
| 7 | Multiple simultaneous events | `test_multiple_events_siren_glass_alarm` | ESC-50 mixture | pass |
| 8 | Speech with background noise | `test_no_critical_false_alarm` (8 files), `test_asr_speech_with_rain_background` | rain, keyboard, pink noise, whisper | pass |
| 9 | Implicit pizza-order distress | `test_implicit_pizza_distress`, `test_e2e_pizza_coded_audio` | spoken audio → ASR | pass |
| 10 | Normal pizza order | `test_normal_pizza_order`, `test_e2e_normal_order_audio` | spoken audio → ASR | pass |
| 11 | Caller confirms danger | `test_caller_confirms_danger_with_gunfire`, `test_e2e_gunfire_audio` | gunshot mixture | pass |
| 12 | Caller denies emergency | `test_caller_denies_emergency_quiet`, `test_caller_denies_but_glass_and_shouting_audio` | glass mixture | pass (denial with alarming audio → human review) |
| 13 | Injuries | `test_caller_reports_injuries` | siren mixture | pass |
| 14 | Location given gradually | `test_location_gradually`, `test_location_merges_gradually` | - | pass |
| 15 | Yes/no-only caller | `test_yes_no_only_caller_reaches_completion` | gunshot mixture | pass |
| 16 | Completion question | `test_completion_question_and_accept`, `test_never_ends_by_turn_count` | - | pass |
| 17 | Caller rejects completion | `test_caller_rejects_completion`, `test_new_critical_info_during_completion_reopens` | - | pass |
| 18 | Silence and microphone failure | `test_silence_policy_escalates_without_assuming_safe`, `test_tapping_after_silence_hint`, `test_mic_failure_marks_review`, `test_engine_mic_cannot_open`, `test_engine_mic_dies_midway` | - | pass |
| - | Live engine on a real recording | `test_live_engine_on_real_recording` | team recording → VAD → ASR → dialogue → saved session | pass |
| - | TTS + barge-in stop | `test_tts_and_interruptible_playback` | SAPI | pass |
| - | Dashboard | `test_dashboard_renders_idle`, `test_dashboard_renders_session` (all sections A-G) | - | pass |
| S1-S7 | Service recommendations (fire, accident, gunshot, glass only, medical, normal order, ambiguous pizza) | `tests/test_services.py` (12 tests), `tests/test_services_model.py` (3 tests, real LoRA) | gunshot, glass, siren mixtures | pass |
| - | Full flow: audio → detection → conversation → extraction → recommendation → dashboard | `test_full_flow_audio_to_dashboard` | spoken call + smoke-alarm beeps → VAD/ASR → Fire and Rescue card on the dashboard | pass |

Acoustic evaluations: ESC-50 critical false alarms **358 → 45 clips** of 2000 after calibration; speech mixtures
23/30; details and limitations in [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

## Implemented vs incomplete

**Implemented and tested**
* Acoustic monitoring independent of ASR: PANNs Cnn14 on 32 kHz windows + DSP cues + vocal effort, with timestamps,
  confidence, evidence, uncertainty, multiple simultaneous events, corroboration and confuser handling; also runs when
  the model fails (signal analysis only).
* Speech understanding (faster-whisper, optional) and rule-based NLU: yes/no in context, location built up across
  turns, people count, injuries, danger, threat nearby, incident type, cannot-speak-freely, implicit/coded cues.
* Evidence fusion of speech + acoustics + conversation history → hypotheses, classification, uncertainty, human-review
  reasons, escalation *recommendation* (human confirmation only).
* Multi-turn conversation manager: one short question per turn, YES/NO preferred with fallbacks, no repeats,
  clarification of unclear speech, yes/no mode for callers who cannot speak freely, exact completion question,
  accept/reject handling, no turn limit, configurable silence policy, microphone-failure handling.
* Live engine: microphone capture (32 kHz, channel/rate fallbacks, muted-microphone detection), Silero VAD
  turn-taking, interruptible SAPI TTS with barge-in and echo guard, session recording and JSON summaries.
* Streamlit dashboard (live monitoring, conversation, incident intelligence, completion, saved sessions, file upload,
  human escalation confirmation) and CLI.

**Incomplete / not validated**
* Scream, shout and explosion detection: implemented but **not validated on real recordings** (none available).
* A live conversation with a real microphone has **not** been run on this laptop: Windows currently delivers silence
  from every microphone (privacy setting or mute). The same engine was verified with recorded audio.
* Barge-in with laptop speakers depends on a simple level-based echo guard (no acoustic echo cancellation).
* English only; Hindi/Hinglish (supported by the original project) is not.
* No trained classifier for aggression or adult distressed voice (composite rules only); no fine-tuning done.
* ASR latency is about 4 s per turn on this CPU.

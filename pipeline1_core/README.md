# AECI — Adaptive Emergency Call Intelligence

> **Current guide for the final submission: see `README_FINAL.md`** (run steps, features added in the final week, evaluation and limits). The rest of this file is the original engineering audit.

AECI is a multi-agent framework for real-time emergency speech understanding and dispatcher decision support. It is **assistive, never autonomous**: every output is evidence plus a transparent confidence indicator for a human dispatcher, who makes the decision.

```
streamlit run gui_app.py            # dispatcher console
python voice_pipeline.py            # terminal version
python -m pytest                    # tests
python tests/run_model_checks.py    # checks that need the real models
```

---

## 1. Audit of the uploaded project

### Execution path before the changes

```
gui_app.py / gui_app_fixed.py / Gui_app_2.py      (3 competing Streamlit apps)
   └─ parec --device=RDPSource  → raw PCM → ffmpeg → temp WAV   (hard-coded source)
        ├─ Qwen3ASRModel.transcribe(wav)          → text
        ├─ EmergencyExtractor.extract(text)       (Qwen2.5-1.5B, prompted)
        ├─ ServiceAgent.recommend(text, extr)     (same model + V2 LoRA, knowledge_base/*.txt)
        ├─ AcousticAgent.analyze(wav)             (Silero VAD, whole-file dBFS, PANNs clip-level)
        └─ fusion_agent.fuse(...)                 (rule-based merge)
voice_pipeline.py      same chain in a terminal loop
orchestrator.py        text-only chain (extractor → service → fuse)
```

### Problems found (all verified, not assumed)

| # | Problem | Where | Effect |
|---|---|---|---|
| 1 | PANNs ran once on the whole clip. Cnn14 pools its feature map over time as max + **mean**, so a 3 s siren under 15 s of speech is diluted. | `acoustic_agent._analyze_events` | Background events missed; no timestamps. |
| 2 | All three GUIs read `event["probability"]`, but the agent writes `"score"`. | GUIs | PANNs detections always displayed as **0 %**. |
| 3 | `panns_inference` runs `wget` for the label CSV **at import time** and for the checkpoint in the constructor. Offline, `wget -O` leaves an **empty file**, and later runs then fail with confusing errors. | installed `panns_inference 0.1.1` | "PANNs has problems". |
| 4 | Whisper detection used the mean dBFS of the **whole file**, silence included. | `_analyze_volume` | Any call with pauses looks quieter; false "possible whisper". |
| 5 | `PeftModel.from_pretrained(extractor.model, …)` injects LoRA layers **into the extractor's model object in place**. | `service_agent.py` | Every extraction after start-up silently ran through the service-recommender LoRA (reproduced with a tiny Qwen2 + LoRA; see `tests/test_text_agents.py::test_service_lora_no_longer_leaks_into_extractor`). |
| 6 | `service_agent_enhanced.py` "service scores" were hard-coded: 0.8 for the chosen service, the rest split evenly. | `_score_candidates` | Fabricated confidence bars in `gui_app_fixed.py` / `Gui_app_2.py`. |
| 7 | `rag_retriever.load_kb()` needs `knowledge_base/*.txt`, which was not in the ZIP. | ZIP | Service agent crashed at start-up unless the folder existed elsewhere. |
| 8 | Recording was hard-coded to `parec --device=RDPSource`, with no device list, validation or silence check. | all GUIs, `voice_pipeline.py` | Silent or empty recordings were passed on to ASR. |
| 9 | Silero VAD counted leading/trailing silence (record-button latency) as a "long pause". | `_analyze_silence` | False long-pause flags. |
| 10 | `except Exception: pass` in the recorder clean-up; `st.error` followed by `None` returns elsewhere. | GUIs | Failures were silent or lost their cause. |

### GitHub (`5rikanth/AECS`) versus the ZIP

- **ASR:** the same `moorlee/qwen3-asr-0.6b-hinglish` model and the same parec recorder. There is **no newer ASR code**; `multilingual_asr_test.py` and `benchmark/` are IndicConformer/Google benchmark scripts.
- **Taken from GitHub:**
  - `knowledge_base/*.txt` (fixes problem 7)
  - the prompt-only service-agent path, now a fallback when the LoRA folder is missing
  - `audio/{English,Hindi,Hinglish}.m4a`, used as real caller speech in the tests
- **Kept from the ZIP:** everything newer — acoustic agent, fusion with acoustic input, the V2 LoRA service agent and the sourced JSON protocols.

---

## 2. Final architecture

```
     LIVE AUDIO  (browser mic │ server mic (sounddevice) │ PulseAudio │ file)
                         │
         audio_io: ORIGINAL kept → VALIDATE → 16 kHz mono PCM-16 MASTER
                         │
          ┌──────────────┴───────────────┐   (parallel threads)
         ASR                       ACOUSTIC AGENT
   asr_agent (Qwen3-ASR)     Silero VAD │ active-speech dBFS │ level change
   + token confidence*       PANNs Cnn14: 2 s windows, 0.5 s hop → timed events
          │                              │
   ┌──────┼────────────────┬─────────────┤
Emergency  Conversation +   Protocol      │
extraction implicit-help    retrieval     │
(Qwen2.5)  (lexicons + same (JSON         │
Service    LLM, quote-      protocols)    │
agent      verified)                      │
   └──────┴────────┬───────┴──────────────┘
          risk_scoring  (deterministic, no LLM)
          fusion_agent  → dispatcher-support text
                   │
            DISPATCHER UI → HUMAN DECISION
```
\* Used when available; see §11.

A single loaded Qwen2.5-1.5B serves the extractor, the service agent (with the LoRA **disabled** for the other two uses) and the cue analysis. VAD and PANNs run on CPU. The ASR (~1.5 GB) and Qwen2.5 fp16 (~3 GB) together fit the RTX 3050's 6 GB. All models load lazily, once.

### Dependency map (final)

| Module | Imports | Imported by |
|---|---|---|
| `aeci_config.py` | – | everything |
| `aeci_status.py` | – | audio_io, acoustic_agent, asr_agent, conversation_agent, aeci_pipeline |
| `audio_io.py` | numpy, scipy, soundfile, sounddevice*, parec/pactl*, ffmpeg* | gui_app, voice_pipeline, aeci_pipeline, acoustic_agent, tools |
| `acoustic_agent.py` | silero_vad (or torch.hub), panns_inference.models, torch | aeci_pipeline |
| `asr_agent.py` | qwen_asr, torch | aeci_pipeline |
| `emergency_processor.py` | transformers, torch | aeci_pipeline, service_agent (via extractor), orchestrator |
| `service_agent.py` | peft*, rag_retriever | aeci_pipeline, orchestrator |
| `conversation_agent.py` | (extractor.generate_chat) | aeci_pipeline |
| `rag_retriever.py` | – | service_agent, aeci_pipeline |
| `risk_scoring.py` | aeci_config, rag_retriever | aeci_pipeline, gui_app, voice_pipeline |
| `fusion_agent.py` | – | aeci_pipeline, orchestrator |
| `aeci_pipeline.py` | all agents | gui_app, voice_pipeline, tests |

\* optional; each one reports itself as `unavailable` with the fix when missing.

---

## 3. Project structure

```
aeci/
├── gui_app.py               canonical Streamlit dispatcher console
├── voice_pipeline.py        terminal version (same pipeline)
├── aeci_pipeline.py         the single execution path
├── aeci_config.py           ALL tunables: models, paths, thresholds, RISK_WEIGHTS
├── aeci_status.py           ok / unavailable / error / skipped / not_applicable
├── audio_io.py              devices, recording, validation, 16 kHz master, AudioStore
├── acoustic_agent.py        VAD, dBFS, level change, temporal PANNs
├── asr_agent.py             Qwen3-ASR wrapper (+ token-confidence path)
├── emergency_processor.py   Qwen2.5 extractor (original + LoRA isolation)
├── service_agent.py         service recommendation (LoRA or prompt-only)
├── conversation_agent.py    conversational + implicit-help cues
├── rag_retriever.py         KB notes + sourced protocol matching
├── risk_scoring.py          Composite Risk Confidence Score
├── fusion_agent.py          final merge + dispatcher-support text
├── orchestrator.py          text-only CLI (unchanged)
├── knowledge_base/          *.txt (from GitHub) + protocols/*.json (sourced, SOURCES.md)
├── assets/class_labels_indices.csv   AudioSet labels (stops panns_inference's wget)
├── tools/  mic_check.py · make_test_audio.py · setup_virtual_mic.sh
├── tests/  pytest suites · fakes.py · run_model_checks.py · audio/ (corpus + manifest)
├── legacy/ retired files with reasons (legacy/README.md)
├── .streamlit/config.toml   dark theme
└── requirements.txt · pytest.ini · .gitignore
```

## 4. Files changed / added / left unchanged

**Changed**
- `acoustic_agent.py`: rewritten implementation; the concept is unchanged (Silero VAD + RMS/dBFS + PANNs).
- `emergency_processor.py`: adds `generate_chat()` and LoRA isolation. Prompt, schema and parsing are unchanged.
- `service_agent.py`: LoRA or prompt-only fallback, reports `adapter_used`, registers the adapter so the extractor can disable it. The prompt is unchanged.
- `fusion_agent.py`: the service and severity rules are unchanged; it now takes the new acoustic structure and adds risk, cues, protocols and dispatcher-support text.
- `rag_retriever.py`: original functions unchanged; adds `load_protocols` and `match_protocols`.
- `gui_app.py`: canonical GUI, rebuilt.
- `voice_pipeline.py`: CLI on the new pipeline.

**Added**
- Core modules: `aeci_config.py`, `aeci_status.py`, `audio_io.py`, `asr_agent.py`, `conversation_agent.py`, `risk_scoring.py`, `aeci_pipeline.py`
- `tools/*`, `tests/*`, `assets/…csv`, `knowledge_base/*.txt`
- `.streamlit/config.toml`, `requirements.txt`, `pytest.ini`, `.gitignore`, `legacy/README.md`

**Moved**
- The seven JSON protocols and their sources note → `knowledge_base/protocols/`
- Superseded files → `legacy/` (see `legacy/README.md`). Nothing was deleted.

**Left unchanged:** `orchestrator.py`. Its `--severity-model` option imports `severity_fusion_model.py`, which is **not in the ZIP or on GitHub**, so that option fails until the file is added.

The first git commit in this folder is the ZIP exactly as uploaded, so `git diff` shows every change.

---

## 5. Install (WSL / Ubuntu, existing conda env)

```bash
conda activate indicconformer          # your env with torch/transformers/qwen-asr
cd aeci
sudo apt install -y ffmpeg libportaudio2 libasound2-plugins pulseaudio-utils
pip install -r requirements.txt
pip install --no-deps panns-inference silero-vad    # --no-deps: do not touch torch
# PANNs checkpoint (once, ~330 MB):
mkdir -p ~/panns_data
wget -O ~/panns_data/Cnn14_mAP=0.431.pth "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
# optional, for PANNs method "sed":
wget -O ~/panns_data/Cnn14_DecisionLevelMax.pth "https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
# if your LoRA is not at /mnt/d/Final_year_project/claude_finetune/service_recommender_v2_lora:
export AECI_SERVICE_LORA=/path/to/service_recommender_v2_lora
```
Watch the pip output for any line that **changes** torch, numpy or transformers. "Requirement already satisfied" is fine.

## 6. Run

```bash
streamlit run gui_app.py
```
For the demo, choose **Browser microphone**. On WSL the browser runs on Windows and reaches the real mic directly, which makes it the most reliable path. Record, stop, then click **Analyse this recording**. **Server microphone** lists PortAudio devices by index; **PulseAudio** lists sources (for example `RDPSource`). **Sample call** analyses the bundled test calls. **Typed transcript** accepts `D:`/`C:` dialogue.

```bash
python voice_pipeline.py --list-devices
python voice_pipeline.py --device 3            # or: --backend parec --device RDPSource
python voice_pipeline.py --file tests/audio/G_speech_siren_glass_alarm.wav
```
Every call writes `recordings/<time>_original.*`, `…_master16k.wav` and `…_result.json`, the full evidence log.

## 7. Tests

```bash
python -m pytest                                   # 86 tests (2 need the virtual mic) + 9 real-PANNs tests
python -m pytest tests/test_panns_real.py -v -s    # runs once the checkpoint is present
bash tools/setup_virtual_mic.sh && AECI_TEST_VIRTUAL_SINK=virtspk python -m pytest tests/test_audio_io.py
python tests/run_model_checks.py                   # real ASR / LLM / PANNs / end-to-end → tests/model_check_report.json
python tools/make_test_audio.py                    # rebuild the test corpus
```

| # | Requirement | Test(s) |
|---|---|---|
| 1 | Device enumeration | `test_list_audio_devices_structure`, `test_missing_portaudio_is_reported`, `test_bad_device_index_gives_diagnostic` |
| 2 | Recording | `test_record_through_virtual_mic[sounddevice/parec]`, `test_record_audio_blocking_api` |
| 3–5 | WAV validity, sample rate, mono | `test_master_is_valid_16k_mono_pcm16[8k…48k]`, `test_audiostore_32k_cached`, `test_prepare_from_m4a_file`, `test_browser_bytes_path` |
| 6 | Silence detection | `test_silent_recording_is_rejected`, `test_too_short_and_clipping`, `test_quiet_but_real_signal_not_called_silent` |
| 7 | VAD | `test_vad_finds_speech`, `test_vad_long_pause_located`, `test_vad_silence_and_noise_have_no_speech` |
| 8 | Low-volume speech | `test_whisper_level_flagged`, `test_normal_level_not_flagged_even_with_pauses`, `test_noise_only_gets_no_invented_speech_level`, `test_speech_level_jump` |
| 9 | PANNs background events | mechanics: `test_real_cnn14_architecture_runs_windowed`, `test_background_event_under_speech_detected_with_oracle`, … · real model: `tests/test_panns_real.py` cases A–G |
| 10 | Event timestamps | `test_event_timestamps_within_one_hop[5 cases]`, `test_hysteresis_and_merge_units`, `test_persistent_vs_episodic_and_grouping` |
| 11 | Transcript generation | `test_asr_*` (fallback, crash, token-score path on a mocked backend) · real: `run_model_checks.py --only asr` |
| 12 | Emergency extraction | `test_extractor_json_parsing_and_normalisation`, `test_service_lora_no_longer_leaks_into_extractor` · real: `--only llm` |
| 13 | Conversational cues | 11 tests in `test_text_agents.py` (Hinglish lexicons, Q-A turns, LLM quote verification) |
| 14 | Confidence calculation | `test_composite_matches_hand_calculation`, `test_weights_valid_and_sum_to_one`, … (`test_scoring.py`) |
| 15 | Missing-model handling | `test_missing_component_is_renormalised_not_zero`, `test_partial_acoustic_reduces_coverage_only`, `test_missing_checkpoint_is_unavailable_not_zero`, `test_truncated_checkpoint_detected`, `test_model_crash_is_error_not_silence`, `test_empty_labels_csv_repaired`, `test_asr_crash_does_not_kill_pipeline` |
| 16 | End to end | `test_pipeline.py` (audio → final, missing PANNs, silent call, typed dialogue, LLM disabled, **GUI smoke test** via Streamlit AppTest) · real: `--only e2e` |

Test audio is **real speech** (the team's English/Hindi/Hinglish recordings from GitHub) mixed with **real ESC-50 clips** (siren, glass breaking, clock alarm, rain; CC BY-NC, see `tests/audio/sources/NOTICE.md`). It also includes synthetic smoke-alarm beeps, silence and noise. `manifest.json` records what was inserted where. Combination G is the example from the brief: siren 2–7 s, glass at 9 s, alarm 12–16 s, all under continuous speech.

---

## 8. Microphone troubleshooting

```bash
python tools/mic_check.py --list          # every device: PortAudio index + PulseAudio sources
python tools/mic_check.py --test-all      # 1 s level check per device (peak/RMS dBFS, "signal present")
python tools/mic_check.py --record 5 --device 3
python tools/mic_check.py --record 5 --backend parec --device RDPSource
pactl info | grep -i "default source"; pactl list short sources      # WSLg: expect RDPSource
arecord -l                                                           # ALSA view
sudo apt install libportaudio2 libasound2-plugins                    # PortAudio missing / no devices on WSL
```

| Symptom | Likely cause |
|---|---|
| "No signal: peak … dBFS" | Muted mic, wrong device, or Windows privacy settings blocking desktop apps. The GUI rejects the recording instead of sending silence to ASR. |
| PortAudio shows no inputs on WSL | The ALSA→Pulse bridge (`libasound2-plugins`) is missing. Use the **Browser microphone** option instead. |
| `parec exited immediately` | The source name is wrong. Check it with `pactl list short sources`. |

## 9. PANNs troubleshooting

```bash
python acoustic_agent.py tests/audio/B_speech_siren.wav            # prints availability + full analysis
ls -la ~/panns_data/                                                # checkpoint must be >300 MB; CSV 528 lines
wc -l ~/panns_data/class_labels_indices.csv
python -c "import acoustic_agent as a; print(a.checkpoint_status(a.C.PANNS_TAGGING_CKPT))"
python -m pytest tests/test_panns_real.py -v -s                     # detections vs ground truth
AECI_PANNS_METHOD=sed streamlit run gui_app.py                      # frame-wise SED (2nd checkpoint)
```
- A 0-byte checkpoint means an interrupted `wget`: delete it and download again.
- An empty label CSV is repaired automatically from `assets/`.
- To tune detection, change `EVENT_ONSET_DEFAULT` / `EVENT_OFFSET_DEFAULT` and the per-label `onset` values in `aeci_config.EMERGENCY_LABELS`. The **Windowed vs. clip-level** expander in the GUI shows both scores for each call.

---

## 10. The confidence score

**Name:** Composite Risk Confidence Score (CRCS), 0–100.

**Meaning:** the weighted strength of the evidence detected on this call across independent channels. **It is not a probability that an emergency is occurring**, not a severity grade, and not calibrated against outcomes. A high value means several channels corroborate each other. Severity (from the extractor) is shown separately.

```
CRCS = Σ_i w_i · s_i  /  Σ_{i available} w_i
Evidence Coverage = Σ_i w_i · coverage_i         (0–100 %)
```

| Component | Default weight | Rationale |
|---|---|---|
| Text / emergency intent | 0.30 | Most direct evidence: what the caller said |
| Acoustic | 0.25 | Independent channel; the only one carrying non-verbal events |
| Conversational cues | 0.15 | Behavioural cues; weaker per Burns & Moffitt 2014 |
| Implicit help-seeking | 0.15 | PPT Obj. 2; Stokoe & Richardson 2023 |
| ASR reliability | 0.10 | Reliability of the text channel (TRIDENT idea) |
| Protocol / context | 0.05 | Largely redundant with text, so kept small |

- **Change the default weights:** edit `RISK_WEIGHTS` in `aeci_config.py`. A validator refuses weights that don't sum to 1.
- **Try weights live:** the GUI's **What-if** expander recomputes the score from the same evidence, with no model re-run.
- **How cues combine inside a component** (`SUBSCORE_AGGREGATION = "max_plus_corroboration"`):

  `component = min(100, strongest cue + 20 × Σ(other cues)/100)`

  One strong cue, such as a gunshot, is not averaged away by absent cues, and each extra corroborating cue adds a bounded amount. `"weighted_mean"` is available as an alternative.

## 11. How each component is scored

| Component | Sub-evidence and mapping (all constants in `aeci_config.py`) |
|---|---|
| **Text** | **Severity** (extractor, raised if the service agent corrected it; the acoustic bump is *not* fed back, to avoid double counting): critical 100, high 75, medium 50, low 20.<br>Type stated but severity unknown → 40. Injuries stated → cue 60.<br>No emergency content → **0** (evidence absent). No transcript → unavailable. |
| **Acoustic** | **Distress / hazard event** = PANNs peak probability × 100 of the strongest event in that category.<br>**Whisper:** active-speech dBFS −35→0 … −50→100, capped at 70.<br>**Long pause** between speech: 1 s→0 … 6 s→100, capped at 60.<br>**Speech-level jump:** 6 dB→0 … 20 dB→100, capped at 50.<br>The caps exist because signal-level cues are *supporting evidence only* (PPT slide 18; Demareva 2026). |
| **Conversation** | Deterministic cues with fixed strengths (`conversation_agent.CUE_STRENGTHS`):<br>• restricted response 40 · assent-only 50 · inhibition terms 30 · non-answer 50 · urgent repetition 40<br>• Q-A non-answers 60 · repeated question 50 · minimal answers 50<br>LLM cues: contradiction 60 · context change 50, counted **only if the quoted words exist in the transcript**. |
| **Implicit help-seeking** | • "Cannot speak freely" phrases 80<br>• Coded request (pizza, "stay on the line", "haan ya na") 70<br>• Silent-call pattern (VAD speech < 15 % of ≥ 5 s) 60<br>• LLM implicit-help with a verified quote 80, without one 30 |
| **ASR reliability** | **If token scores are available:** mean softmax probability of the emitted transcript tokens × 100.<br>**Otherwise a labelled PROXY:** 100 × duration factor (VAD speech / 2 s) × word-rate factor (1–4 words/s plausible) × loop factor (0.5 if a word or 3-gram repeats as in ASR hallucination loops).<br>Speech present but empty transcript → 0. No speech → not applicable. |
| **Protocol** | Best matched protocol: priority (critical 100 / high 75 / medium 50) × match strength.<br>Match strength: category + keyword 1.0 · category 0.7 · keyword 0.6 · signal 0.6 (for example, a silent-call pattern adds SIL-01). |

**About the Qwen3-ASR API:** it exposes only `text`, `language` and optional forced-aligner `time_stamps`, with **no confidence**. `asr_agent.py` therefore adds `output_scores=True` to the transformers-backend `generate()` call. That call reaches internal parts of qwen-asr and was **not executable in the build sandbox**. If it fails, the ASR agent falls back to the public API and the GUI labels the value "ASR Reliability (PROXY)".

## 12. Missing evidence

Four states are kept apart everywhere:
- `ok` + no detection → the cue scores 0
- `unavailable` → a model, file or input is missing
- `error` → the stage crashed, and its message is kept
- `not_applicable` → for example, Q-A analysis on a one-speaker recording

Unavailable, errored and not-applicable components are **left out and the remaining weights renormalised**. They are never scored as 0. The drop shows up in **Evidence Coverage**, including *partial* coverage: acoustic without PANNs covers 40 % of the acoustic evidence. The GUI shows the low-coverage badge (< 60 %), a banner listing every missing stage with its reason, and "score if missing counted as 0" for comparison.

## 13. How background events are detected

1. The 16 kHz master is resampled **once** to 32 kHz (`AudioStore`).
2. It is padded by 1.5 s at each end, so the first and last seconds are seen by the same number of windows as the middle.
3. The padded signal is cut into **2 s windows with a 0.5 s hop** and batched through Cnn14. Each window yields 527 AudioSet probabilities; 39 curated labels are used (`EMERGENCY_LABELS`, categories distress / hazard / context).
4. **Hysteresis** per label (onset 0.20, offset 0.10; Shout/Yell 0.35 because they co-fire on loud speech) → runs of windows.
5. **Localisation.** Take the windows within 80 % of the run's peak.
   - If they share a common region (an event shorter than a window), report their **intersection**.
   - Otherwise (a longer event), report their **union**.

   This recovers the true span to within one hop (0.5 s); tested.
6. **Merge** same-label segments less than 0.5 s apart. Classify each segment as `persistent_background` (≥ 4 s or ≥ 50 % of the call) or `episodic`. Record `overlaps_speech_fraction` against the VAD speech regions.
7. **Group** co-firing labels (Siren / Police car (siren) / Emergency vehicle) into one row for the UI, keeping every label and score.
8. Keep the old **clip-level** score alongside for comparison. Optionally, `method="sed"` uses the frame-wise `Cnn14_DecisionLevelMax` model (0.32 s native resolution) and `"both"` merges the two.

The reported score is always the model's own output for that window. Nothing is rescaled.

## 14. Limitations

- **No threshold or weight is calibrated.** The PANNs thresholds, dBFS thresholds, cue strengths and component weights are documented starting points. Calibration needs labelled calls.
- **dBFS depends on mic gain and distance.** Level alone cannot separate a whisper from a caller far from the phone.
- **Energy is the only speech-change signal.** Pitch and rate are not analysed.
- **Lexicons are small** (English + romanised Hindi). Devanagari cue terms and other Indian languages are not covered. The protocols' trigger keywords are English plus a short Hinglish alias list.
- **Q-A analysis needs dispatcher turns.** A single-speaker recording reports it as not applicable. There is no diarisation.
- **PANNs is AudioSet-trained on non-telephone audio.** 8 kHz phone-band calls will score lower, and "Shout" and "Crowd" can fire on loud or overlapping speech.
- **The shouting test case (D) is a proxy** (processed speech), not a real recording.
- The prompt-only service path is less accurate than the LoRA.
- `orchestrator.py --severity-model` needs a file that doesn't exist.

## 15. What was actually tested versus what was not

**Build environment:** Linux cloud container, Python 3.11, CPU only, torch 2.14, Streamlit 1.64. HuggingFace, Zenodo and download.pytorch.org were blocked.

**Executed and passing (86 tests, 2 of which need the virtual mic):**
- **Audio preparation:** stereo/8–48 kHz→16 kHz mono PCM-16, m4a via ffmpeg, browser bytes, validation, silence/short/clipping rejection.
- **Real Silero VAD** (pip `silero-vad` 6.2.3) on real speech: speech found, 4 s pause located, noise and silence give no speech.
- **Active-speech dBFS:** whisper flagged, pause file not flagged, noise gets no invented level; level-jump detection.
- **PANNs mechanics:**
  - the real `panns_inference` Cnn14 graph (random weights) runs through windowing and batching;
  - with an oracle stand-in, timestamps come out within one hop, and merging, hysteresis, persistent/episodic, grouping and label-specific onsets all behave as specified;
  - a missing checkpoint, a 0-byte checkpoint, an empty label CSV and a crash are each reported with the correct status.
- **Microphone capture code:** sounddevice and parec recording, tested through a **PulseAudio virtual microphone** (tone and speech played into a null sink, recorded from its virtual source):
  - the pytest tests;
  - the CLI R+ENTER flow (17.8 s captured, 11.8 s of speech found by VAD);
  - the GUI **Record → Stop & analyse** flow (7.6 s).
- **Browser microphone:** headless Chromium with a fake audio-capture device → `st.audio_input` → backend (6.0 s, non-silent). This checks that the frontend and backend formats are compatible.
- **Scoring:** hand-checked formula, renormalisation, coverage, ASR proxy, protocol scoring.
- **Conversation lexicons**, Q-A turns, and LLM quote verification (with a stand-in LLM).
- **LoRA-leak regression** on a tiny Qwen2 + LoRA.
- **Pipeline end to end** with stand-in ASR/LLM, plus the full Streamlit app via AppTest and Playwright screenshots.

**Not tested here (the models could not be downloaded):**
- Qwen3-ASR transcription quality, and whether the token-confidence path works on the real model.
- Qwen2.5 extraction, service recommendation and LLM cue quality.
- PANNs detection **accuracy** on the real checkpoint (`tests/test_panns_real.py`: 9 tests written against ground truth and skipped here).
- GPU/VRAM behaviour on the RTX 3050.

Run `python tests/run_model_checks.py` and `python -m pytest tests/test_panns_real.py -v -s` on the project machine and keep `tests/model_check_report.json`.

**Physical microphone:** *code path implemented, hardware validation not possible in this environment.* The capture code was exercised through a software microphone only.


## Merged project (Codex foundation + Claude fixes)
This folder merges the Codex project (threat-context detector, evaluator, tests, demo dashboard) with the Claude fixes
(full-suite test isolation, ASR silence gate, PANNs bandwidth/glass diagnostics, adapter lookup). See `MERGE_REPORT.md` for
what came from where, the validation actually performed and the real-model checks still outstanding.
Entry point: `python -m streamlit run gui_app.py`. Threat-context tests (root level): `python -m pytest test_threat_context.py -v`.
`aeci_dashboard.py` is a fictional-data prototype, not the application.

# AECI Conversational Emergency Intelligence Agent — Implementation Plan

Status: approved with the recommended options (English only; ESC-50 + Commons test audio, Freesound pending a key;
faster-whisper small.en; rule-based reasoning; original fixtures copied) and **implemented** on 9 Nov 2026.
Deviations from this plan, found by measurement, are recorded in ARCHITECTURE.md and MODEL_EVALUATION.md
(e.g. signal-processing cues became corroborating evidence only; "Cap gun" was removed as gunfire evidence).

## 0. Findings from the original project (read-only inspection)

Original: `C:\AECIfinal\aeci_submission_2026-11-08_final\aeci_fixed_merged` (not modified).

| Area | What exists | What we take from it |
|---|---|---|
| Acoustic events | `acoustic_agent.py`: PANNs Cnn14 (windowed tagging + SED), 40 AudioSet labels grouped (siren, alarm, glass, gunshot/explosion, impact, scream/cry, shout...), hysteresis segments, per-label onset thresholds | The label groups and the higher bar for Shout/Yell (they fire on loud normal speech). Re-implemented cleanly, not copied. |
| Measured limitation | Glass breaking under speech **failed at 16 kHz** and passed at 32 kHz (the band-limited input removed high frequencies PANNs uses) | **All acoustic detection runs on 32 kHz audio.** ASR gets its own 16 kHz copy. |
| Voice distress | Rule-based prosody, about 25% recall on subtle acted distress (CREMA-D) at about 1% false alarms | Distress-from-voice is weak; report it as a weak cue, never proof. |
| ASR | Qwen3-ASR 0.6B Hinglish (heavy, transformers-version sensitive) | Not reused. A lighter Whisper is proposed below. |
| TTS | **None** (dispatcher-console design, no spoken agent) | New. |
| Conversation | Question *suggestions* for a human dispatcher; no autonomous multi-turn dialogue or completion logic | New: a real dialogue manager. |
| Implicit help | Rules + RoBERTa classifier trained on synthetic data (English only) | Same idea re-designed as evidence fusion. |
| Test audio | `tests/audio/`: real ESC-50 mixtures (siren, glass, clock alarm, crying, rain, car horn) + team speech recordings, licence CC BY-NC 3.0 | Copied (read-only copy) into the new project's test fixtures with the NOTICE. |

Environment on this laptop:
* `python` resolves to **3.14**; Python **3.12** exists as `py -3.12` with **no packages installed**. No conda env was found
  (the original used an env named `indicconformer`). → The new project gets its own venv: `py -3.12 -m venv .venv`.
* Already downloaded (no new download needed): PANNs `Cnn14_mAP=0.431.pth` and `Cnn14_DecisionLevelMax.pth` in
  `~/panns_data`, the AudioSet label CSV, Whisper `small.pt` in `~/.cache/whisper`, Qwen2.5-1.5B-Instruct in the HF cache.
* ffmpeg is installed. GPU: RTX 3050 Ti, 4 GB. Disk: 305 GB free.

## 1. Architecture

```
 Microphone (sounddevice, 32 kHz)  /  uploaded file
                │
        AudioEngine (background thread, ring buffer, timestamps, WAV recorder)
        ├───────────────────────────────┬──────────────────────────────────┐
        ▼                               ▼                                  ▼
  AcousticEventDetector          VoiceActivity / Turn-taking         Silence monitor
  (always running, no ASR)       (Silero VAD, 16 kHz copy)           (silence policy)
   ├ PANNs Cnn14 on 2 s windows,       │ end of caller utterance
   │  0.5 s hop, CPU by default        ▼
   ├ DSP cue detectors          SpeechRecognizer (optional, pluggable)
   │  (impulse train, tonal         faster-whisper / openai-whisper, CPU int8
   │   alarm, siren sweep)             │ transcript + confidence
   └ Vocal-effort analyser             ▼
     (scream/shout vs loud speech) LanguageUnderstanding
        │ AcousticEvent[]            (slots: location, people, injuries, danger,
        │ (t0, t1, label,             yes/no/unclear, intent, implicit cues)
        │  confidence, evidence)       │
        └──────────────┬───────────────┘
                       ▼
             EvidenceFusion / EmergencyReasoner
             (speech + acoustic + history → hypotheses with confidence & uncertainty)
                       ▼
             IncidentState (structured, the single source of truth)
                       ▼
             ConversationManager (dialogue policy, one question per turn,
             YES/NO preferred, no repeats, completion + silence logic)
                       ▼
             ResponseGenerator → TTS (Windows SAPI via pyttsx3 → WAV → playback,
                                      interruptible by caller speech / barge-in)
                       ▼
             SessionStore (JSON incident summary, event log, recordings)
                       ▼
             Streamlit dashboard (reads engine state, refreshes about once a second)
```

### Package layout

```
AECI_Conversational_Agent/
  pyproject.toml / requirements.txt / README.md / run_dashboard.ps1 / run_cli.ps1
  config/default.yaml            thresholds, silence policy, model choices, devices
  aeci_agent/
    config.py                    typed settings loader
    audio/  capture.py  buffer.py  recorder.py  vad.py  resample.py  file_source.py
    acoustic/
      events.py                  AcousticEvent dataclass, label taxonomy (cue groups)
      panns_detector.py          Cnn14 wrapper, windowing, hysteresis, CPU/GPU switch
      dsp_cues.py                impulse/repeated-impact, tonal-alarm, siren-sweep detectors
      vocal_effort.py            scream/shout vs loud speech (f0, spectral tilt, HNR, relative to caller baseline)
      aggregator.py              merges model + DSP cues, multi-event co-occurrence, de-duplication
    speech/  asr.py (interface)  whisper_asr.py  null_asr.py
    nlu/     yesno.py  slots.py (address, people count, injuries, danger)  intents.py  implicit_cues.py
    reasoning/ fusion.py  hypotheses.py  safety.py (escalation needs human confirmation)
    dialogue/  incident_state.py  question_bank.py  policy.py  manager.py  completion.py  silence.py
    tts/      base.py  sapi_tts.py  player.py (interruptible)
    engine/   live_engine.py (wires everything, thread-safe state snapshot)  session_store.py
    cli.py                       headless live / file mode
  dashboard/  app.py  components/*.py
  tests/      audio fixtures + 18 required scenarios
  tools/      fetch_test_audio.py  make_mixtures.py  evaluate_acoustic.py
  docs/       IMPLEMENTATION_PLAN.md  ARCHITECTURE.md  MODEL_EVALUATION.md  LIMITATIONS.md
```

## 2. Acoustic event detection (independent of ASR)

### Model choice (to be confirmed by a measured evaluation in `docs/MODEL_EVALUATION.md`)

| Candidate | AudioSet mAP | Size / cost | Notes |
|---|---|---|---|
| **PANNs Cnn14 (32 kHz)** | 0.431 | 80 M params, ~300 MB VRAM or CPU around 0.1–0.3 s per 2 s window | **Already downloaded**, used before, 527 classes. **Proposed primary.** |
| EfficientAT mn10_as | 0.471 | 4.9 M params, fast on CPU | Small download (~20 MB). Candidate second opinion / ensemble if PANNs misses cues. |
| AST (Audio Spectrogram Transformer) | 0.459 | 87 M, slow on CPU, 10 s input | Too heavy for a live loop on this laptop. |
| BEATs / CLAP | higher / zero-shot | heavy | Not worth the VRAM for this prototype. |
| YAMNet | 0.306 | TensorFlow dependency | Weaker; adds TF. Rejected. |

### Cue coverage — honest mapping

| Required cue | AudioSet support | Method | Expected reliability |
|---|---|---|---|
| Screaming | `Screaming` | PANNs + vocal-effort features | Moderate; confuses with children playing / excited cheering |
| Shouting | `Shout`, `Yell` | PANNs with a higher threshold **plus** vocal-effort check (pitch rise, spectral tilt, harmonic strain relative to the caller's own baseline) — never volume alone | Moderate–weak; loud normal speech is the main false alarm |
| Crying | `Crying, sobbing`, `Baby cry`, `Whimper`, `Wail, moan` | PANNs | Good for crying babies; moderate for adult sobbing |
| Distressed voice | **no class** | Weak composite: crying/whimper labels + prosody | Weak (original measured ~25% recall on subtle distress). Reported as a weak cue. |
| Glass breaking | `Glass`, `Shatter`, `Breaking` | PANNs at 32 kHz | Good in silence, weaker under speech |
| Gunshot / gunfire | `Gunshot, gunfire`, `Machine gun`, `Cap gun` | PANNs + impulse-shape check | Moderate; **confusable with fireworks, door slams, balloons**. Always worded as "a sound consistent with gunfire". |
| Explosion | `Explosion`, `Boom` | PANNs | Moderate; confusable with thunder, fireworks |
| Smoke / fire alarm | `Smoke detector`, `Fire alarm`, `Alarm` | PANNs + DSP tonal-beep detector (~3 kHz periodic) | Good |
| Siren | `Siren`, `Police car`, `Ambulance`, `Fire engine`, `Civil defense siren` | PANNs + DSP pitch-sweep detector | Good |
| Repeated loud impacts | `Bang`, `Slam`, `Thump`, `Knock` | PANNs + DSP onset/impulse-train detector (counts repetitions in a window) | Good for detecting impacts; cannot tell what caused them |
| Aggressive / threatening sounds | **no direct class** | Composite rule: shout/yell + impacts/slap/glass co-occurring, plus threat words from speech when available | Weak, rule-based; flagged as an inference |
| Extra (where feasible) | Fire crackle, dog bark, car crash/skid, crowd/hubbub, vehicle horn | PANNs | Reported as context, low weight |

Each event stores: `t_start, t_end, cue_group, model_labels[(label, score)], confidence, detector (panns|dsp|composite),
evidence text` (e.g. "PANNs Gunshot 0.62 at 4.0–4.5 s; impulsive onset, crest factor 18 dB"). Multiple overlapping events are kept.

Anti-false-alarm rules: per-cue thresholds with hysteresis; a minimum number of windows for continuous sounds (siren/alarm); impulse
cues need the right shape; "loud" alone never creates an event; a single weak event raises a *question*, not an emergency classification.

### Training — not planned initially
Pretrained only. If the measured evaluation shows a cue fails (likely candidates: shout vs loud speech, adult distress),
the option is a small classifier head on frozen PANNs embeddings, trained on FSD50K/MIVIA clips — only with your approval. ASVP-ESD will not be used.

## 3. Speech understanding

* ASR is **optional and pluggable**; acoustic monitoring runs whether or not ASR is loaded or succeeds.
* Proposed: **faster-whisper `small` (int8, CPU)** — about 250 MB download, about 1–2 s per short utterance on CPU, 0 VRAM.
  Fallback without a download: openai-whisper `small` (already cached, slower, needs PyTorch).
* Uncertain ASR (low avg log-prob / no-speech probability) → the agent says "Sorry, I didn't catch that" instead of guessing.

## 4. Implicit emergency reasoning

Deterministic, explainable evidence fusion (core, fully testable), optionally assisted by a local LLM:
* Speech cues: ordinary-request pretext (food order, wrong number, "everything is fine") **combined with** urgency ("come quickly"),
  a full address + number of people with no order details, help-seeking phrasing, threat words.
* Acoustic cues: weighted by group (gunshot/glass/scream > siren/alarm > impacts > context).
* Conversation history: earlier answers, contradictions ("everything is fine" + shouting and glass).
* Output: hypotheses (`possible_coded_distress`, `possible_violence`, `possible_gunfire`, `accident_injury`, `fire`, `medical`,
  `non_emergency`) each with confidence, supporting evidence and uncertainty. A pizza order **alone** with no other cue → `non_emergency`.
* Optional LLM: Qwen2.5-1.5B (already cached) is about 3 GB in fp16 — too tight on 4 GB with Whisper/PANNs. Off by default;
  rules are the core.

## 5. Conversation manager

* `IncidentState` holds every field listed in the brief, each with value, source (speech/acoustic/answer), turn and confidence.
* Policy: pick the highest-priority **missing critical** slot for the current hypothesis → one short YES/NO question from
  `question_bank.py`; open questions only when needed (e.g. location after "yes, I can tell you").
* Yes/no understood **in context** of the last question ("yeah", "no no", "I can't", head-nod-equivalents like "mm-hm",
  and covert answers like "yes" to "are you somewhere unsafe?").
* Never repeats an answered slot; adapts when the caller volunteers information.
* Cannot-speak-freely mode: if the caller seems unable to talk, switch to yes/no only and tell them they can answer "yes" or "no".
* Completion: when all critical slots for the hypothesis are filled (or explicitly unknown with a reason) → the exact completion
  question from the brief. YES → end, save summary, mark completed. NO → "What else do you need help with?" and continue.
  **There is no turn limit.**
* Silence policy (configurable): re-prompt after N s → ask a yes/no "If you can't talk, tap or make a sound" → after M s with an
  active risk → mark `human_review_required`, keep monitoring acoustics; **never** marks the situation safe.
* Safety: no automatic contact with emergency services; escalation is shown as "recommended — needs human confirmation".

## 6. Speech input / TTS

* Live mic through `sounddevice` at 32 kHz in a background thread (works because Streamlit runs locally); file upload for testing.
* Turn-taking with Silero VAD (endpointing on about 0.8 s of silence).
* TTS: **Windows SAPI via pyttsx3** (offline, no download, no GPU). Synthesize to WAV and play through `sounddevice` so playback
  can be stopped instantly when the caller starts speaking (barge-in). Laptop speakers will leak into the mic → acoustic detection
  ignores frames while the agent is speaking unless they are clearly louder than the playback; a headset is recommended.
* Every session records the mic audio and a timestamped event log in `sessions/<id>/`.

## 7. Dashboard (Streamlit)

Background engine is a singleton (`st.cache_resource`); the UI refreshes with `st.fragment(run_every=1)`. Panels: live monitoring
(mic status, level meter, event timeline with timestamps and confidence), conversation (transcript, agent turns, status, turn number),
incident intelligence (all fields + evidence + confidence + missing info), completion (sufficient?, question asked?, accepted/rejected,
human review). File-upload mode replays a WAV through the same engine.

## 8. Tests

* Acoustic tests (1–8) on **real audio**: the ESC-50 mixtures from the original project (siren, glass, clock alarm, crying, rain)
  plus new clips for **gunshot, scream, shout, explosion, smoke alarm**, which the project does not have yet (see the open question on data).
  Where no real clip is available a test is marked `skip` with the reason — not faked with a synthetic sine wave.
* Dialogue tests (9–18): scripted multi-turn conversations through the real NLU/policy, plus end-to-end runs using TTS-generated
  caller speech mixed with real background clips → ASR → agent (so not only hardcoded transcripts).
* Microphone failure: simulated device error → status shown, conversation marked for review.

## 9. Build order (each step tested before the next)

1. venv, dependencies, config, project skeleton.
2. Acoustic detector + model evaluation report on real clips.
3. NLU (yes/no, slots, implicit cues) + evidence fusion.
4. Incident state, question bank, dialogue policy, completion + silence logic.
5. ASR + VAD + TTS + live engine (CLI first).
6. Streamlit dashboard.
7. Full test suite, documentation, final report with measured results.

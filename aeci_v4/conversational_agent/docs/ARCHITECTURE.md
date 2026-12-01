# Architecture

## Data flow

```
Microphone (sounddevice, 32 kHz)  or  uploaded file (FileSource)
        │ 100 ms blocks
        ▼
LiveEngine._process()  ─────────────────────────────────────────── records the session audio (32 kHz WAV)
   │
   ├─► StreamingAcousticDetector  (ALWAYS ON, independent of speech recognition)
   │      PANNs Cnn14 on a 2 s window every 0.5 s (CPU, ~70 ms)            acoustic/panns_detector.py
   │      DSP cues every 1 s: impulses, beeping tones, siren sweeps          acoustic/dsp_cues.py
   │      vocal effort for shout/scream candidates (pitch, spectral tilt)    acoustic/vocal_effort.py
   │      fuse(): confusers, corroboration, composite cues                   acoustic/aggregator.py
   │      → AcousticEvent(group, t_start, t_end, confidence, labels, evidence, uncertainty)
   │
   ├─► soxr 32→16 kHz ─► UtteranceSegmenter (Silero VAD, end of turn after 0.9 s silence)   audio/vad.py
   │                         │  barge-in: caller speech while the agent talks stops playback
   │                         ▼
   │                    ASR worker: faster-whisper small.en, CPU int8 → text + confidence   speech/asr.py
   │                         │
   ▼                         ▼
ConversationManager.handle_caller_utterance(text, confidence, events)                    dialogue/manager.py
   1. analyze_utterance(): yes/no reading, slots, implicit cues                            nlu/*.py
   2. copy volunteered facts into IncidentState (with evidence + turn)                    dialogue/incident_state.py
   3. interpret the answer to the pending question in context
   4. EmergencyReasoner.update(): speech + acoustic + history → hypotheses              reasoning/fusion.py
   5. DialoguePolicy.next_question(): ONE question, YES/NO preferred, no repeats         dialogue/policy.py
      or the completion question when nothing critical is missing
        │
        ▼
Speaker: Windows SAPI (pyttsx3) → WAV → interruptible OutputStream                       tts/speaker.py
        │
        ▼
SessionStore: sessions/<id>/incident_summary.json, incident_state.json, transcript.txt, recording_32k.wav
Streamlit dashboard polls LiveEngine.snapshot() every second                              dashboard/app.py
```

## Key design decisions

| Decision | Reason |
|---|---|
| Acoustic detection on 32 kHz, ASR on a separate 16 kHz copy | The original project measured glass breaking lost at 16 kHz and found at 32 kHz. |
| PANNs Cnn14 re-implemented (architecture only), not `panns_inference` | That package downloads files with wget at import time. Weights are already on this laptop. |
| CPU for everything | Cnn14 takes ~70 ms per 2 s window on CPU; faster-whisper int8 runs on CPU; 0 MB of the 4 GB VRAM is used. |
| DSP detectors only *corroborate* model events (siren sweeps, beeps, impulse trains) | On ESC-50 they fired alone on birds, bells, frogs, keyboards and mouse clicks (measured; see MODEL_EVALUATION.md). They run standalone only when the model is unavailable. |
| A known look-alike scoring above the cue lowers its confidence (×0.7) and says so | e.g. "Cap gun"/clapping vs gunshot, fireworks vs explosion. |
| Shout events need a vocal-effort check (pitch rise / spectral tilt), never volume | PANNs Shout/Yell also fires on loud ordinary speech. |
| Rule-based, explainable NLU and evidence fusion (noisy-OR of logged contributions) | Testable and fast; every field shows the words or sounds behind it. The cached Qwen2.5-1.5B LLM does not fit next to the other models in 4 GB and is not used. |
| Acoustic evidence accumulates; a caller's denial never erases it | It creates a human-review flag instead ("the caller may not be free to speak"). |
| Any detected critical cue → one cautious question ("I may be hearing gunshots...") | A question is cheap; a missed gunshot is not. Wording never claims certainty. |
| Per-question ask budget (2), then "unknown (caller could not answer)" | Prevents loops; unknowns are listed as uncertainty and trigger human review. No turn limit. |
| Completion only when the caller says yes to the exact completion question | Brief requirement; a "no" or new critical information re-opens the conversation. |
| Silence: re-prompt → "make any sound" → human review, never "safe" | Configurable in `config/default.yaml` (`dialogue.silence_*`). |
| Echo guard: audio that starts while the agent is speaking is ignored unless it is a barge-in, and acoustic events entirely inside our own playback are dropped | Laptop speakers leak into the microphone; a headset is recommended. |

## Incident state fields

`emergency_type`, `classification` (likely / possible / no emergency indicated), `hypotheses` with evidence,
`confidence` (evidence strength, not a probability), `location` (house number, street, landmark, area, city,
completeness), `people_count`, `immediate_danger`, `injuries`, `victim_conscious`, `threat_nearby`, `everyone_out`,
`situation`, `can_speak_freely`, `acoustic_events`, `speech_evidence`, `uncertainty`, `missing_critical`,
`human_review_required` + reasons, `escalation_recommended` (never automatic), `sufficient_information`,
`completion_asked`, `completion_answer`, `status`, full transcript.

Critical slots per incident type (`dialogue/policy.py`):

| Type | Asked in this order (only if missing) |
|---|---|
| gunfire, violence, break-in, coded distress | immediate danger → location → threat nearby → injuries → people |
| fire, explosion, gas leak | immediate danger → everyone out → location → injuries → people |
| accident, medical | location → injuries → injured person conscious/breathing (if injured) → danger → people |
| unspecified | what is happening → danger → location → injuries → people |

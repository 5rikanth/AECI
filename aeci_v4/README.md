# AECI_English: English-only speech recognition (Whisper)

**Which folder is this?** One of two copies of the same system, made 11 Nov 2026:

| Folder | Speech recognition | Use for |
|---|---|---|
| **AECI_English** (this one) | faster-whisper `medium.en` on the CPU, English only | English callers; fastest turn-around |
| AECI_Hinglish | Qwen3-ASR `moorlee/qwen3-asr-0.6b-hinglish` via the bridge (CPU), Hinglish / Hindi / English | Hindi or code-switched callers; accuracy first |

Everything else is identical: the same conversational agent (with the 11 Nov NLU fixes and the trained V2 LoRA as the
primary service recommender), the same bridge to the older AECI (`D:\aeci_distress_vram\aeci_fixed_merged`), the same
dashboard. `AECI_Integrated` (the original folder) is left as it was after the 11 Nov fixes. Run only one folder at a
time: both use the same ports (bridge 8765, dashboard 8501); `start_aeci.bat` offers to stop the other one.

Start: `start_aeci.bat` (Anaconda Prompt). Hindi spoken to this build is transcribed by an English-only model and will be
wrong; use AECI_Hinglish for that.

---

## Stability safeguards (11 Nov 2026)
The GPU runs at ~96 % during a turn (5905 of 6144 MiB measured), so the bridge now:
* returns unused GPU memory after every turn, replay and ASR call;
* survives a CUDA out-of-memory error: it drops only that call's older session, the dashboard rebuilds it from the
  conversation and retries the turn (the bridge window prints `OUT OF MEMORY ... session dropped for a rebuild`);
* restarts itself if the process still crashes (`bridge\run_bridge.bat`, up to 5 times); the dashboard reconnects
  and replays the call;
* writes everything it prints, including native crashes, to `bridge\logs\bridge_<time>.log`, with one line per turn:
  `[bridge] turn 3: 31.2s; GPU peak 5650 MB, free 420 of 6144 MB; RAM free 3100 of 16000 MB`;
* skips the display-only voice-distress check when less than 700 MB RAM is free (`AECI_LOW_RAM_MB`).
The dashboard shows a red "TRAINED MODELS NOT IN USE" banner whenever the bridge is not answering.

---

# AECI Integrated: conversational agent + older AECI intelligence (display-only first step)

Status 10 Nov 2026. Everything here is NEW files in a NEW folder; neither original project was modified or overwritten.

```
AECI_Integrated/
  bridge/                      runs in the OLDER environment (indicconformer); imports the older project unchanged
    aeci_bridge.py             local HTTP bridge (standard library only)
    run_bridge.bat             starts it (edit AECI_OLD_DIR inside if your folder differs)
    measure_turn_latency.py    Phase 0: seconds per turn + GPU peak with the REAL model
    run_measure.bat
    tests/test_bridge.py       12 tests
  conversational_agent/        copy of AECI_Conversational_Agent + the bridge link (runs in aeci_conv)
    aeci_agent/bridge/         client.py, link.py (new)
    aeci_agent/engine/live_engine.py   additive hook (4 small insertions)
    dashboard/components.py, app.py    new panel "F - Older AECI analysis" (display only)
    config/default.yaml        new `bridge:` section, enabled: false;  config/local.yaml.example turns it on
    tests/test_bridge_link.py (16), tests/test_bridge_panel.py (3)
  tests_integration/test_end_to_end.py    9 tests: real HTTP + the older project's real IncidentSession
```

## What this step does (and does not)
* The new agent still runs the conversation exactly as before. Every finished caller turn is also sent, in a background
  thread, to the older `IncidentSession`; the older assessment (type, severity, services, evidence strength, implicit-help,
  distress, protocols, suggested next questions) is shown in panel F. **It does not choose the agent's questions and does not
  change its classification.** The agent never waits for the bridge.
* The agent's own questions are recorded in the older session as dispatcher turns (greeting, questions, completion only).
* ASR text below confidence 0.35 is NOT sent (the older session counts text as verified evidence) and is shown as "withheld".
* Sequence numbers make retries safe (a turn is never added twice). If the bridge fails 3 times in a row the link is "down":
  turns are marked `rules_only` and the agent carries on alone. When `/health` answers again the older session is rebuilt from
  the whole conversation in one step (replay), so its assessment covers every turn. A restarted bridge is handled the same way.
* Saved sessions include `bridge` in `extra.json` (every turn, its mode, latency and the older assessment).
* The older project writes its usual `recordings\*_incident.json` for each call (as the GUI does).

## Voice distress in the dashboard (added)
Panel F now starts with **Voice distress cues**: fast speech, whispered / very quiet speech, sudden loudness jumps, loud speech,
loudness swings, rapid pitch changes, halting speech, and screaming / crying / wail sounds.
* How: each caller utterance's audio (16 kHz, as given to Whisper) goes to the bridge's new `POST /distress`, on its own thread and
  lock, so a slow incident turn never delays it. The bridge runs the **older, unchanged** `AcousticAgent.analyze` (Silero VAD, loudness,
  pitch, PANNs on CPU), `distress_agent.measure_prosody` and `distress_agent.assess`. No language model, GPU or ASR is involved, and
  the older ASR, thresholds, evidence-strength (IES) and implicit-help code are untouched.
* It is sent for every utterance, **including ones where Whisper heard no words** (a scream may transcribe to nothing).
  Whisper's text is passed as the transcript (for the rapid-speech word count) only when ASR confidence is not low.
* Shows the latest utterance's cues and the strongest utterance of the call so far, with the older caveats ("does not mean the caller is
  safe"). Display only: it does not change the agent's questions, classification or the recommendation.
* If the bridge is down, started with `--no-distress`, or the analysis falls 8 clips behind, the clips are shown as `rules_only` /
  `skipped`; nothing breaks. Saved sessions include `bridge.distress.clips` in `extra.json`. Off with `bridge.distress: false`.
* Limits (the older project's own, plus integration limits): cue weights are uncalibrated and not validated on emergency calls; loudness
  depends on microphone gain; loudness jumps and pitch are measured **inside each utterance only** (no comparison across utterances);
  the rapid-speech cue uses Whisper's English-only word count; the bridge loads its own PANNs copy (about 330 MB) next to the new
  agent's, so expect extra CPU and RAM on the laptop.

## Quick start (one click)
From an Anaconda Prompt: `start_aeci.bat` (in this folder). It offers to stop AECI windows left running from before and
known background memory hogs (Ollama, Docker Desktop, WSL), asking before each; then starts the bridge, waits until it
answers, and starts the dashboard. The dashboard shows a memory line and warns when the computer is nearly out of memory.
Memory savers built in: push-to-talk mode does not load the Silero VAD model; the agent's own CPU copy of the service
LoRA (~6 GB) is off while the bridge runs (the bridge runs the same LoRA on the GPU); the bridge frees load-time memory.

## Run on the laptop
1. Older environment (`indicconformer`, Anaconda Prompt): `bridge\run_measure.bat` first. It prints seconds per turn and the GPU peak
   with the real model and writes `bridge\latency_report.json`. Send me that file.
2. `bridge\run_bridge.bat` (keeps running; loads the model once). Check `http://127.0.0.1:8765/health` in a browser.
3. New environment: copy `conversational_agent\config\local.yaml.example` to `local.yaml`, then `run_conda.bat`
   (the dashboard shows panel F). Stop the bridge to see the "down, rules only" fallback.

## What is verified and what is not
Voice distress, verified in the sandbox: 26 bridge tests, 79 new-project tests (65 skipped: need audio/model files) and 12 end-to-end
tests pass. The older `AcousticAgent` + `distress_agent` ran unchanged on real recordings from the older project (real VAD, loudness,
pitch, prosody; 0.4-1.3 s per clip once loaded). **Not verified:** the screaming / crying sound cue with real PANNs (the checkpoint is
not in the sandbox, so that cue was tested with the older project's own PANNs stand-in: it proves wiring and rule, not accuracy),
fast / whispered speech on real emergency-like voices, CPU time per clip on the laptop with PANNs, and the live microphone path.

Earlier verification (before voice distress): 37 new tests pass (bridge protocol, retries, duplicates, replay, restart, timeouts, malformed
replies, low-confidence withholding, engine hook with the bridge on / off / down, dashboard panel states, and an HTTP end-to-end run
into the older project's real `IncidentSession`). The 44 existing new-project tests that can run without audio models give the same
result before and after (44 passed, 18 skipped).
NOT verified: anything that needs the real models. The older pipeline was built with the language model OFF in the sandbox, so
**no emergency classification, service recommendation, latency or GPU figure was measured**. The 18 skipped existing tests (audio/ASR)
need the laptop. Real microphone, TTS and the full dashboard were not exercised.

## Not done yet (needs your decision, see the chat)
Phase 2 (the older planner choosing the spoken question), the break-in/robber regex fixes and other rule fixes in the new agent, the
older ASR on the utterance audio (needed for Hinglish). Voice distress no longer waits for this: it has its own audio path.

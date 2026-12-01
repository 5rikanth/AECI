# Model evaluation and limitations

All numbers below were measured on this laptop on 9 Nov 2026 with the final code. Raw results are in `docs/eval/`.
None of the test audio is real emergency-call audio, so these are behaviour checks, not field accuracy.

## 1. Model selection

| Candidate | Decision | Reason |
|---|---|---|
| **PANNs Cnn14** (AudioSet, 527 classes, mAP 0.431, 32 kHz) | **used** | Weights already on the laptop; ~70-190 ms per 2 s window on CPU; covers most required cues. Re-implemented architecture to avoid `panns_inference` side effects. |
| EfficientAT mn10_as (mAP 0.471, 4.9 M params) | not used yet | Would need a download; it cannot fix the real gaps (no scream/shout/explosion test audio, no "aggression" class). Best candidate for a second opinion later. |
| AST (mAP 0.459) | rejected | 87 M parameters on 10 s inputs: too slow for a live CPU loop. |
| YAMNet (mAP 0.306) | rejected | Weaker; adds a TensorFlow dependency. |
| Fine-tuning a head on PANNs embeddings | not done | No suitable labelled data available locally (ASVP-ESD excluded). Recommended if real recordings become available (FSD50K / MIVIA for scream, shout, gunshot). |

**ASR:** faster-whisper `small.en`, CPU int8. Measured: about 3.8-4.1 s per utterance whatever its length (Whisper
always encodes a 30 s window). 8 threads made no difference. Transcript of the real team recording was exact
("I am at the railway station and I need help. Someone has been following me for the last 10 minutes.",
confidence 0.93). For lower latency set `asr.model: base.en` in `config/local.yaml` (about 3x faster, less accurate;
not downloaded or measured). **VAD:** Silero (ONNX). **TTS:** Windows SAPI (David/Zira) via pyttsx3.
**GPU memory used: 0 MB** (everything on the CPU).

## 2. Cue coverage

| Required cue | How it is detected | Supported by a pretrained class? | Measured |
|---|---|---|---|
| Glass breaking | PANNs Glass/Shatter (32 kHz) | yes | ESC-50 62.5 % (25/40); in silence 0.76; under speech: clip 1 found at 0, -6, -12 dB, clip 2 only at 0 dB |
| Siren | PANNs siren labels + DSP sweep (corroboration) | yes | ESC-50 95 %; all 6 speech mixtures (0 to -12 dB) |
| Smoke / fire alarm, alarms | PANNs Alarm/Smoke detector + DSP beeps (corroboration) | yes | ESC-50 clock alarm 92.5 %; synthetic 3.1 kHz T3 beeps found by both detectors; all alarm mixtures |
| Crying | PANNs Crying/Baby cry/Whimper/Wail | yes | ESC-50 crying baby 95 %; under speech found at -6/-12 dB but **missed at 0 dB** (labelled "Babbling") |
| Gunshot / gunfire | PANNs Gunshot/Machine gun/Fusillade/Artillery + impulse evidence | yes | Only **one** real gunshot recording available: detected alone and under speech at 0/-6 dB, missed at -12 dB. Score is low (0.2-0.35) and depends on the shot's position in the window |
| Explosion | PANNs Explosion/Boom | yes | **no real test recording**; thunder/fireworks are reported as confusers |
| Screaming | PANNs Screaming + vocal effort | yes | **no verified real recording** (Commons "Scream-c/d/e" are musical notes) → test skipped |
| Shouting | PANNs Shout/Yell (higher threshold) + vocal-effort check | yes, but fires on loud speech | Loud ordinary speech (+14 dB, peak 0.98) produced **no** shout event; **no verified real shouting recording** → detection test skipped |
| Repeated loud impacts | DSP impulse train, counted only with a PANNs impact/glass/gunshot label | partly (Bang/Slam/Knock) | ESC-50 door knock 90 %; keyboard/mouse no longer flagged; **door knocks under speech missed** at all levels |
| Aggressive / threatening sounds | composite: shout/scream within 3 s of impact/slap/glass/gunshot | **no class exists** | inferred only; labelled as an inference |
| Distressed voice | composite: crying or scream together with speech | **no class exists** | weak cue (the original project measured ~25 % recall for subtle acted distress) |
| Extra context | fireworks, thunder, dog, horn, crowd, skidding, fire crackle | yes | fireworks 97.5 %, thunder 95 %, dog 77.5 %, horn 47.5 %, **fire crackle 5 %** |

## 3. ESC-50 (all 2000 clips; 1600 from categories that should produce no critical cue)

| Version | Clips with any critical false alarm | Main sources |
|---|---|---|
| First version (DSP cues standalone, "Cap gun" counted as gunfire) | **358** | repeated impacts 215 (typing, mouse, footsteps), alarm 92 + smoke alarm 36 (birds, frogs, crickets, water drops), gunshot 24 |
| **Final** (DSP cues corroborate only; "Cap gun" is a confuser; confuser rule) | **45** | gunshot 20 (can opening 14/40), repeated impacts 19 (inside glass-breaking clips 7/40), siren 8 (wind, vacuum, horn), alarm 3, smoke alarm 3, crying 2, scream 2 (laughing) |

Remaining known confusions: **can opening → "Gunshot, gunfire" up to 0.72** (reported with "a similar-sounding
everyday sound scored higher"), fireworks → gunshot 5/40, laughing → scream 2/40, wind/vacuum → siren.
Per-category hit rates and false alarms: `docs/eval/esc50_results.json`.

## 4. Speech + event mixtures (`tools/make_mixtures.py`; event level relative to the speech)

| Event | 0 dB | -6 dB | -12 dB |
|---|---|---|---|
| siren (2 clips) | ✔ ✔ | ✔ ✔ | ✔ ✔ |
| glass clip 1 / clip 2 | ✔ / ✔ | ✔ / ✘ | ✔ / ✘ |
| clock alarm | ✔ | ✔ | ✔ |
| crying | ✘ | ✔ | ✔ |
| door knock | ✘ | ✘ | ✘ |
| gunshot (Commons 9 mm) | ✔ | ✔ | ✘ |
| rain (should be nothing) | ✔ | ✔ | ✔ |
| keyboard (should be nothing) | ✔ | ✔ | ✔ |

23/30 pass. Multi-event fixture (speech + siren + glass + alarm, 32 kHz): all three found.

## 5. Conversation scenarios

See `docs/eval/scenario_transcripts.md` (generated by `tools/run_scenarios.py`): A coded pizza call → coded-distress
question, then likely emergency; B "everything is fine" + glass → "I may be hearing glass breaking. Are you safe right
now?", then violence; C possible gunfire → "I may be hearing gunshots. Are you in immediate danger?"; D accident →
only the missing details; E normal order → no emergency, completion.

## 6. Known limitations

* **No real emergency-call audio** was available; every number above comes from acted, synthetic or mixed audio.
* **Scream, shout and explosion detection are not validated** (no verified real recordings). A free Freesound API key
  lets `tools/fetch_test_audio.py --freesound` fetch CC0 clips; the skipped tests then run automatically.
* **Gunshot evidence is thin**: one real recording; scores are low and depend on timing; can openings and fireworks
  produce gunshot-like scores. Wording is always "a sound consistent with gunfire".
* **Shout vs loud speech** uses pitch/spectral-tilt heuristics, not a trained model; the caller baseline needs at
  least two ordinary utterances.
* **Weak cues:** fire crackle (5 %), adult distressed voice, door knocks under speech.
* **Echo:** with laptop speakers the agent's voice reaches the microphone; the echo guard ignores those utterances,
  which also means the caller cannot interrupt quietly. A headset is recommended.
* **ASR latency** about 4 s per turn on this CPU; English only; accuracy on real, noisy, accented callers is unmeasured
  (SAPI-voiced test lines are optimistic).
* **NLU is rule-based**: unusual phrasings, addresses outside the patterns/city list, or sarcasm can be missed;
  implicit-distress cues are hand-designed (pizza/food pretexts, minimisation + urgency, covert phrases).
* **Microphone on this laptop** currently delivers digital silence on every device (Windows privacy setting or mute);
  the live loop was verified end to end with recorded audio, not with a live caller.

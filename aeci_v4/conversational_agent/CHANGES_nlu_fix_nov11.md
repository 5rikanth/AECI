# NLU / dialogue fixes, 11 Nov 2026

Originals are in `_backup_before_nlu_fix_nov11/` (same relative paths). Only the conversational agent changed;
the bridge and the older project (`aeci_fixed_final`) are untouched.

## Why
Replaying the saved session `sessions/20261110T144016_0a751f` (break-in, caller says he has a gun) and two more test
calls through `ConversationManager` showed:

| What the caller said | Before | After |
|---|---|---|
| "I'm still here. Nobody's injured." | "Sorry, I didn't catch that" (`nobody's` not understood) | injuries = no |
| "i think he has a gun" / "he might be armed" | no incident type; call closed as `unspecified_emergency` | type `violence` (armed threat), police primary |
| "a robber is in my house" | not recognised; agent asked "what is happening?" again | type `break_in` |
| "no i need police" / "send police" | request ignored; "didn't catch that" during the completion question | recorded as a request, acknowledged ("I have noted that you are asking for the police..."), police card added |
| "mere ghar mein aag lag gayi hai", "haan", "nahi", "koi ghayal nahi hai" | nothing understood; looped on "didn't catch that" | fire detected, yes/no and "nobody injured" understood |

## What changed
* `nlu/text.py`: `nobody's / no one's / someone's ...` -> `... is`; Devanagari keywords (as written by the Qwen3 Hinglish
  ASR) are mapped to their romanised form, **whole words only**, inside the NLU (the transcript shown is unchanged);
  Hindi negation after the word ("ghayal **nahi**") is detected.
* `nlu/yesno.py`: Hinglish yes / no / unsure (haan, ji haan, theek hai, nahi, ji nahi, pata nahi, shayad...).
* `nlu/slots.py`: Hinglish words for injuries, danger, weapons, fire, break-in, accident, medical, gas, "can't talk",
  "main akeli hoon"; "robber", "armed", "gun" now set an incident type; new `extract_service_request()`
  ("send police", "ambulance chahiye", "police!"; ignores "don't call the police", "police mat bulao",
  "my husband is a police officer").
* `nlu/analyzer.py`, `dialogue/incident_state.py`, `dialogue/manager.py`: `requested_services` is recorded, logged as a
  note, acknowledged to the caller, counts as "needs help", and a repeated request is answered (not "unclear").
* `services/rules.py`: a caller's request adds evidence to that service's card, or adds a "Requested by the caller"
  card. Never removes a card; still human confirmation only.
* `speech/asr.py`, `config/default.yaml`: optional Whisper `asr.initial_prompt` (vocabulary hint). **Off by default**:
  Whisper can echo prompt words on silent clips. Measure on recordings before turning it on.
* `aeci_agent/config.py`, `tests/conftest.py`: tests ignore `config/local.yaml`. With your local.yaml (bridge + drive on)
  3 tests failed before any of these changes; now the suite gives the same result on every machine.

## Verified (sandbox, no audio models)
* 180 passed, 19 skipped (audio/ASR/PANNs model files not available); before: 177 passed + 3 failing (local.yaml).
* New `tests/test_nlu_fixes_nov11.py`: 67 cases (all pass), including the Nov 10 session replay.

## Not verified
* Anything with real audio. Hinglish **speech** still goes through English-only Whisper (`small.en` / `medium.en`), so
  the Hinglish text rules only help once the transcript is Hinglish (see the Hinglish ASR note in the chat).
* `asr.initial_prompt` effect on accuracy (off by default).

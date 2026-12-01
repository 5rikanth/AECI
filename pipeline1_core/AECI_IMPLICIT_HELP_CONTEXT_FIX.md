# AECI implicit-help contextual detection fix

## What changed

This patch improves the existing implicit-help detection paths without adding another agent or changing the emergency service / severity logic.

1. `implicit_help_agent.py`
   - Recognizes common dispatcher intake prompts such as `what is your emergency`, `kya emergency hai`, `are you able to speak freely`, `is there something you would like help with`, and `say yes if you need help`.
   - Treats a broad `what happened / what is the emergency` question as unanswered when the caller replies only with unrelated casual conversation.
   - Detects a multi-marker social exchange (for example, addressing `Rahul`, saying it has been a long time, and asking what the other person is doing) only when it occurs in a dispatcher-question context.
   - Adds the `apparent_other_person_conversation` evidence signal. Ordinary social conversation without dispatcher context remains unflagged.
   - Direct requests for help remain separately recorded as `direct_help_cue`; they are not re-labelled as covert requests.

2. `conversation_agent.py`
   - Reuses the deterministic contextual turn analysis to project auditable `safety_question_avoided`, `repeated_evasion`, and `apparent_other_person_conversation` cues into the existing CRCS implicit-help evidence channel.
   - Does not import the standalone contextual agent's aggregate score or optional LLM judgement into CRCS.

3. `incident_session.py`
   - Clarifies the distinction between the ConversationAgent's CRCS evidence cues and the separate `implicit_help_agent` score shown to the dispatcher.

4. `followup_support.py`
   - Adds a dispatcher-readable explanation for the new social-conversation cue.

5. Tests
   - Adds coverage for common dispatcher phrasings, realistic Hinglish social diversion with dispatcher prompts, direct help later in the same conversation, context-free ordinary conversation, and the CRCS projection.

## CRCS boundary

The standalone `final.implicit_help` score remains a separate dispatcher-review signal and is not directly added to CRCS, severity, or service recommendation. The CRCS `implicit_help` row comes from the existing ConversationAgent cue channel. This preserves the original design boundary while ensuring the new deterministic contextual cues can appear in that CRCS channel.

## Validation performed in this patch workspace

- `py_compile` on modified Python modules: passed.
- Targeted regression set: **110 passed, 2 skipped**.
- The exact Hinglish dispatcher-dialogue simulation produced:
  - standalone contextual implicit-help: **78 / strong**
  - CRCS implicit-help component: **67 / ok**
  - signals: `safety_question_avoided`, `repeated_evasion`, `apparent_other_person_conversation`.
- No-context ordinary social conversation remains `none`.
- Ordinary pizza order in response to generic `How can I help you?` remains `none`.

A full suite was not validated in this patch environment. Other project tests require the Silero VAD Torch Hub cache, Streamlit, and local PANNs assets; the user's Windows environment should run the final full suite after applying the patch.

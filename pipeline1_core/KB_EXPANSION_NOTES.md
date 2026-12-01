# AECI Knowledge Base Expansion — 2026-11-02

This is a targeted knowledge-base and retrieval update for the existing merged AECI project.

## Contents

- Expands the existing top-level `.txt` category notes with additional emergency subtypes, English/Hindi/Hinglish spoken variants, fields to preserve, and disambiguation cautions.
- Adds 10 source-attributed JSON protocol chunks and enriches the existing silent-caller protocol: general accident, road traffic accident, missing person, natural disaster, trapped person, poisoning/toxic exposure, snakebite/animal bite, personal safety/following, police/security, and gas/electrical hazard.
- Extends `rag_retriever.py` with category mappings and Hindi/Hinglish alias phrases.
- Changes protocol matching so a specific keyword hit returns matching protocols; category fallback returns only one category-default protocol instead of every same-category protocol. This prevents unrelated medical protocols from appearing on every medical call.
- Adds `tests/test_kb_expansion.py`.

## Important architectural limitation

`service_agent.py` uses the top-level category `.txt` note returned by `get_context()`. `aeci_pipeline.py` separately loads JSON protocol files and calls `match_protocols()`. The EmergencyExtractor in `emergency_processor.py` uses its own system prompt and few-shot examples; it does not consume this knowledge base directly. Therefore this patch improves service-agent grounding and protocol retrieval, but does not itself train or fine-tune emergency-type classification.

## Safety and validation limits

- The new documents focus on recognition and information capture, not treatment instructions.
- India-specific material is prioritized where public official sources are available. Some reference material remains international and is clearly described as such.
- This is not a certified Emergency Medical Dispatch protocol set. Obtain review from a clinician, certified EMD instructor and relevant State/UT PSAP / fire / police domain experts before operational use.
- Live NDMA alerts, local contact numbers, live hospital availability and dispatch decisions are not implemented by these static documents.

## Apply

Extract this ZIP into the root of `aeci_fixed_merged` and allow the listed files to be merged / replaced. Keep a backup first. Then run:

```cmd
python -m pytest tests\test_kb_expansion.py -q
python -m pytest tests\test_pipeline.py tests\test_workflow.py -q
python -m pytest -q --tb=short
```

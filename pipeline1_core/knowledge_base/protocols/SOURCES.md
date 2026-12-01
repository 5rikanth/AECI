# AECI Knowledge Base — Sourcing & Verification Notes

Generated 2026-08-31 for the AECI (Adaptive Emergency Call Intelligence) capstone project.

## What this is

Seventeen JSON protocol files in `knowledge_base/protocols/`, grouped by their `category` and `subtype` fields. Each entry is a
structured, retrieval-ready protocol chunk intended for the RAG / "protocol
grounding" layer described in the AECI architecture (Slide 19 of the deck) —
i.e., the layer that lets the risk-scoring agent cite a specific, verified
protocol rather than free-generating advice.

## Schema (consistent across all files)

Each file contains one or more protocol objects with:
- `protocol_id`, `title`, `summary`, `trigger_keywords`
- The substantive content, structured as `recognition_criteria`,
  `decision_logic`, `core_principles`, or similar depending on the category
- `dispatcher_actions` — concrete next steps
- `caveats` — explicit scope limits and known gaps
- `priority` — critical / high / medium
- `sources` — each with publisher, title, URL, and access date
- `verification_status` — an honest statement of how far this has been
  checked, written so the next reviewer knows exactly what's left to do

## Sourcing approach

Every claim traces to a publicly accessible source rather than being
generated from general knowledge:

| File | Primary sources |
|---|---|
| `medical/cardiac_arrest.json` | AHA/Circulation scientific statements on telephone-CPR (T-CPR); Japanese nationwide Utstein-style OHCA study (ILCOR-aligned) |
| `medical/breathing_emergency.json` | Mayo Clinic, American College of Emergency Physicians, Mass General Brigham first-aid guidance |
| `medical/medical_emergency.json` | American Heart Association / American Stroke Association (BE-FAST, heart-attack warning signs) |
| `violence/violence_emergency.json` | US domestic-violence dispatch protocols (NJ Division of Criminal Justice, Alliance for HOPE International, IAED Journal / PPDS Protocol 114, New Orleans Blueprint for Safety) |
| `fire/fire_emergency.json` | Cornell and Stanford emergency-management guidance, Onondaga County 911, IAED Journal case documentation |
| `silent_caller/silent_caller.json` | UK Police "Silent Solution" system (Thames Valley Police, Met Police, IOPC); Stokoe & Richardson 2023 — the same paper already cited as Paper 7 in your literature survey |
| `general/dispatch_guidelines.json` | NENA 9-1-1 Call Processing Standard (US reference standard); India's ERSS-112 via MHA and 112.gov.in official pages |

## What is verified vs. what still needs a human pass

**Solidly sourced (public, attributable, cross-checked across ≥2 sources per topic):**
recognition cues for cardiac arrest, choking, stroke, heart attack; the
mechanics of the UK Silent Solution system; core NENA call-data requirements;
ERSS-112's architecture and intake channels.

**Explicitly flagged as gaps in each file's `verification_status` / `caveats`:**
1. None of this has been checked by a certified Emergency Medical Dispatch
   (EMD) instructor, a clinician, or a domain expert — it is built from
   publicly documented consensus guidance, not a licensed EMD protocol set
   (e.g., NAEMD/IAED's actual proprietary card decks, which are not public).
2. ERSS-112's **internal** call-taking scripts are not publicly documented
   anywhere I could find — only its architecture and channels are public.
   If AECI needs India-specific script content (as opposed to the general
   US-sourced dispatch principles used here), that has to come directly from
   C-DAC or a state PSAP, not from open web sources.
3. The domestic-violence protocol is entirely US-sourced; question phrasing
   and legal framing should be checked against Indian procedure (and
   ideally your ethics/domain advisor) before this is treated as
   deployment-ready, given the sensitivity of that category.
4. Nothing here is a substitute for the certified protocol set an actual
   EMD system would run — treat these as a defensible, citable starting
   knowledge base for your RAG layer and benchmark work, not a finished,
   clinically-validated product.

Every source has a real URL and access date in the JSON, so each claim in
your final report/thesis can be footnoted directly back to it.


## Knowledge-base expansion (2026-11-02)

Additional structured protocol files added:

| File | Scope | Primary source basis |
|---|---|---|
| `general_accident.json` | Generic accident report and victim-detail capture | MoRTH 2025 road-accident victim scheme; MHA ERSS-112 |
| `road_traffic_accident.json` | Road collision, pedestrian, hit-and-run, victim and ambulance data | MoRTH Gazette notification, 5 June 2025 |
| `missing_or_vulnerable_person.json` | Missing person, with child-specific SOP caveat | WCD / TrackChild Missing Child SOP; Child Helpline / Child Tracking System |
| `natural_or_environmental_disaster.json` | Multi-hazard / environmental disaster intake | NDMA SACHET; MHA / NDMI ERSS disaster extension |
| `trapped_person_or_technical_rescue.json` | Entrapment and rescue information capture | NDRF Civil Defence Rescue Services; NDMA / ERSS |
| `poisoning_overdose_or_toxic_exposure.json` | Poisoning / overdose / chemical exposure identification | NCDC Poison Information Centres; MHA ERSS |
| `snakebite_or_animal_bite.json` | Snakebite and animal-bite recognition | NCDC National Programme for Snakebite; NCDC poison information resources |
| `personal_safety_following_stalking_or_threat.json` | Personal safety and indirect / contextual caller cues | Stokoe & Richardson 2023; published Silent Solution guidance; MHA ERSS |
| `property_crime_or_active_public_security_incident.json` | Theft, robbery, break-in, weapons and public violence | MHA ERSS-112 framework |
| `gas_leak_electrical_or_hazardous_atmosphere.json` | Gas leak, electrical hazard and fumes | MHA ERSS; NDRF Civil Defence / Fire Services context |

The expanded collection contains 17 protocol files. The files are stored by protocol subtype; protocol IDs are the stable identifiers.

### Scope and safety limits

- These additions improve retrieval coverage and provide more explicit recognition cues and call-data fields. They do **not** train or fine-tune the emergency extraction model.
- The EmergencyExtractor uses its own prompt and examples. Better category prediction may require separate few-shot examples and evaluation in `emergency_processor.py`.
- Medical and rescue entries are recognition / information-capture aids. They deliberately avoid improvised treatment instructions.
- The missing-child SOP is child-specific; do not generalize it into an adult missing-person legal procedure.
- NDMA SACHET is a live official alert service, but this local static knowledge base does not query it. Do not claim live alert verification.
- All procedures must be checked against the relevant State / UT PSAP and reviewed by an appropriate clinician, certified EMD instructor, police / fire / rescue domain expert before operational use.

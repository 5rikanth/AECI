# CRCS evaluation: human label schema

A label file is CSV (UTF-8) or JSON (list of objects) with the columns below. `evaluation/labels_template.csv` is a
ready-to-fill CSV with one row per saved AECI result and **every label column blank**. Blank rows are treated as
*unlabelled* and are never used in a metric. Nothing in this repository has been labelled yet.

| Column | Allowed values | Meaning |
|---|---|---|
| `case_id` | text | unique id (default: result file name without extension) |
| `source_path` | file name | saved AECI result (`*_result.json` / `*_incident.json`) the label belongs to |
| `split` | `dev` / `test` | `dev`: may be used to study or tune. `test`: **never** used for tuning; confirm once at the end |
| `language` | free text (e.g. `hi`, `en`, `hinglish`) | spoken language(s) |
| `recording_quality` | `clean` / `noisy` / `reverberant` / `low_volume` / `telephone` / `other` | recording conditions |
| `emergency_present` | `yes` / `no` / `uncertain` | whether a real emergency is present, judged by the reviewer from the audio. `uncertain` cases are excluded from emergency-detection metrics and counted |
| `expected_emergency_type` | the extractor's types (`fire`, `medical_emergency`, `accident`, ...) | reviewer's own assessment |
| `expected_severity` | `low` / `medium` / `high` / `critical` / `unknown` | assessed **independently** of the system's severity |
| `expected_victims` | `;`-separated text | e.g. `one man; caller's mother` |
| `expected_conditions` | `;`-separated `person: condition` | e.g. `one man: unconscious; one man: difficulty breathing` |
| `required_services` | `;`-separated from `ambulance`, `police`, `fire_brigade`, `rescue` | services that are actually needed |
| `applicable_protocol` | text / KB id | protocol that should apply, when identifiable |
| `human_evidence_strength` | `weak` / `moderate` / `strong` | how strong the **evidence in the call itself** is that help is needed (NOT how sure you are the system is right) |
| `reviewer_id` | text | who labelled |
| `second_reviewer_strength` | `weak` / `moderate` / `strong` / blank | independent second rating for a subset |
| `disagreement_resolved` | `yes` / `no` / `n/a` | if two ratings differ, `yes` means `human_evidence_strength` holds the adjudicated value. Unresolved disagreements are excluded from validity analyses and counted |
| `reviewer_notes` | text | free text, including doubts |

## Rules
1. **Label blind.** Listen to the audio. The template deliberately contains no CRCS and no system severity/service. The ASR transcript is
   included only for convenience; judge the audio.
2. **Independence.** Do not label with the system's output open next to you. Do not copy system values into expected_* columns.
3. **Splits.** Assign `split` before looking at any score. Tune on `dev` only; report final numbers on `test` once.
4. **Honest uncertainty.** Use `uncertain` and notes instead of guessing. The human rating is a reference standard, not infallible truth.
5. Never label recordings you cannot hear. Never create labels from system output.

## Format illustration (NOT data)
`case_id=EXAMPLE, source_path=EXAMPLE_result.json, split=dev, language=hinglish, recording_quality=noisy, emergency_present=yes,
expected_emergency_type=fire, expected_severity=high, expected_victims=one man, expected_conditions=one man: unconscious,
required_services=fire_brigade;ambulance, human_evidence_strength=strong, reviewer_id=R1`

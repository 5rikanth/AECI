# Plan for a pilot labelled set (target 100-200 calls; none exist yet)

The existing data does not allow a meaningful validity study: 18 saved results, no labels, and few distinct scenarios.
Target strata for a first pilot (adjust to what can actually be recorded or sourced with consent):

| Stratum | Target n | Notes |
|---|---:|---|
| Normal conversations / no emergency | 30 | essential: without negatives, specificity and false positives cannot be measured |
| Genuine emergencies, one service | 40 | medical, fire, police, rescue, accident |
| Multiple victims / multiple services | 25 | blast + injury, fire + unconscious person |
| Ambiguous / indirect help-seeking | 20 | covert distress, silent or restricted callers |
| Noisy / low-volume / telephone-band | 20 | acoustic conditions |
| Languages | spread across all strata | Hindi, English, Hinglish; add others only if ASR supports them |

Steps: (1) record or source calls with consent; (2) run them through AECI so `*_result.json` files exist; (3) generate the template with
`python tools/evaluate_crcs.py --make-template evaluation/labels_template.csv`; (4) assign `split` first (suggest ~60/40 dev/test, stratified);
(5) two independent reviewers on at least 20% of cases; (6) run `python tools/evaluate_crcs.py --labels evaluation/labels.csv --split dev`.
Near-duplicate recordings of one scripted scenario must stay in the **same** split.

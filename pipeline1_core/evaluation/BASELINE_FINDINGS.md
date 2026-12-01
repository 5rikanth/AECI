# CRCS baseline: what the data does and does not show

Produced by `python tools/evaluate_crcs.py` on the **18 saved real results** in `recordings/` (formula and weights unchanged).
Full numbers: `evaluation/output/baseline/summary.md`, `summary.json`, `case_results.csv` and the PNG plots.

## Not established (needs human labels, which do not exist yet)
* Whether any CRCS value is "right", whether the weights are good, whether the bands mean anything.
* Emergency-detection precision / recall / specificity / F1, Spearman correlation with human evidence strength, observed emergency rate per band, calibration.
  **None of these was computed.** There are 0 labelled cases. The evaluator refuses to report them without labels.
* The 18 results are not a diverse sample: 16 distinct transcripts, mostly emergency scripts spoken by the developers, only 3 with no emergency content.

## Supported by the data (descriptive facts about this sample and the formula)
1. **Formula/weights verified against the code:** text .30, acoustic .25, conversation .15, implicit-help .15, ASR .10, protocol .05 (sum 1.0). Stored CRCS equals the CRCS recomputed with the current code in 18/18 cases.
2. **Observed range is narrow and capped:** CRCS 0.0-52.5, median 41.2; 12 of 18 fall in 41-60, none above 60. Even the clearest emergency scripts (text component 75-100) scored 37.2-52.5.
3. **"Ran but found nothing" is scored 0 and stays in the denominator.** Conversation found no cue in 12/18 and implicit-help in 16/18, so on average **38.9% of the weight** was held by components with score 0. For the 14 strong-text cases that share was 31.4%.
4. **What-if (descriptive only):** treating a no-cue conversation/implicit-help result as "not applicable" would raise the median CRCS from 41.2 to 58.6 (max 70.1) and move 11/18 cases into a different 20-point band. Removing ASR reliability alone would lower the median to 35.3 (11/18 band changes).
5. **ASR reliability adds points regardless of content:** mean contribution 9.0 points; in the 3 cases where the extractor found no emergency content it still contributed 7.4 points (CRCS 17.6-26.2 for those cases).
6. 3 cases had a failed/unavailable component; one of them has 22% evidence coverage and CRCS 0.0. Availability of a component says nothing about whether its evidence was complete or correct.

## Hypotheses (ranked by how much the data above supports them; NONE validated)
1. **Cue-less components compress the score.** A single, clear statement can structurally not trigger conversation-pattern cues, yet its absence pulls CRCS down. Test: on labelled `dev` data, compare Spearman(CRCS, human strength) and the count of strong-human cases scoring below 70 for the `current` vs `no_cue_cues_excluded` variants.
2. **ASR reliability is not risk evidence.** It measures transcript trustworthiness. Test: variant `asr_excluded` vs `current` on dev; if it does not help ranking, consider showing ASR reliability as a separate uncertainty indicator instead of a score component.
3. **Acoustic weight (.25) may exceed its observed contribution** (mean 2.1 points when used in this sample). Test with labelled noisy / hazard-sound cases before drawing any conclusion; this sample has no acoustic ground truth.
4. Wording bands (>=70 strong, >=40 moderate) are the code's own and unvalidated; do not present them as risk levels.

## Rules for any change
Do not change weights, thresholds or the formula until: (a) >= ~100 labelled cases with a spread of strengths and negatives exist, (b) candidates are compared on the `dev` split only, (c) the chosen candidate is confirmed once on the untouched `test` split, (d) the result is reported with its sample size.

# CRCS evaluation report

**What CRCS is:** a weighted evidence-strength score (0-100). It is not a probability of an emergency and has not been calibrated. This report evaluates it; it does not change it.

## 1. Formula and weights verified against the code

`CRCS = sum(w_i * s_i) / sum(w_i over components with status ok and a score); missing components renormalised, ran-and-found-nothing components are scored 0 and stay in the denominator`

| Component | Weight |
|---|---:|
| text | 0.3 |
| acoustic | 0.25 |
| conversation | 0.15 |
| implicit_help | 0.15 |
| asr | 0.1 |
| protocol | 0.05 |

Sum = 1.0 (sums to 1: True). Sub-cue aggregation: `max_plus_corroboration`. Code wording bands: [(70, 'Strong evidence'), (40, 'Moderate evidence'), (15, 'Weak evidence'), (0, 'Little/no evidence')].

## 2. Data used

* Saved result files read: **18** (excluded/unreadable: 0).
* Stored CRCS equals the CRCS recomputed with the current code in 18/18 cases.
* **Human labels: none supplied. No label-based metric is reported.**

## 3. CRCS distribution (descriptive)

n=18, mean 37.85, median 41.2, range 0.0-52.5

## 4. Component-level analysis

| Component | Weight | scored positive | ran, no cue (score 0) | failed | unavailable | skipped | n/a | mean contribution (pts) | mean effective weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text | 0.3 | 14 | 3 | 0 | 1 | 0 | 0 | 22.25 | 0.3 |
| acoustic | 0.25 | 13 | 5 | 0 | 0 | 0 | 0 | 2.12 | 0.267 |
| conversation | 0.15 | 5 | 12 | 0 | 1 | 0 | 0 | 2.03 | 0.15 |
| implicit_help | 0.15 | 2 | 16 | 0 | 0 | 0 | 0 | 1.0 | 0.16 |
| asr | 0.1 | 17 | 0 | 0 | 1 | 0 | 0 | 9.0 | 0.1 |
| protocol | 0.05 | 16 | 2 | 0 | 0 | 0 | 0 | 3.31 | 0.053 |

A component being *available* means it ran. It does not mean its evidence was complete or correct.

## 5. How zero, missing and inapplicable evidence is handled (what-if, not a recommendation)

| Variant | CRCS distribution |
|---|---|
| current | n=18, mean 37.85, median 41.2, range 0.0-52.5 |
| no_cue_cues_excluded | n=18, mean 51.26, median 58.6, range 0.0-70.1 |
| asr_excluded | n=18, mean 32.63, median 35.3, range 0.0-47.9 |
| no_cue_cues_and_asr_excluded | n=18, mean 46.14, median 52.9, range 0.0-67.0 |
| missing_counted_as_zero | n=18, mean 37.85, median 41.2, range 0.0-52.5 |

Cases whose 20-point analysis band would change vs the current formula: {'no_cue_cues_excluded': 11, 'asr_excluded': 11, 'no_cue_cues_and_asr_excluded': 5, 'missing_counted_as_zero': 0}.

Mean share of the weight held by components that ran but found no cue: **0.389**.

Cases with strong text evidence (text component >= 75): n=14; CRCS n=14, mean 43.72, median 44.3, range 37.2-52.5; mean weight held by no-cue components: 0.314.

Cases where the extractor found no emergency content (text == 0): n=3; CRCS n=3, mean 23.07, median 25.4, range 17.6-26.2; mean ASR-reliability contribution 7.42 points.

What-if analyses on stored component scores. They show the formula's behaviour; they do not show which treatment is correct. Choosing one needs labelled dev data and confirmation on held-out test data.

## 6. Emergency detection (existing extractor outcome, evaluated separately from CRCS)

Not computed: no label file supplied. Human labels are required (see evaluation/LABEL_SCHEMA.md); no metric is reported on unlabelled recordings.

## 7. Evidence-strength validity (CRCS vs independent human rating)

Not computed: no label file supplied. Human labels are required (see evaluation/LABEL_SCHEMA.md); no metric is reported on unlabelled recordings.

## 8. Provisional score bands

| Band | cases | labelled | human weak/mod/strong | emergency yes/no | observed emergency rate |
|---|---:|---:|---|---|---|
| 0-20 | 2 | 0 | 0/0/0 | 0/0 | None |
| 21-40 | 4 | 0 | 0/0/0 | 0/0 | None |
| 41-60 | 12 | 0 | 0/0/0 | 0/0 | None |
| 61-80 | 0 | 0 | 0/0/0 | 0/0 | None |
| 81-100 | 0 | 0 | 0/0/0 | 0/0 | None |

Analysis bins, not validated thresholds. Observed rates describe this sample only and are not probabilities for future calls.

## 9. Calibration

not_computed: no label file supplied. Human labels are required (see evaluation/LABEL_SCHEMA.md); no metric is reported on unlabelled recordings.

## 10. Cases for human review

Candidates only. Unless marked LABELLED they are **not** established failures.

* `2026-10-04T144250_cf407aef_result.json` CRCS 0.0 system unknown/unknown - ""
  * UNLABELLED: component(s) failed/unavailable: text, conversation, asr
  * UNLABELLED: low evidence coverage 22%
* `2026-10-04T201548_ee86a668_result.json` CRCS 44.7 system fire/critical - "मेरे घर में आग लगी है और मुझे सांस लेने में तकलीफ हो रही है मैंने बहुत smoke inhaled कर लि"
  * UNLABELLED: strong text evidence but CRCS only 45 (no-cue components hold 55% of weight)
* `2026-10-04T201832_874ddc41_result.json` CRCS 42.1 system accident/high - "मैं एक half constructed building के नीचे वाले parking area में हूँ पहले मुझे लगा transform"
  * UNLABELLED: strong text evidence but CRCS only 42 (no-cue components hold 30% of weight)
* `2026-10-07T203835_0d0621df_result.json` CRCS 44.8 system fire/critical - "भाई कंस्ट्रक्शन सेल्फ के basement में एक cloud blast हुआ और glass टूटने की आवाज आई और एक w"
  * UNLABELLED: strong text evidence but CRCS only 45 (no-cue components hold 30% of weight)
* `2026-10-07T204402_1f518d3b_result.json` CRCS 41.0 system accident/high - "hello हाँ construction site के basement में loud blast हुआ और glass तोटने की आवाज आई और एक"
  * UNLABELLED: strong text evidence but CRCS only 41 (no-cue components hold 30% of weight)
* `2026-10-07T204606_93b4209f_result.json` CRCS 41.0 system accident/high - "hello हाँ construction site के basement में loud blast हुआ और glass तोटने की आवाज आई और एक"
  * UNLABELLED: strong text evidence but CRCS only 41 (no-cue components hold 30% of weight)
* `2026-10-07T204626_a6b43a10_result.json` CRCS 41.2 system accident/high - "मेरे घर के पास मुझे गोलियों की आवाज आ रही है और मुझे मदद चाहिए"
  * UNLABELLED: strong text evidence but CRCS only 41 (no-cue components hold 30% of weight)
* `2026-10-07T204838_343b0475_result.json` CRCS 37.2 system trapped_person/high - "मेरे घर के बाहर कोई है और वो खिड़की से अंदर आने की कोशिश कर रहा है मुझे मदद चाहिए"
  * UNLABELLED: strong text evidence but CRCS only 37 (no-cue components hold 30% of weight)
* `2026-10-08T091606_f941b267_result.json` CRCS 44.8 system fire/critical - "वह जल्दी हेल्प चाहिए कंस्ट्रक्शन साइड के बेसमेंट में एक लाउड प्लास्ट हुआ है उसके बाद क्लास"
  * UNLABELLED: strong text evidence but CRCS only 45 (no-cue components hold 30% of weight)
* `2026-10-08T091810_e02c2da7_result.json` CRCS 44.8 system fire/critical - "वह जल्दी हेल्प चाहिए कंस्ट्रक्शन साइड के बेसमेंट में एक लाउड प्लास्ट हुआ है उसके बाद क्लास"
  * UNLABELLED: strong text evidence but CRCS only 45 (no-cue components hold 30% of weight)
* `2026-10-08T091946_929b77b3_result.json` CRCS 49.1 system fire/critical - "भैये जल्दी हेल्प से ही ये कंस्ट्रक्शन साइड के बेसमेंट में एक लालू प्लास्ट हुआ है उसके बाद "
  * UNLABELLED: strong text evidence but CRCS only 49 (no-cue components hold 30% of weight)
* `2026-10-08T092236_13cad8d9_result.json` CRCS 44.3 system fire/critical - "मेरे घर के पास gas cylinder ब्लास्ट हुआ निबर अनकॉन्शिस है और smoke पूरा area में spread हो"
  * UNLABELLED: strong text evidence but CRCS only 44 (no-cue components hold 55% of weight)

## 11. Plots
crcs_distribution.png, component_contributions.png, component_outcomes.png

## 12. Limitations
* Without human labels nothing here shows whether the CRCS is meaningful.
* Saved results are not a random sample of calls.
* Observed rates and correlations from small samples are unstable.
* The what-if variants describe the formula; they are not validated alternatives.

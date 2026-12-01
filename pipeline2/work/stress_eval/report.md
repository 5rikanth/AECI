# Pipeline 2 stress model: evaluation

Backbone: `microsoft/wavlm-base-plus` (frozen), features: layer6, classifier: standardised logistic regression. Thresholds (chosen on validation speakers): {'balanced': 0.3867, 'high_precision': 0.7973}.

Labels: stressed = anger, fear, panic/scream, pain, crying; not stressed = neutral, calm, happy, excited, pleasure; ambiguous emotions excluded from training. Proxy labels from acted/collected emotion data.

| Test set | Clips | AUC | Balanced acc. | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|
| Validation (model selection) | 2365 | 0.9185 | 0.8506 | 0.9047 | 0.7965 | 0.8785 |
| CREMA-D test (unseen speakers) | 427 | 0.9295 | 0.8197 | 0.9369 | 0.7024 | 0.8473 |
| ASVP-ESD test (unseen actors) | 1012 | 0.8533 | 0.7624 | 0.8361 | 0.6887 | 0.7944 |
| RAVDESS (unseen corpus) | 864 | 0.8634 | 0.7648 | 0.6693 | 0.8604 | 0.726 |
| ASVP-ESD screams only (test) | 601 | 0.9149 | 0.7989 | 0.9091 | 0.6887 | 0.603 |

## Mean stress probability by emotion (includes emotions never trained on)

**CREMA-D test (unseen speakers)**: anger 0.815 (n=111), disgust 0.671 (n=111), fear 0.762 (n=111), happy 0.302 (n=111), neutral 0.295 (n=94), sad 0.655 (n=111)

**ASVP-ESD test (unseen actors)**: anger 0.393 (n=58), anger (nonverbal) 0.723 (n=126), boredom 0.128 (n=4), boredom (nonverbal) 0.57 (n=47), breath (nonverbal) 0.813 (n=13), disappointment 0.34 (n=18), disappointment (nonverbal) 0.525 (n=10), disgust 0.121 (n=12), disgust (nonverbal) 0.489 (n=163), excited 0.284 (n=22), excited (nonverbal) 0.353 (n=23), fear 0.766 (n=8), fear (nonverbal) 0.823 (n=132), happy 0.339 (n=24), happy (nonverbal) 0.22 (n=193), neutral 0.192 (n=68), neutral (nonverbal) 0.4 (n=28), pain 0.793 (n=5), pain (nonverbal) 0.767 (n=119), pleasure 0.073 (n=8), pleasure (nonverbal) 0.438 (n=103), sad 0.32 (n=12), sad (nonverbal) 0.686 (n=95), surprise 0.479 (n=17), surprise (nonverbal) 0.573 (n=146)

**RAVDESS (unseen corpus)**: anger 0.551 (n=192), calm 0.138 (n=192), disgust 0.437 (n=192), fear 0.537 (n=192), happy 0.225 (n=192), neutral 0.112 (n=96), sad 0.253 (n=192), surprise 0.255 (n=192)

**ASVP-ESD screams only (test)**: excited 0.284 (n=22), excited (nonverbal) 0.353 (n=23), fear (nonverbal) 0.823 (n=132), happy 0.339 (n=24), happy (nonverbal) 0.22 (n=193), neutral 0.192 (n=68), neutral (nonverbal) 0.4 (n=28), pleasure 0.073 (n=8), pleasure (nonverbal) 0.438 (n=103)

## Notes

- Reference: Older AECI learned distress score (PANNs embedding + PCA + LR, leave-one-corpus-out): AUC 0.752 on CREMA-D, 0.846 on RAVDESS (different subsets; see eval_data/distress_clf_report.md).
- RAVDESS is never used for training or for any choice: it measures generalisation to a new corpus.
- Labels are a stress proxy from acted/collected emotion audio, not measured stress. Real-stress test: VerBIO (pending access).
- Not calibrated: P(stressed) is a classifier score, not a probability of an emergency.

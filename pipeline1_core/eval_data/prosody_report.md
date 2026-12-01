# Speech prosody features: do they separate distress from calm speech?

Tuning set (dev): 670 clips.  Held-out set (test, different actors): 540 clips.

AUC 0.5 = no separation, 1.0 = perfect (either direction counts: 0.0 means perfectly reversed). CIs resample whole actors.

| feature | direction (dev) | AUC dev [95% CI] | AUC test [95% CI] | threshold (dev) | test recall | test false alarm | recommended |
|---|---|---|---|---|---|---|---|
| f0_median_hz | higher in distress | 0.82 [0.79-0.85] | 0.74 [0.71-0.78] | 240.65 | 34% | 2% | no (speaker-dependent) |
| f0_std_st | higher in distress | 0.50 [0.43-0.57] | 0.53 [0.48-0.58] | 3.004 | 25% | 16% | no |
| f0_range_st | higher in distress | 0.51 [0.44-0.58] | 0.52 [0.48-0.57] | 9.256 | 25% | 14% | no |
| f0_delta_st | higher in distress | 0.74 [0.70-0.79] | 0.65 [0.61-0.70] | 0.218 | 35% | 11% | YES |
| voiced_fraction | lower in distress | 0.21 [0.17-0.27] | 0.54 [0.48-0.59] | 0.914 | 89% | 91% | no |
| db_std | higher in distress | 0.74 [0.69-0.80] | 0.76 [0.72-0.79] | 7.963 | 51% | 7% | YES |
| db_range | higher in distress | 0.70 [0.64-0.76] | 0.77 [0.73-0.80] | 24.698 | 58% | 6% | YES |
| speech_level_db | higher in distress | 0.93 [0.90-0.96] | 0.79 [0.75-0.82] | -43.355 | 99% | 100% | no (gain-dependent) |
| hf_ratio_db | higher in distress | 0.73 [0.66-0.79] | 0.62 [0.58-0.66] | -12.9 | 37% | 18% | no |
| centroid_hz | higher in distress | 0.86 [0.83-0.89] | 0.67 [0.62-0.71] | 1703.784 | 33% | 17% | no |
| flatness | higher in distress | 0.77 [0.70-0.83] | 0.64 [0.59-0.68] | 0.029 | 39% | 20% | no |

## Test AUC by emotion (each emotion vs calm)

- f0_median_hz: angry 0.79, fearful 0.70
- f0_std_st: angry 0.60, fearful 0.46
- f0_range_st: angry 0.59, fearful 0.46
- f0_delta_st: angry 0.67, fearful 0.64
- voiced_fraction: angry 0.50, fearful 0.58
- db_std: angry 0.94, fearful 0.57
- db_range: angry 0.95, fearful 0.58
- speech_level_db: angry 0.95, fearful 0.63
- hf_ratio_db: angry 0.75, fearful 0.49
- centroid_hz: angry 0.75, fearful 0.58
- flatness: angry 0.69, fearful 0.58

## Recommended features

- f0_delta_st: higher in distress, threshold 0.218
- db_std: higher in distress, threshold 7.963
- db_range: higher in distress, threshold 24.698

Rank correlation between recommended features (near +-1 means they say the same thing; count them once):
- f0_delta_st ~ db_std: 0.20
- f0_delta_st ~ db_range: 0.20
- db_std ~ db_range: 0.93

## Limits

- Acted speech (RAVDESS, CREMA-D): English, studio-like, not emergency calls; no Hindi and no phone-line audio.
- A single call has no speaker baseline: pitch is judged relative to the clip's own median only.
- Passing this check is necessary, not sufficient: real fear differs from acted fear. Use as supporting evidence only.
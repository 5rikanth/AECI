# Distress indicator evaluation

Clips: 1370 listed, 1370 assessed (788 distress, 582 none), 0 not assessed.

## Level vs. label

| level | distress clips | none clips |
|---|---|---|
| none_detected | 465 | 540 |
| possible | 297 | 42 |
| indicated | 26 | 0 |

**possible or above (>= 2 points):** recall 41% (caught 323 of 788), false-alarm rate 7% (42 of 582 non-distress clips flagged), precision 88% (depends on the class balance of this set).

**indicated (>= 4 points):** recall 3% (caught 26 of 788), false-alarm rate 0% (0 of 582 non-distress clips flagged), precision 100% (depends on the class balance of this set).

Points AUC (separates distress from none, 0.5 = chance): 0.750

## Points threshold sweep

| flag when points >= | recall | false-alarm |
|---|---|---|
| 0 | 100% | 100% |
| 1 | 83% | 46% |
| 2 | 41% | 7% |
| 3 | 7% | 0% |
| 4 | 3% | 0% |
| 5 | 0% | 0% |
| 6 | 0% | 0% |

## How often each cue fires

| cue | in distress clips | in none clips |
|---|---|---|
| distress_sound | 6% | 0% |
| loud_speech | 5% | 0% |
| loudness_variation | 63% | 28% |
| pitch_agitation | 51% | 25% |
| whispered_or_quiet_speech (context only) | 9% | 26% |

A cue that fires as often on none clips as on distress clips carries no information on this set.

## Per source

- cremad (546 clips): recall 26%, false-alarm 1% at possible-or-above
- esc50 (152 clips): recall 100%, false-alarm 9% at possible-or-above
- ravdess (672 clips): recall 49%, false-alarm 10% at possible-or-above

## Per sub-class (share flagged possible-or-above)

- cremad/angry/HI [distress, n=16]: 69%
- cremad/angry/LO [distress, n=17]: 18%
- cremad/angry/MD [distress, n=14]: 43%
- cremad/angry/XX [distress, n=135]: 35%
- cremad/fearful/HI [distress, n=13]: 31%
- cremad/fearful/LO [distress, n=13]: 0%
- cremad/fearful/MD [distress, n=12]: 17%
- cremad/fearful/XX [distress, n=144]: 15%
- cremad/neutral/XX [none, n=182]: 1%
- esc50/brushing_teeth [none, n=8]: 12%
- esc50/can_opening [none, n=8]: 12%
- esc50/clock_alarm [none, n=8]: 0%
- esc50/clock_tick [none, n=8]: 0%
- esc50/crying_baby [distress, n=40]: 100%
- esc50/door_wood_knock [none, n=8]: 12%
- esc50/footsteps [none, n=8]: 12%
- esc50/keyboard_typing [none, n=8]: 12%
- esc50/mouse_click [none, n=8]: 12%
- esc50/pouring_water [none, n=8]: 0%
- esc50/rain [none, n=8]: 0%
- esc50/vacuum_cleaner [none, n=8]: 12%
- esc50/washing_machine [none, n=8]: 12%
- esc50/water_drops [none, n=8]: 25%
- esc50/wind [none, n=8]: 0%
- ravdess/angry/normal [distress, n=96]: 47%
- ravdess/angry/strong [distress, n=96]: 67%
- ravdess/calm/normal [none, n=96]: 12%
- ravdess/calm/strong [none, n=96]: 8%
- ravdess/fearful/normal [distress, n=96]: 30%
- ravdess/fearful/strong [distress, n=96]: 53%
- ravdess/neutral/normal [none, n=96]: 10%

## Calibration of points -> P(distress)

Logistic fit on points, 5-fold cross-validation split by speaker/source group, n=1370.
Brier 0.196 (always predicting the prevalence: 0.244; lower is better), expected calibration error 0.033.

| points | P(distress) on this set |
|---|---|
| 0 | 0.29 |
| 1 | 0.609 |
| 2 | 0.856 |
| 3 | 0.958 |
| 4 | 0.989 |
| 5 | 0.997 |

## Limits

- Acted speech (RAVDESS) and environmental sound (ESC-50) are not emergency calls; there is no Hindi and no phone-line audio.
- The class balance was chosen when the manifest was built, so these probabilities hold for this set, not for real callers.
- Rapid-speech is not evaluated (no ASR was run); loudness depends on the recording gain of each dataset.
- Use the numbers as a behaviour check. Never quote them as accuracy on emergency calls.
- Distress indicators remain evidence only; they never change CRCS, severity or the recommended service.
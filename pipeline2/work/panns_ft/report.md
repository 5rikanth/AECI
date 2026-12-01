# PANNs fine-tuning for emergency sounds

Base: CNN14 AudioSet checkpoint `Cnn14_mAP=0.431.pth`. Chosen variant: **finetune** (validation mAP by variant: {'probe': 0.896, 'finetune': 0.967}).

Classes: fire, glass, siren, alarm, scream_cry. Test split: ESC-50 fold 1, ASVP-ESD test speakers, CREMA-D test speakers; never used for training, model choice or thresholds.

Test clips: 1282. Positives per class: fire 8, glass 8, siren 8, alarm 8, scream_cry 354.

Kept out of training as possible sources of the sweep's glass clip: 3-203377-A-39.wav, 5-260433-A-39.wav.

## AUC per class (test): before = original AudioSet model, after = fine-tuned

| Condition | fire before / after | glass before / after | siren before / after | alarm before / after | scream_cry before / after |
|---|---|---|---|---|---|
| clean | 0.999 / **1.000** | 1.000 / **1.000** | 1.000 / **0.999** | 1.000 / **1.000** | 0.838 / **0.906** |
| -15 dB | 0.994 / **0.999** | 0.995 / **1.000** | 0.998 / **0.998** | 0.997 / **1.000** | 0.788 / **0.842** |
| -10 dB | 0.992 / **0.999** | 0.996 / **1.000** | 0.997 / **0.998** | 0.998 / **1.000** | 0.806 / **0.864** |
| -5 dB | 0.994 / **0.999** | 0.997 / **1.000** | 0.999 / **0.999** | 0.999 / **1.000** | 0.824 / **0.877** |
| +0 dB | 0.994 / **1.000** | 0.998 / **1.000** | 0.999 / **1.000** | 0.999 / **1.000** | 0.835 / **0.885** |
| +5 dB | 0.996 / **1.000** | 0.999 / **1.000** | 1.000 / **1.000** | 0.999 / **1.000** | 0.842 / **0.890** |

## Detection at the operating threshold, all conditions pooled

Before: live rule (AudioSet label score >= 0.2). After: per-class threshold chosen on validation (false-positive rate <= 2%).

| Class | Threshold after | Recall before | Recall after | False alarms before | False alarms after |
|---|---|---|---|---|---|
| fire | 0.29 | 29% | **100%** | 0% | **3%** |
| glass | 0.20 | 56% | **100%** | 0% | **0%** |
| siren | 0.21 | 94% | **100%** | 1% | **3%** |
| alarm | 0.20 | 98% | **100%** | 1% | **1%** |
| scream_cry | 0.77 | 42% | **37%** | 9% | **3%** |

## False alarms on test clips with no target sound (clean, any class firing)

| Source | Before | After |
|---|---|---|
| esc | 5% | 7% |
| asvp | 15% | 8% |
| speech | 4% | 1% |

## Sweep files (calm voice + sound): strongest window, before -> after

| File | fire | glass | siren | alarm | scream_cry |
|---|---|---|---|---|---|
| glass -15 dB vs voice | 0.00 -> **0.01** | 0.15 -> **0.98** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.05** |
| glass -10 dB vs voice | 0.00 -> **0.01** | 0.39 -> **1.00** | 0.00 -> **0.00** | 0.00 -> **0.01** | 0.00 -> **0.05** |
| glass -5 dB vs voice | 0.00 -> **0.01** | 0.60 -> **1.00** | 0.00 -> **0.00** | 0.00 -> **0.01** | 0.00 -> **0.05** |
| glass +0 dB vs voice | 0.00 -> **0.02** | 0.92 -> **1.00** | 0.00 -> **0.00** | 0.00 -> **0.02** | 0.00 -> **0.05** |
| glass +5 dB vs voice | 0.00 -> **0.07** | 0.97 -> **1.00** | 0.00 -> **0.00** | 0.00 -> **0.02** | 0.01 -> **0.05** |
| glass alone | 0.00 -> **0.10** | 0.99 -> **1.00** | 0.00 -> **0.00** | 0.00 -> **0.02** | 0.01 -> **0.06** |
| siren -15 dB vs voice | 0.00 -> **0.00** | 0.01 -> **0.01** | 0.46 -> **1.00** | 0.00 -> **0.00** | 0.04 -> **0.28** |
| siren -10 dB vs voice | 0.01 -> **0.00** | 0.01 -> **0.01** | 0.63 -> **1.00** | 0.00 -> **0.00** | 0.05 -> **0.37** |
| siren -5 dB vs voice | 0.01 -> **0.00** | 0.01 -> **0.01** | 0.57 -> **1.00** | 0.00 -> **0.00** | 0.12 -> **0.41** |
| siren +0 dB vs voice | 0.00 -> **0.00** | 0.01 -> **0.01** | 0.50 -> **1.00** | 0.01 -> **0.00** | 0.17 -> **0.39** |
| siren +5 dB vs voice | 0.00 -> **0.00** | 0.01 -> **0.01** | 0.36 -> **1.00** | 0.01 -> **0.00** | 0.10 -> **0.29** |
| siren alone | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.23 -> **0.96** | 0.01 -> **0.00** | 0.01 -> **0.09** |
| fire -15 dB vs voice | 0.02 -> **0.78** | 0.01 -> **0.03** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.05** |
| fire -10 dB vs voice | 0.04 -> **0.91** | 0.01 -> **0.05** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.04** |
| fire -5 dB vs voice | 0.06 -> **0.96** | 0.01 -> **0.04** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.04** |
| fire +0 dB vs voice | 0.09 -> **0.96** | 0.01 -> **0.01** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.04** |
| fire +5 dB vs voice | 0.12 -> **0.95** | 0.01 -> **0.01** | 0.00 -> **0.01** | 0.00 -> **0.00** | 0.00 -> **0.05** |
| fire alone | 0.20 -> **0.97** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.00** |
| calm voice alone | 0.00 -> **0.01** | 0.01 -> **0.02** | 0.00 -> **0.00** | 0.00 -> **0.00** | 0.00 -> **0.05** |

## Notes

- ESC-50 / ASVP-ESD / CREMA-D are public recordings, not emergency calls; the voice is mixed in digitally.
- 'Before' uses the live rule (onset 0.20 on any label of the group); its AUC uses the raw group score.
- alarm = ESC-50 clock_alarm (a household alarm), scream_cry = ASVP-ESD screams, cries and groans plus ESC-50 crying_baby.
- In the live system the fine-tuned score is ADDED as evidence (max with the original PANNs score); it never removes a detection.

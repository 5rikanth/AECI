# Learned distress score: leave-one-corpus-out

Features: PANNs Cnn14 embedding -> PCA(64) -> logistic regression. Threshold chosen on TRAINING negatives only.

| Test set | Clips (distress / none) | AUC | Target false alarm | Realised false alarm | Recall |
|---|---|---|---|---|---|
| cremad | 380 / 230 | 0.752 | 1% | 1.3% | 24.7% |
| cremad | 380 / 230 | 0.752 | 3% | 2.6% | 31.3% |
| cremad | 380 / 230 | 0.752 | 5% | 3.9% | 35.0% |
| ravdess | 400 / 336 | 0.846 | 1% | 33.9% | 84.0% |
| ravdess | 400 / 336 | 0.846 | 3% | 39.0% | 86.5% |
| ravdess | 400 / 336 | 0.846 | 5% | 50.6% | 91.0% |
| esc50(half 1) | 16 / 48 | 0.973 | 1% | 4.2% | 93.8% |
| esc50(half 1) | 16 / 48 | 0.973 | 3% | 8.3% | 93.8% |
| esc50(half 1) | 16 / 48 | 0.973 | 5% | 8.3% | 93.8% |

Compare with distress_agent.py (rules) on the same corpora: `python tools\evaluate_distress.py report`.
Acted speech and environmental sound only; not emergency-call audio.

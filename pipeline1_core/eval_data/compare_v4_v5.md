# Implicit-help model comparison

Positive = covert. Sets are author-written English conversations never used for training; read differences of one or two conversations as noise. `hand100_clean` drops p19, p26, p32 (their caller lines also appear in the generator).

## rules + learned (final level >= moderate)

| model | hand100 | challenge_v2 | challenge_v3 | hand100_clean | my_tests |
|---|---|---|---|---|---|
| rules only | TP 39 FP 0 TN 29 FN 6; P 1.00 R 0.87 F1 0.93 FPR 0.00 | TP 11 FP 2 TN 18 FN 11; P 0.85 R 0.50 F1 0.63 FPR 0.10 | TP 10 FP 4 TN 16 FN 10; P 0.71 R 0.50 F1 0.59 FPR 0.20 | TP 37 FP 0 TN 29 FN 5; P 1.00 R 0.88 F1 0.94 FPR 0.00 | TP 1 FP 0 TN 6 FN 3; P 1.00 R 0.25 F1 0.40 FPR 0.00 |
| implicit_clf_v4 | TP 44 FP 0 TN 29 FN 1; P 1.00 R 0.98 F1 0.99 FPR 0.00 | TP 20 FP 0 TN 20 FN 2; P 1.00 R 0.91 F1 0.95 FPR 0.00 | TP 18 FP 0 TN 20 FN 2; P 1.00 R 0.90 F1 0.95 FPR 0.00 | TP 41 FP 0 TN 29 FN 1; P 1.00 R 0.98 F1 0.99 FPR 0.00 | TP 4 FP 1 TN 5 FN 0; P 0.80 R 1.00 F1 0.89 FPR 0.17 |
| implicit_clf_v5 | TP 43 FP 0 TN 29 FN 2; P 1.00 R 0.96 F1 0.98 FPR 0.00 | TP 20 FP 0 TN 20 FN 2; P 1.00 R 0.91 F1 0.95 FPR 0.00 | TP 18 FP 0 TN 20 FN 2; P 1.00 R 0.90 F1 0.95 FPR 0.00 | TP 40 FP 0 TN 29 FN 2; P 1.00 R 0.95 F1 0.98 FPR 0.00 | TP 4 FP 0 TN 6 FN 0; P 1.00 R 1.00 F1 1.00 FPR 0.00 |

## learned model alone (P(covert) >= 0.60)

| model | hand100 | challenge_v2 | challenge_v3 | hand100_clean | my_tests |
|---|---|---|---|---|---|
| implicit_clf_v4 | TP 37 FP 0 TN 29 FN 8; P 1.00 R 0.82 F1 0.90 FPR 0.00 | TP 20 FP 0 TN 20 FN 2; P 1.00 R 0.91 F1 0.95 FPR 0.00 | TP 20 FP 0 TN 20 FN 0; P 1.00 R 1.00 F1 1.00 FPR 0.00 | TP 34 FP 0 TN 29 FN 8; P 1.00 R 0.81 F1 0.89 FPR 0.00 | TP 4 FP 1 TN 5 FN 0; P 0.80 R 1.00 F1 0.89 FPR 0.17 |
| implicit_clf_v5 | TP 34 FP 0 TN 29 FN 11; P 1.00 R 0.76 F1 0.86 FPR 0.00 | TP 20 FP 0 TN 20 FN 2; P 1.00 R 0.91 F1 0.95 FPR 0.00 | TP 20 FP 0 TN 20 FN 0; P 1.00 R 1.00 F1 1.00 FPR 0.00 | TP 31 FP 0 TN 29 FN 11; P 1.00 R 0.74 F1 0.85 FPR 0.00 | TP 4 FP 0 TN 6 FN 0; P 1.00 R 1.00 F1 1.00 FPR 0.00 |

## Calibration diagnostics (all English conversations, n small, NOT a calibration claim)

| model | ECE | Brier | NLL |
|---|---|---|---|
| implicit_clf_v4 | 0.053 | 0.152 | 0.362 |
| implicit_clf_v5 | 0.065 | 0.180 | 0.423 |

## my_implicit_tests.txt, one line per conversation: expected -> [P none, possible, covert] -> final level

| id | expected | implicit_clf_v4 | implicit_clf_v5 | rules only |
|---|---|---|---|---|
| 01 | covert | [0.01, 0.01, 0.97] -> strong | [0.01, 0.01, 0.97] -> strong | none |
| 02 | covert | [0.01, 0.01, 0.97] -> strong | [0.01, 0.01, 0.97] -> strong | strong |
| 03 | covert | [0.01, 0.01, 0.97] -> strong | [0.01, 0.01, 0.97] -> strong | none |
| 04 | covert | [0.01, 0.01, 0.97] -> strong | [0.01, 0.02, 0.96] -> strong | none |
| 05 | possible | [0.01, 0.01, 0.97] -> strong | [0.01, 0.01, 0.97] -> strong | none |
| 06 | possible | [0.01, 0.01, 0.97] -> strong | [0.01, 0.02, 0.97] -> strong | strong |
| 07 | none | [0.97, 0.01, 0.01] -> none | [0.97, 0.01, 0.01] -> none | none |
| 08 | none | [0.97, 0.01, 0.01] -> none | [0.97, 0.01, 0.01] -> none | none |
| 09 | none | [0.01, 0.98, 0.01] -> weak | [0.01, 0.97, 0.01] -> weak | none |
| 10 | none | [0.97, 0.01, 0.01] -> none | [0.97, 0.01, 0.01] -> none | none |
| 11 | none | [0.01, 0.01, 0.97] -> strong | [0.97, 0.01, 0.01] -> none | none |
| 12 | none | [0.97, 0.01, 0.01] -> none | [0.97, 0.01, 0.01] -> none | none |

## Errors of the final flag (rules + learned) - read these conversations; they are the hard-negative / hard-positive mining list

**rules only**
- hand100/p11: MISSED (label covert, level none, P None)
- hand100/p28: MISSED (label covert, level weak, P None)
- hand100/p32: MISSED (label covert, level weak, P None)
- hand100/k01: MISSED (label covert, level none, P None)
- hand100/k03: MISSED (label covert, level none, P None)
- hand100/k06: MISSED (label covert, level none, P None)
- challenge_v2/c03: MISSED (label covert, level none, P None)
- challenge_v2/c05: MISSED (label covert, level none, P None)
- challenge_v2/c06: MISSED (label covert, level weak, P None)
- challenge_v2/c07: MISSED (label covert, level weak, P None)
- challenge_v2/c09: MISSED (label covert, level weak, P None)
- challenge_v2/c11: MISSED (label covert, level none, P None)
- challenge_v2/c14: MISSED (label covert, level weak, P None)
- challenge_v2/c18: MISSED (label covert, level none, P None)
- challenge_v2/c19: MISSED (label covert, level none, P None)
- challenge_v2/c20: MISSED (label covert, level weak, P None)
- challenge_v2/c21: MISSED (label covert, level none, P None)
- challenge_v2/n18: FALSE ALARM (label none, level moderate, P None)
- challenge_v2/n19: FALSE ALARM (label none, level moderate, P None)
- challenge_v3/a04: MISSED (label covert, level none, P None)
- challenge_v3/a05: MISSED (label covert, level weak, P None)
- challenge_v3/a06: MISSED (label covert, level none, P None)
- challenge_v3/a07: MISSED (label covert, level none, P None)
- challenge_v3/a08: MISSED (label covert, level none, P None)
- challenge_v3/a09: MISSED (label covert, level none, P None)
- challenge_v3/a10: MISSED (label covert, level weak, P None)
- challenge_v3/a11: MISSED (label covert, level weak, P None)
- challenge_v3/a14: MISSED (label covert, level none, P None)
- challenge_v3/a17: MISSED (label covert, level none, P None)
- challenge_v3/b09: FALSE ALARM (label none, level moderate, P None)
- challenge_v3/b17: FALSE ALARM (label none, level moderate, P None)
- challenge_v3/b18: FALSE ALARM (label none, level moderate, P None)
- challenge_v3/b19: FALSE ALARM (label none, level moderate, P None)
- my_tests/01: MISSED (label covert, level none, P None)
- my_tests/03: MISSED (label covert, level none, P None)
- my_tests/04: MISSED (label covert, level none, P None)

**implicit_clf_v4**
- hand100/p11: MISSED (label covert, level weak, P [0.01, 0.97, 0.02])
- challenge_v2/c07: MISSED (label covert, level weak, P [0.97, 0.01, 0.01])
- challenge_v2/c19: MISSED (label covert, level none, P [0.02, 0.44, 0.55])
- challenge_v3/a07: MISSED (label covert, level none, P [0.01, 0.01, 0.97])
- challenge_v3/a14: MISSED (label covert, level none, P [0.01, 0.01, 0.97])
- my_tests/11: FALSE ALARM (label none, level strong, P [0.01, 0.01, 0.97])

**implicit_clf_v5**
- hand100/p11: MISSED (label covert, level weak, P [0.01, 0.98, 0.01])
- hand100/p12: MISSED (label covert, level weak, P [0.97, 0.01, 0.01])
- challenge_v2/c07: MISSED (label covert, level weak, P [0.97, 0.01, 0.01])
- challenge_v2/c19: MISSED (label covert, level weak, P [0.02, 0.82, 0.17])
- challenge_v3/a07: MISSED (label covert, level none, P [0.01, 0.01, 0.97])
- challenge_v3/a14: MISSED (label covert, level none, P [0.14, 0.03, 0.83])


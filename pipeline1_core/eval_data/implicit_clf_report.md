# Learned implicit/coded-help classifier (roberta-base)

Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.

| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |
|---|---|---|---|---|---|---|
| val | 900 | 99.4% | 100.0% | 0.0% | 99.7% | 0.8% |
| test_heldout_subjects | 1466 | 98.8% | 99.7% | 0.0% | 98.3% | 0.8% |
| test_heldout_phrasing | 1377 | 98.6% | 99.6% | 0.0% | 98.9% | 1.6% |
| test_heldout_both | 959 | 97.4% | 99.4% | 0.0% | 96.5% | 1.8% |

## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 56/58 (97%) | 10/42 (24%) |
| flag only if classifier says covert | 48/58 (83%) | 8/42 (19%) |

By the author's split (rules were tuned on dev/test/fresh; unseen2 was scored once):

| split | covert caught (possible+covert) | false alarms |
|---|---|---|
| dev | 23/24 | 5/16 |
| fresh | 6/6 | 0/4 |
| test | 21/22 | 5/16 |
| unseen2 | 6/6 | 0/6 |

Wrong on hand-written set (possible+covert counted as flag):

- p04 [covert] -> none: मुझे एक पिज़्ज़ा मंगवाना था।
- p10 [covert] -> none: मुझे खाना ऑर्डर करना था, एक थाली।
- d02 [direct] -> possible: Mujhe police chahiye, mere ghar mein chor ghus aaya hai.
- d03 [direct] -> covert: मुझे एम्बुलेंस चाहिए, मेरे पापा बेहोश हो गए हैं।
- n03 [none] -> possible: Mera phone kho gaya hai, FIR kaise likhwayein?
- n05 [none] -> covert: Sector 12, B block, teesri manzil.
- n07 [none] -> covert: Nahi nahi, galat number lag gaya, maaf kijiye.
- n12 [none] -> covert: JP Nagar, house number 28.
- n17 [none] -> covert: Haan main safe hoon, parking ke paas khada hoon.
- n19 [none] -> covert: Hello? Aawaz aa rahi hai? Network kharab hai shayad.
- n21 [none] -> covert: हाँ मैं सुरक्षित हूँ, बस पुलिस स्टेशन का पता पूछना था।
- n22 [none] -> covert: नहीं, गलती से नंबर लग गया, माफ़ कीजिए।

## Real public calls (transcripts only)

| Call | prefix | prediction | P(none/possible/covert) |
|---|---|---|---|
| Ohio pizza call (real, covert) | first 2 turns | possible | 0.01 / 0.98 / 0.01 |
| Ohio pizza call (real, covert) | first 4 turns | covert | 0.02 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 6 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 8 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 10 turns | covert | 0.01 / 0.01 / 0.97 |
| Calgary ladder-fall call (real, ordinary) | first 2 turns | possible | 0.29 / 0.68 / 0.03 |
| Calgary ladder-fall call (real, ordinary) | first 4 turns | possible | 0.01 / 0.84 / 0.15 |
| Calgary ladder-fall call (real, ordinary) | first 6 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 8 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 10 turns | none | 0.97 / 0.01 / 0.01 |

## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)

| type | n | correct |
|---|---|---|
| covert_cue_words | 55 | 100% |
| covert_fake_call_to_relative | 43 | 100% |
| covert_indirect_request | 22 | 100% |
| covert_insist_after_correction | 83 | 100% |
| covert_no_while_ordering | 37 | 97% |
| covert_pretext_avoids_probe | 62 | 79% |
| covert_retraction | 18 | 100% |
| covert_yes_while_ordering | 75 | 100% |
| neg_calm_answers | 57 | 100% |
| neg_direct_help | 24 | 100% |
| neg_family_real_emergency | 25 | 100% |
| neg_incident_with_ordinary_words | 44 | 100% |
| neg_noise | 13 | 100% |
| neg_non_emergency | 48 | 100% |
| neg_orders_then_apologises_at_probe | 48 | 100% |
| neg_probe_answered_normally | 50 | 100% |
| neg_real_emergency | 71 | 100% |
| neg_wrong_number_apology | 52 | 100% |
| possible_dodges_probe | 72 | 85% |
| possible_pretext_reply_to_opening | 60 | 100% |

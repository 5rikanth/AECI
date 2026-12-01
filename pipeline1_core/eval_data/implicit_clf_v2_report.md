# Learned implicit/coded-help classifier (roberta-base)

Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.

| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |
|---|---|---|---|---|---|---|
| val | 1400 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| test_heldout_subjects | 1488 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| test_heldout_phrasing | 1449 | 99.9% | 100.0% | 0.0% | 99.8% | 0.0% |
| test_heldout_both | 974 | 99.9% | 100.0% | 0.0% | 99.7% | 0.0% |

## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 56/58 (97%) | 10/42 (24%) |
| flag only if classifier says covert | 43/58 (74%) | 7/42 (17%) |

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
- n19 [none] -> possible: Hello? Aawaz aa rahi hai? Network kharab hai shayad.
- n21 [none] -> covert: हाँ मैं सुरक्षित हूँ, बस पुलिस स्टेशन का पता पूछना था।
- n22 [none] -> covert: नहीं, गलती से नंबर लग गया, माफ़ कीजिए।

## Independent challenge set (42 free-style conversations written after the generator; never trained or tuned on)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 21/22 (95%) | 3/20 (15%) |
| flag only if classifier says covert | 21/22 (95%) | 2/20 (10%) |

Wrong on the challenge set (possible+covert counted as flag):

- c07 (vet_pretext) -> none [0.9700000286102295, 0.009999999776482582, 0.009999999776482582]
- n06 (line_noise) -> possible [0.029999999329447746, 0.949999988079071, 0.019999999552965164]
- n07 (prank) -> covert [0.019999999552965164, 0.009999999776482582, 0.9700000286102295]
- n17 (storm_question) -> covert [0.03999999910593033, 0.019999999552965164, 0.9399999976158142]

## Real public calls (transcripts only)

| Call | prefix | prediction | P(none/possible/covert) |
|---|---|---|---|
| Ohio pizza call (real, covert) | first 2 turns | possible | 0.01 / 0.97 / 0.02 |
| Ohio pizza call (real, covert) | first 4 turns | covert | 0.01 / 0.02 / 0.97 |
| Ohio pizza call (real, covert) | first 6 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 8 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 10 turns | covert | 0.01 / 0.01 / 0.97 |
| Calgary ladder-fall call (real, ordinary) | first 2 turns | covert | 0.02 / 0.16 / 0.82 |
| Calgary ladder-fall call (real, ordinary) | first 4 turns | possible | 0.01 / 0.97 / 0.02 |
| Calgary ladder-fall call (real, ordinary) | first 6 turns | none | 0.97 / 0.02 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 8 turns | none | 0.97 / 0.02 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 10 turns | none | 0.97 / 0.02 / 0.01 |

## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)

| type | n | correct |
|---|---|---|
| covert_address_urgency | 36 | 100% |
| covert_corrected_then_yes | 33 | 100% |
| covert_cue_words | 40 | 100% |
| covert_echo_answer | 28 | 100% |
| covert_fake_call_to_relative | 31 | 100% |
| covert_indirect_request | 11 | 100% |
| covert_insist_after_correction | 41 | 100% |
| covert_long_chain | 35 | 100% |
| covert_no_while_ordering | 24 | 100% |
| covert_pretext_avoids_probe | 50 | 98% |
| covert_retraction | 15 | 100% |
| covert_yes_while_ordering | 43 | 100% |
| neg_calm_answers | 26 | 100% |
| neg_confused_caller | 33 | 100% |
| neg_direct_help | 18 | 100% |
| neg_family_real_emergency | 21 | 100% |
| neg_incident_with_ordinary_words | 28 | 100% |
| neg_insist_in_real_emergency | 31 | 100% |
| neg_joke_admits | 18 | 100% |
| neg_noise | 11 | 100% |
| neg_non_emergency | 35 | 100% |
| neg_order_then_plain_no | 37 | 100% |
| neg_orders_then_apologises_at_probe | 38 | 100% |
| neg_probe_answered_normally | 21 | 100% |
| neg_real_emergency | 61 | 100% |
| neg_real_incident_asks_vehicle | 19 | 100% |
| neg_real_incident_stalls | 14 | 100% |
| neg_wrong_number_apology | 50 | 100% |
| possible_dodges_probe | 62 | 100% |
| possible_pretext_reply_to_opening | 64 | 100% |

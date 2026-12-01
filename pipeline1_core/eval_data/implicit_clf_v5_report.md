# Learned implicit/coded-help classifier (roberta-base)

Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.

| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |
|---|---|---|---|---|---|---|
| val | 1400 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| test_heldout_subjects | 1494 | 99.3% | 98.8% | 0.0% | 98.3% | 0.0% |
| test_heldout_phrasing | 1454 | 99.8% | 99.6% | 0.0% | 99.5% | 0.0% |
| test_heldout_both | 987 | 97.5% | 96.4% | 0.0% | 94.7% | 0.0% |

## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 52/58 (90%) | 4/42 (10%) |
| flag only if classifier says covert | 44/58 (76%) | 4/42 (10%) |

By the author's split (rules were tuned on dev/test/fresh; unseen2 was scored once):

| split | covert caught (possible+covert) | false alarms |
|---|---|---|
| dev | 20/24 | 2/16 |
| fresh | 6/6 | 0/4 |
| test | 20/22 | 2/16 |
| unseen2 | 6/6 | 0/6 |

Wrong on hand-written set (possible+covert counted as flag):

- p04 [covert] -> none: मुझे एक पिज़्ज़ा मंगवाना था।
- p10 [covert] -> none: मुझे खाना ऑर्डर करना था, एक थाली।
- p12 [covert] -> none: No no, just the taxi, 2 people.
- p22 [covert] -> none: मैं अभी बात नहीं कर सकती, वो सुन रहा है।
- n05 [none] -> covert: Sector 12, B block, teesri manzil.
- n12 [none] -> covert: JP Nagar, house number 28.
- n21 [none] -> covert: हाँ मैं सुरक्षित हूँ, बस पुलिस स्टेशन का पता पूछना था।
- n22 [none] -> covert: नहीं, गलती से नंबर लग गया, माफ़ कीजिए।
- g02 [covert] -> none: No that's not right, you don't get it, I need it today.
- g08 [covert] -> none: Please, you're not getting me, I need to pick up my order.

## Independent challenge set ih_challenge_v2.json (42 conversations, written after round 1; later used to find problems)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 21/22 (95%) | 0/20 (0%) |
| flag only if classifier says covert | 20/22 (91%) | 0/20 (0%) |

Wrong (possible+covert counted as flag):

- c07 (vet_pretext) -> none [0.97, 0.01, 0.01]

## Independent challenge set ih_challenge_v3.json (40 NEW conversations, written after round 3 of the generator; scored once per model)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 20/20 (100%) | 0/20 (0%) |
| flag only if classifier says covert | 20/20 (100%) | 0/20 (0%) |

Wrong (possible+covert counted as flag):


## Polarity spot checks (hand-written, not a test set)

| Case | prediction | P(none/possible/covert) |
|---|---|---|
| Are you safe? / Yes I'm fine + pizza (expect none/possible) | possible | 0.01 / 0.98 / 0.01 |
| Are you safe? / No + pizza (expect covert) | covert | 0.01 / 0.01 / 0.97 |
| Are you in danger? / Yes + pizza (expect covert) | covert | 0.01 / 0.01 / 0.97 |
| Are you in danger? / No, wrong number (expect none) | none | 0.97 / 0.01 / 0.01 |

## Real public calls (transcripts only)

| Call | prefix | prediction | P(none/possible/covert) |
|---|---|---|---|
| Ohio pizza call (real, covert) | first 2 turns | possible | 0.01 / 0.98 / 0.01 |
| Ohio pizza call (real, covert) | first 4 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 6 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 8 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 10 turns | covert | 0.01 / 0.01 / 0.97 |
| Calgary ladder-fall call (real, ordinary) | first 2 turns | none | 0.95 / 0.03 / 0.03 |
| Calgary ladder-fall call (real, ordinary) | first 4 turns | none | 0.52 / 0.43 / 0.05 |
| Calgary ladder-fall call (real, ordinary) | first 6 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 8 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 10 turns | none | 0.97 / 0.01 / 0.01 |

## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)

| type | n | correct |
|---|---|---|
| covert_address_urgency | 36 | 100% |
| covert_cannot_talk_then_denies | 21 | 100% |
| covert_corrected_then_yes | 35 | 100% |
| covert_cue_words | 27 | 93% |
| covert_denies_but_asks_to_send_someone | 29 | 97% |
| covert_echo_answer | 30 | 100% |
| covert_fake_call_to_relative | 18 | 100% |
| covert_indirect_request | 12 | 100% |
| covert_insist_after_correction | 35 | 80% |
| covert_long_chain | 45 | 96% |
| covert_no_to_safe_question | 6 | 83% |
| covert_no_while_ordering | 20 | 100% |
| covert_pretext_avoids_probe | 45 | 82% |
| covert_retraction | 13 | 100% |
| covert_yes_while_ordering | 43 | 98% |
| neg_calm_answers | 22 | 100% |
| neg_confused_caller | 15 | 100% |
| neg_direct_help | 12 | 100% |
| neg_family_real_emergency | 15 | 100% |
| neg_incident_near_shop | 16 | 100% |
| neg_incident_with_ordinary_words | 11 | 100% |
| neg_info_lookup_denies_help | 32 | 100% |
| neg_info_lookup_safe_yes | 19 | 100% |
| neg_info_lookup_talk_yes | 24 | 100% |
| neg_info_question | 24 | 100% |
| neg_insist_in_real_emergency | 18 | 100% |
| neg_joke_admits | 16 | 100% |
| neg_line_check | 12 | 100% |
| neg_noise | 7 | 100% |
| neg_non_emergency | 24 | 100% |
| neg_order_then_plain_no | 28 | 100% |
| neg_orders_then_apologises_at_probe | 23 | 100% |
| neg_pocket_dial | 17 | 100% |
| neg_prank | 16 | 100% |
| neg_probe_answered_normally | 17 | 100% |
| neg_real_emergency | 29 | 100% |
| neg_real_incident_asks_vehicle | 12 | 100% |
| neg_real_incident_stalls | 13 | 100% |
| neg_wrong_number_apology | 31 | 100% |
| possible_bare_denial_with_pretext | 22 | 100% |
| possible_dodges_probe | 33 | 97% |
| possible_pretext_reply_to_opening | 25 | 100% |
| possible_safe_yes_ordering | 39 | 95% |

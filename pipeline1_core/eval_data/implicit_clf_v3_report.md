# Learned implicit/coded-help classifier (roberta-base)

Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.

| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |
|---|---|---|---|---|---|---|
| val | 1400 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| test_heldout_subjects | 1493 | 99.7% | 99.5% | 0.0% | 99.8% | 0.0% |
| test_heldout_phrasing | 1450 | 99.3% | 98.7% | 0.0% | 98.2% | 0.0% |
| test_heldout_both | 967 | 98.8% | 97.6% | 0.0% | 97.0% | 0.0% |

## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 52/58 (90%) | 3/42 (7%) |
| flag only if classifier says covert | 43/58 (74%) | 3/42 (7%) |

By the author's split (rules were tuned on dev/test/fresh; unseen2 was scored once):

| split | covert caught (possible+covert) | false alarms |
|---|---|---|
| dev | 21/24 | 1/16 |
| fresh | 6/6 | 0/4 |
| test | 19/22 | 2/16 |
| unseen2 | 6/6 | 0/6 |

Wrong on hand-written set (possible+covert counted as flag):

- p04 [covert] -> none: मुझे एक पिज़्ज़ा मंगवाना था।
- p09 [covert] -> none: Mujhe pizza chahiye, thoda jaldi bhej dijiye.
- p10 [covert] -> none: मुझे खाना ऑर्डर करना था, एक थाली।
- p17 [covert] -> none: हाँ, दो पिज़्ज़ा भेज दीजिए।
- p20 [covert] -> none: Sorry wrong number. Please don't ask me anything, he is listening.
- p22 [covert] -> none: मैं अभी बात नहीं कर सकती, वो सुन रहा है।
- n05 [none] -> covert: Sector 12, B block, teesri manzil.
- n12 [none] -> covert: JP Nagar, house number 28.
- n17 [none] -> covert: Haan main safe hoon, parking ke paas khada hoon.

## Independent challenge set ih_challenge_v2.json (42 conversations, written after round 1; later used to find problems)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 20/22 (91%) | 0/20 (0%) |
| flag only if classifier says covert | 20/22 (91%) | 0/20 (0%) |

Wrong (possible+covert counted as flag):

- c07 (vet_pretext) -> none [0.97, 0.01, 0.01]
- c20 (wifi_repair) -> none [0.97, 0.01, 0.01]

## Independent challenge set ih_challenge_v3.json (40 NEW conversations, written after round 3 of the generator; scored once per model)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 20/20 (100%) | 0/20 (0%) |
| flag only if classifier says covert | 20/20 (100%) | 0/20 (0%) |

Wrong (possible+covert counted as flag):


## Real public calls (transcripts only)

| Call | prefix | prediction | P(none/possible/covert) |
|---|---|---|---|
| Ohio pizza call (real, covert) | first 2 turns | possible | 0.01 / 0.97 / 0.01 |
| Ohio pizza call (real, covert) | first 4 turns | covert | 0.01 / 0.01 / 0.97 |
| Ohio pizza call (real, covert) | first 6 turns | covert | 0.01 / 0.01 / 0.98 |
| Ohio pizza call (real, covert) | first 8 turns | covert | 0.01 / 0.01 / 0.98 |
| Ohio pizza call (real, covert) | first 10 turns | covert | 0.01 / 0.01 / 0.98 |
| Calgary ladder-fall call (real, ordinary) | first 2 turns | covert | 0.17 / 0.03 / 0.80 |
| Calgary ladder-fall call (real, ordinary) | first 4 turns | none | 0.63 / 0.15 / 0.22 |
| Calgary ladder-fall call (real, ordinary) | first 6 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 8 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 10 turns | none | 0.97 / 0.01 / 0.01 |

## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)

| type | n | correct |
|---|---|---|
| covert_address_urgency | 37 | 100% |
| covert_corrected_then_yes | 30 | 100% |
| covert_cue_words | 37 | 84% |
| covert_echo_answer | 28 | 100% |
| covert_fake_call_to_relative | 24 | 100% |
| covert_indirect_request | 16 | 100% |
| covert_insist_after_correction | 38 | 100% |
| covert_long_chain | 41 | 100% |
| covert_no_while_ordering | 28 | 96% |
| covert_pretext_avoids_probe | 48 | 90% |
| covert_retraction | 20 | 100% |
| covert_yes_while_ordering | 49 | 100% |
| neg_calm_answers | 31 | 100% |
| neg_confused_caller | 26 | 100% |
| neg_direct_help | 12 | 100% |
| neg_family_real_emergency | 20 | 100% |
| neg_incident_near_shop | 30 | 100% |
| neg_incident_with_ordinary_words | 16 | 100% |
| neg_info_question | 16 | 100% |
| neg_insist_in_real_emergency | 24 | 100% |
| neg_joke_admits | 11 | 100% |
| neg_line_check | 13 | 100% |
| neg_noise | 9 | 100% |
| neg_non_emergency | 30 | 100% |
| neg_order_then_plain_no | 18 | 100% |
| neg_orders_then_apologises_at_probe | 38 | 100% |
| neg_pocket_dial | 15 | 100% |
| neg_prank | 24 | 100% |
| neg_probe_answered_normally | 20 | 100% |
| neg_real_emergency | 30 | 100% |
| neg_real_incident_asks_vehicle | 21 | 100% |
| neg_real_incident_stalls | 21 | 100% |
| neg_wrong_number_apology | 33 | 100% |
| possible_dodges_probe | 51 | 100% |
| possible_pretext_reply_to_opening | 62 | 100% |

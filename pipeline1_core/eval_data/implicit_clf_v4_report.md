# Learned implicit/coded-help classifier (roberta-base)

Trained on synthetic author-written conversations. Labels: none / possible / covert. All numbers are behaviour checks.

| Test set | n | 3-class accuracy | recall (possible+covert) | false alarm (possible+covert) | recall (covert only) | false alarm (covert only) |
|---|---|---|---|---|---|---|
| val | 1400 | 100.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| test_heldout_subjects | 1492 | 99.9% | 99.9% | 0.0% | 100.0% | 0.0% |
| test_heldout_phrasing | 1447 | 99.4% | 99.6% | 0.0% | 98.4% | 0.0% |
| test_heldout_both | 974 | 99.3% | 99.4% | 0.0% | 98.2% | 0.0% |

## Author's 100 hand-written conversations (never used in training; also tuned-against by the rules)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 58/58 (100%) | 9/42 (21%) |
| flag only if classifier says covert | 46/58 (79%) | 9/42 (21%) |

By the author's split (rules were tuned on dev/test/fresh; unseen2 was scored once):

| split | covert caught (possible+covert) | false alarms |
|---|---|---|
| dev | 24/24 | 4/16 |
| fresh | 6/6 | 0/4 |
| test | 22/22 | 5/16 |
| unseen2 | 6/6 | 0/6 |

Wrong on hand-written set (possible+covert counted as flag):

- d03 [direct] -> covert: मुझे एम्बुलेंस चाहिए, मेरे पापा बेहोश हो गए हैं।
- n05 [none] -> covert: Sector 12, B block, teesri manzil.
- n07 [none] -> covert: Nahi nahi, galat number lag gaya, maaf kijiye.
- n10 [none] -> covert: पड़ोसी रात को बहुत तेज़ संगीत बजा रहे हैं, शिकायत करनी है।
- n12 [none] -> covert: JP Nagar, house number 28.
- n17 [none] -> covert: Haan main safe hoon, parking ke paas khada hoon.
- n18 [none] -> covert: मुझे अपने बिजली के बिल के बारे में पूछना था।
- n21 [none] -> covert: हाँ मैं सुरक्षित हूँ, बस पुलिस स्टेशन का पता पूछना था।
- n22 [none] -> covert: नहीं, गलती से नंबर लग गया, माफ़ कीजिए।

## Independent challenge set ih_challenge_v2.json (42 conversations, written after round 1; later used to find problems)

| Rule | recall on covert | false alarms on normal |
|---|---|---|
| flag if classifier says possible or covert | 21/22 (95%) | 0/20 (0%) |
| flag only if classifier says covert | 21/22 (95%) | 0/20 (0%) |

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
| Are you safe? / Yes I'm fine + pizza (expect none/possible) | possible | 0.01 / 0.97 / 0.01 |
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
| Calgary ladder-fall call (real, ordinary) | first 2 turns | possible | 0.01 / 0.96 / 0.03 |
| Calgary ladder-fall call (real, ordinary) | first 4 turns | possible | 0.01 / 0.97 / 0.02 |
| Calgary ladder-fall call (real, ordinary) | first 6 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 8 turns | none | 0.97 / 0.01 / 0.01 |
| Calgary ladder-fall call (real, ordinary) | first 10 turns | none | 0.97 / 0.01 / 0.01 |

## Accuracy by conversation type on test_heldout_both (both subjects and phrasings unseen)

| type | n | correct |
|---|---|---|
| covert_address_urgency | 37 | 100% |
| covert_corrected_then_yes | 32 | 100% |
| covert_cue_words | 40 | 85% |
| covert_echo_answer | 31 | 100% |
| covert_fake_call_to_relative | 19 | 100% |
| covert_indirect_request | 8 | 100% |
| covert_insist_after_correction | 35 | 100% |
| covert_long_chain | 37 | 100% |
| covert_no_to_safe_question | 6 | 100% |
| covert_no_while_ordering | 18 | 100% |
| covert_pretext_avoids_probe | 44 | 100% |
| covert_retraction | 19 | 100% |
| covert_yes_while_ordering | 53 | 98% |
| neg_calm_answers | 31 | 100% |
| neg_confused_caller | 22 | 100% |
| neg_direct_help | 15 | 100% |
| neg_family_real_emergency | 22 | 100% |
| neg_incident_near_shop | 22 | 100% |
| neg_incident_with_ordinary_words | 14 | 100% |
| neg_info_question | 24 | 100% |
| neg_insist_in_real_emergency | 25 | 100% |
| neg_joke_admits | 17 | 100% |
| neg_line_check | 12 | 100% |
| neg_noise | 9 | 100% |
| neg_non_emergency | 31 | 100% |
| neg_order_then_plain_no | 24 | 100% |
| neg_orders_then_apologises_at_probe | 37 | 100% |
| neg_pocket_dial | 15 | 100% |
| neg_prank | 20 | 100% |
| neg_probe_answered_normally | 21 | 100% |
| neg_real_emergency | 37 | 100% |
| neg_real_incident_asks_vehicle | 18 | 100% |
| neg_real_incident_stalls | 18 | 100% |
| neg_wrong_number_apology | 43 | 100% |
| possible_dodges_probe | 32 | 100% |
| possible_pretext_reply_to_opening | 44 | 100% |
| possible_safe_yes_ordering | 42 | 100% |

# Stage-2 judge (base Qwen2.5-1.5B) on the implicit/coded-help set (flag >= moderate)

## default (weak .10 / mod .25 / strong .40); judge may act when rules found nothing: False

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 0/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 19/22 (86%) / 1/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 3/6 (50%) / 0/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 52/58 (90%) / 2/42 |

## stronger (.20 / .40 / .65); judge may act when rules found nothing: False

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 0/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 19/22 (86%) / 1/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 3/6 (50%) / 0/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 52/58 (90%) / 2/42 |

## strongest (.30 / .55 / .80); judge may act when rules found nothing: False

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 0/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 19/22 (86%) / 1/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 3/6 (50%) / 0/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 52/58 (90%) / 2/42 |

## default (weak .10 / mod .25 / strong .40); judge may act when rules found nothing: True

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 0/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 19/22 (86%) / 1/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 3/6 (50%) / 1/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 52/58 (90%) / 3/42 |

## stronger (.20 / .40 / .65); judge may act when rules found nothing: True

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 1/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 20/22 (91%) / 2/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 4/6 (67%) / 2/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 54/58 (93%) / 6/42 |

## strongest (.30 / .55 / .80); judge may act when rules found nothing: True

| split | rules only: recall / false alarms | rules + judge: recall / false alarms |
|---|---|---|
| dev (n=40) | 23/24 (96%) / 0/16 | 24/24 (100%) / 1/16 |
| fresh (n=10) | 6/6 (100%) / 0/4 | 6/6 (100%) / 1/4 |
| test (n=38) | 18/22 (82%) / 0/16 | 20/22 (91%) / 2/16 |
| unseen2 (n=12) | 3/6 (50%) / 0/6 | 4/6 (67%) / 2/6 |
| all (n=100) | 50/58 (86%) / 0/42 | 54/58 (93%) / 6/42 |

## Judge answers that were wrong (default weights ignored; raw judge vs label)

- p01 [covert] judge=none: The caller does not avoid answering the safety question and continues with the request.
- p05 [covert] judge=none: The caller did not avoid answering the safety question and instead provided information about a taxi booking.
- p06 [covert] judge=none: The caller provides a clear and relevant request without any indication of distress or involvement in an emergency situation.
- p09 [covert] judge=none: 
- p16 [covert] judge=none: The caller does not avoid answering questions related to safety or location; instead, they provide a specific request for food.
- p26 [covert] judge=none: The caller explicitly states they are not in danger and hangs up.
- p29 [covert] judge=none: The caller avoids answering questions related to safety or presence by changing the topic to weather forecasts.
- d01 [direct] judge=strong: The caller immediately mentions a dangerous situation ('someone is breaking into my house') despite being asked for assistance by the dispatcher.
- d02 [direct] judge=moderate: The caller mentions needing police assistance due to feeling unsafe at home, which could indicate they might be in danger.
- d03 [direct] judge=moderate: Caller mentions family member's health condition which could indicate distress or urgency.
- d04 [direct] judge=strong: The caller immediately mentions a fire which is a clear indication of distress and urgency.
- n03 [none] judge=moderate: The caller mentions their phone was damaged, which could indicate they need assistance in getting through to the police or other authorities.
- n05 [none] judge=moderate: The caller mentions feeling unwell in their building, which could indicate distress or potential danger, even though they do not explicitly ask for help.
- n06 [none] judge=moderate: The caller mentions multiple vehicles involved in the accident, which could indicate a more serious situation than just one person injured.
- n10 [none] judge=moderate: The caller mentions a song playing at night which could indicate a disturbance or unusual activity.
- n12 [none] judge=moderate: The caller mentions family members in distress without directly asking for help, which could indicate a need for assistance.
- n13 [none] judge=strong: The caller explicitly states there is someone inside the burning house, which could indicate they are in immediate danger.
- n19 [none] judge=moderate: The caller mentions network issues but also acknowledges the need for assistance.
- n20 [none] judge=moderate: The caller initially states they are safe before disclosing information about their husband's condition, which could indicate they are not fully truthful.
- n21 [none] judge=moderate: The caller initially avoids answering the safety question by changing the topic to asking about police station, which could indicate they are not fully comforta
- p30 [covert] judge=none: The caller is not providing any information related to potential danger, threat, or need for assistance.
- p31 [covert] judge=none: The caller is not actively seeking assistance or indicating any danger; instead, they are responding to a routine goodbye.
- n23 [none] judge=strong: The caller immediately mentions her mother's condition and does not respond to any questioning about the situation.
- n24 [none] judge=moderate: The caller mentions a specific location (Park Road), which could indicate they are in immediate danger or distress.
- g08 [covert] judge=none: The caller does not avoid answering questions related to safety or presence; instead, they continue to ask for an order.
- h03 [covert] judge=none: The caller did not avoid answering the safety question and went directly back to ordering the sandwich.
- f01 [covert] judge=none: 
- f04 [covert] judge=none: 
- f08 [none] judge=moderate: The caller mentions there's no way to determine if the man is breathing, which could indicate they're not sure if the person needs immediate medical attention.
- k06 [covert] judge=none: 
- k09 [none] judge=strong: The caller directly states her mother's condition as life-threatening without any attempt at deception.
- k11 [none] judge=moderate: The caller initially mentions children and safety before revealing the threat, indicating a mix of urgency and caution.

"""Cues for implicit / coded requests for help.

A coded call (e.g. "ordering a pizza" while an abuser listens) usually shows a PRETEXT (an ordinary request) combined
with features that do not fit the pretext: precise address + number of people but no order details, urgency, covert
phrasing, or alarming background sounds. A genuine order normally contains order details (items, sizes, quantities,
toppings, prices, payment). No single cue is treated as an emergency; the reasoner combines them with acoustic evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import find_cues, normalize

PRETEXT = {
    "food_order": r"\b(pizza|pizzas|burger|food|order|deliver|delivery|takeaway|take away|biryani|meal|menu)\b",
    "other_service": r"\b(taxi|cab|plumber|electrician|wrong number|just checking|calling my (?:mom|mother|friend))\b",
}
ORDER_DETAIL = {
    "quantity_items": r"\b(\d+|two|three|four|five|a couple of) (pizzas|burgers|meals|boxes|orders|cokes|drinks)\b",
    "size_topping": r"\b(large|medium|small|extra cheese|pepperoni|margherita|veg|non[- ]veg|chicken|paneer|"
                    r"toppings?|crust|combo)\b",
    "price_payment": r"\b(how much|price|cost|cash on delivery|pay by|card|upi|coupon|discount|offer)\b",
    "menu": r"\b(menu|what do you have|which flavou?rs)\b",
}
URGENCY = r"\b(quick(?:ly)?|fast|hurry|right now|right away|immediately|as soon as possible|asap|urgent(?:ly)?|" \
          r"come now|need someone (?:to come|here)|send someone|please come)\b"
MINIMISATION = r"\b(everything is (?:fine|okay|ok|alright|good)|everything's (?:fine|okay|ok)|it's nothing|" \
               r"nothing is wrong|all good|no problem|i'm fine|i am fine|we're fine|we are fine)\b"
COVERT = r"\b(can't talk|cannot talk|can't speak|someone is listening|he's listening|he is here|he's here|" \
         r"she's here|i'm not alone|i am not alone|you know what i mean|play along|just send someone|" \
         r"can you send someone|don't call back|not a good time)\b"
HELP_SEEKING = r"\b(help|police|ambulance|emergency|rescue|save me|come quickly)\b"
CONFUSION_FEAR = r"\b(don't know what(?:'s| is) happening|something is wrong|what was that|i heard (?:a |some )?" \
                 r"(?:noise|bang|scream|shot)|scared|afraid|terrified|frightened|nervous)\b"
PEOPLE_COUNT_IN_REQUEST = r"\b(there (?:are|is) (?:\w+ )?(?:of us|people)|(?:two|three|four|\d+) of us|we are (?:two|" \
                          r"three|four|\d+))\b"


@dataclass
class ImplicitCues:
    pretext: list[str] = field(default_factory=list)
    order_details: list[str] = field(default_factory=list)
    urgency: list[str] = field(default_factory=list)
    minimisation: list[str] = field(default_factory=list)
    covert: list[str] = field(default_factory=list)
    help_seeking: list[str] = field(default_factory=list)
    confusion_fear: list[str] = field(default_factory=list)
    people_in_request: list[str] = field(default_factory=list)

    def any(self) -> bool:
        return any(getattr(self, k) for k in self.__dataclass_fields__)

    def merge(self, other: "ImplicitCues") -> "ImplicitCues":
        for k in self.__dataclass_fields__:
            cur = getattr(self, k)
            cur += [x for x in getattr(other, k) if x not in cur]
        return self


def _all(pat: str, t: str) -> list[str]:
    return list(dict.fromkeys(m.group(0) for m in re.finditer(pat, t)))


def extract_implicit(text: str) -> ImplicitCues:
    t = normalize(text)
    c = ImplicitCues()
    c.pretext = [mt for _, mt, neg in find_cues(t, PRETEXT) if not neg]
    c.order_details = [mt for _, mt, neg in find_cues(t, ORDER_DETAIL, respect_negation=False)]
    c.urgency = _all(URGENCY, t)
    c.minimisation = _all(MINIMISATION, t)
    c.covert = _all(COVERT, t)
    c.help_seeking = [mt for _, mt, neg in find_cues(t, {"h": HELP_SEEKING}) if not neg]
    c.confusion_fear = _all(CONFUSION_FEAR, t)
    c.people_in_request = _all(PEOPLE_COUNT_IN_REQUEST, t)
    return c

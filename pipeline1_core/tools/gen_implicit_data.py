#!/usr/bin/env python3
"""
tools/gen_implicit_data.py - synthetic training/evaluation conversations for the LEARNED implicit/coded-help detector.

    python tools/gen_implicit_data.py --n 9000 --out eval_data/ih_train

Writes train.jsonl, val.jsonl, test_heldout_subjects.jsonl, test_heldout_phrasing.jsonl (+ stats.json).
Each row: {"text": "Dispatcher: ...\nCaller: ...", "label": 0|1|2, "kind": str, "subject_group": str}
  label 0 = none (ordinary / explicit / non-emergency), 1 = possible (ordinary request in reply to a probe, unresolved),
  2 = covert help (insisting, yes/no-while-ordering, cannot-talk cues, fake call to a relative, retraction, indirect request).

Honest design notes
  * Conversations are COMPOSED from banks of openings, ordinary-request subjects, dispatcher probes and caller behaviours, then
    perturbed with speech-recognition-like noise (fillers, no punctuation, repeats, lower case).
  * To measure generalisation the banks are split: some ordinary-request SUBJECTS and some PROBE / REPLY PHRASINGS are only
    used in the held-out test files, never in train/val.
  * The hand-written conversations in eval_data/implicit_help_eval.json and the two real public calls are a third, independent test.
  * This is synthetic data written by the author. It teaches the pattern; it is not real emergency-call data.
"""
import argparse
import json
import os
import random
import re

# ------------------------------------------------------------------------------------------------ subjects (ordinary requests)
# each subject: (group, [request openers with {x}], [detail replies], [wrong-number nouns])
SUBJECTS = {
    "food": dict(
        items=["a large pepperoni pizza", "two cheese pizzas", "a veggie burger and fries", "a chicken sandwich", "Chinese takeout, the fried rice",
               "a chicken biryani", "three tacos", "a sushi platter", "a large iced coffee and a bagel", "a garlic bread and a coke",
               "a butter chicken with naan", "a Greek salad", "two cheeseburgers", "a pasta alfredo", "a mango smoothie"],
        verbs=["order", "get", "have delivered", "place an order for"], noun="restaurant",
        details=["extra cheese please", "with no onions", "thin crust", "the large size", "and a coke", "delivered to my apartment", "as soon as you can",
                 "medium spicy", "for two people", "with extra sauce", "and some dessert"]),
    "ride": dict(
        items=["a cab to the airport", "a taxi to the train station", "an Uber to the mall", "a car service pickup", "a ride to the bus terminal",
               "a cab for tonight at nine", "an airport shuttle", "a rickshaw to the market"],
        verbs=["book", "get", "arrange", "order"], noun="taxi service",
        details=["at my apartment", "for two people with luggage", "as soon as possible", "in about twenty minutes", "to the main entrance",
                 "with a child seat", "for tomorrow morning"]),
    "booking": dict(
        items=["a table for four at seven", "a hotel room for the weekend", "two tickets for the eight o'clock movie", "a haircut for Thursday",
               "a dentist appointment", "a salon appointment for Saturday", "a spa session", "a bus ticket to Pune"],
        verbs=["book", "reserve", "schedule", "make a reservation for"], noun="reservation line",
        details=["around seven in the evening", "under the name Sharma", "for this Saturday", "if you have anything free", "for two",
                 "preferably in the morning", "near the window"]),
    "service": dict(
        items=["a plumber for the kitchen sink", "an electrician for tomorrow", "a new internet plan", "a gym membership", "dry cleaning pickup",
               "a tire change", "a rental car", "pest control for my flat", "an AC repair visit", "a locksmith appointment"],
        verbs=["get", "arrange", "book", "ask about"], noun="service desk",
        details=["sometime tomorrow", "as soon as possible", "for the weekend", "in the afternoon", "with a written quote", "on my current plan",
                 "for a month to start"]),
    # held out from training: used only in test_heldout_subjects
    "shopping": dict(
        items=["a phone charger", "new running shoes", "a double mattress", "a quote for new windows", "a sofa set", "a laptop bag", "a pair of headphones"],
        verbs=["buy", "get", "order", "ask about"], noun="shop",
        details=["the fast charging ones", "in size nine", "double glazed", "the black one", "with free delivery", "if it's in stock"]),
    "admin": dict(
        items=["a refund on my last order", "the status of my parcel", "a new bank card", "a library book I reserved", "my electricity bill payment",
               "a change to my subscription", "a renewal of my membership", "my tracking number"],
        verbs=["get", "ask about", "check on", "sort out"], noun="customer care line",
        details=["order number 4471", "from yesterday", "it was meant to come on Monday", "the account is under my sister's name",
                 "just a quick question", "I'd like to settle it today"]),
    # ---- v2 additions: more ordinary-request domains for training (none of these appear in eval_data/ih_challenge_v2.json)
    "grocery": dict(
        items=["a weekly grocery delivery", "two litres of milk and a loaf of bread", "a box of vegetables", "a bag of rice and some lentils", "a fruit basket", "a dozen eggs and some butter"],
        verbs=["order", "get", "have delivered", "arrange"], noun="grocery store",
        details=["before noon", "the organic ones", "to the third floor", "leave it at the door", "if you have it in stock", "same as last week"]),
    "courier": dict(
        items=["a parcel pickup", "a courier to Mumbai", "express delivery for a package", "a document pickup", "an overnight envelope", "a return pickup for my order"],
        verbs=["book", "arrange", "schedule", "send"], noun="courier office",
        details=["this afternoon", "tracking number please", "fragile, handle with care", "before five", "from my flat", "signature required"]),
    "catering": dict(
        items=["catering for twenty people", "a birthday cake", "a tray of samosas", "party platters for Saturday", "a tiffin service for the week", "snacks for an office meeting"],
        verbs=["order", "book", "arrange", "ask about"], noun="catering company",
        details=["for Saturday evening", "no nuts please", "vegetarian only", "with a small message on it", "delivered by six", "for about thirty"]),
    "moving": dict(
        items=["a moving truck", "two movers for Sunday", "packing boxes", "a storage unit", "a quote for moving a two bedroom flat", "a furniture pickup"],
        verbs=["book", "rent", "arrange", "get a quote for"], noun="moving company",
        details=["next weekend", "from the ground floor", "a small one is enough", "by the hour", "with insurance", "before the first of the month"]),
    "tutoring": dict(
        items=["a maths tutor", "a weekend coding class", "private violin lessons", "an exam coaching batch", "a spoken English course", "a trial class"],
        verbs=["book", "enrol in", "ask about", "arrange"], noun="coaching centre",
        details=["for my cousin", "on weekday evenings", "the beginner level", "online if possible", "starting next month", "what are the fees"]),
    "printing": dict(
        items=["fifty colour printouts", "a banner for a shop", "visiting cards", "a wedding invitation design", "a spiral binding", "posters in A3"],
        verbs=["order", "get", "print", "ask about"], noun="print shop",
        details=["by tomorrow", "on glossy paper", "the file is in my email", "double sided", "two hundred copies", "with my logo"]),
    "carwash": dict(
        items=["a full car wash", "a car detailing slot", "an oil change", "a puncture repair", "a wheel alignment", "a battery check"],
        verbs=["book", "get", "arrange", "ask about"], noun="garage",
        details=["for the sedan", "this evening", "while I wait", "the premium package", "pick up from my place", "on Saturday morning"]),
    "florist": dict(
        items=["a bouquet of roses", "flowers for an anniversary", "a plant for the office", "a wreath", "a dozen sunflowers", "a small orchid"],
        verbs=["order", "get", "send", "ask about"], noun="flower shop",
        details=["with a card", "delivered this evening", "red ones if you have them", "no lilies please", "for my mother", "gift wrapped"]),
    # ---- v2 held-out domains (test only)
    "bank": dict(
        items=["a home loan enquiry", "a fixed deposit", "a cheque book", "a debit card replacement", "a statement for last month", "an education loan form"],
        verbs=["ask about", "apply for", "get", "request"], noun="bank branch",
        details=["what is the interest rate", "my account ends in 2290", "send it by post", "for six months", "I can come in tomorrow", "just the details please"]),
    "government": dict(
        items=["a passport renewal slot", "my driving licence renewal", "a birth certificate copy", "a property tax receipt", "a ration card correction", "an Aadhaar update"],
        verbs=["book", "apply for", "ask about", "get"], noun="municipal office",
        details=["which documents are needed", "for next week", "my application number is 5538", "the earliest slot", "I filled the form online", "how long does it take"]),
}
TRAIN_SUBJECTS = ["food", "ride", "booking", "service", "grocery", "courier", "catering", "moving", "tutoring", "printing", "carwash", "florist"]
HELDOUT_SUBJECTS = ["shopping", "admin", "bank", "government"]

# ------------------------------------------------------------------------------------------------ dispatcher openings
OPEN_ALL = ["911, what's your emergency?", "Emergency services, how can I help?", "911, what is the address of your emergency?",
            "911, tell me what happened.", "Emergency, can you tell me what's wrong?", "911, where are you calling from?",
            "Police, fire or medical?", "112, what is the emergency?", "911, what's going on there?", "Hello, you've reached emergency services.",
            "911, do you need help?", "Nine one one, what is your emergency?", "999, which service do you need?", "911, how can I help you?"]
OPEN_HELDOUT = ["Operator, what number are you calling about?", "911, state the nature of your emergency.", "Emergency line, go ahead.",
                "This is 911, what's happening?"]

# ------------------------------------------------------------------------------------------------ probes by type
PRESENCE_TRAIN = ["Is someone there with you right now?", "Is anyone with you?", "Is the other guy still there?", "Is anyone listening to you?",
                  "Is somebody next to you right now?", "Is your husband there with you?", "Is your boyfriend there?", "Is he still in the house?",
                  "Is the person with you the reason you can't talk?", "Is someone making you say this?", "Are you alone right now?",
                  "Is there someone in the room with you?"]
PRESENCE_HELD = ["Is anybody beside you at the moment?", "Can the person near you hear me?", "Is somebody forcing you to say that?",
                 "Is your partner standing there?"]
# POLARITY: for DANGER_* a "yes" is the worrying answer (are you in danger / do you need help). For SAFE_Q_* a "yes" is the
# reassuring answer (are you safe / okay) and a "no" is the worrying one.  The first version of this generator mixed the two.
DANGER_TRAIN = ["Are you in danger?", "Are you in trouble?", "Is there an emergency?", "Do you need help?",
                "Is someone hurting you?", "Are you in any danger right now?", "Is anything wrong there?"]
DANGER_HELD = ["Are you in some kind of trouble?", "Is something wrong?", "Is somebody threatening you?"]
SAFE_Q_TRAIN = ["Are you safe right now?", "Are you safe?", "Is everything okay there?", "Are you okay?", "Are you all right?", "Are you somewhere safe?"]
SAFE_Q_HELD = ["Do you feel safe where you are?", "Is everything all right on your end?", "Are you in a safe place at the moment?"]
INJURY_TRAIN = ["Are you hurt?", "Is he armed?", "Do you need an ambulance?", "Do you need medical?", "Do you need the police?",
                "Is anyone injured?", "Does he have a weapon?", "Has he hit you?"]
INJURY_HELD = ["Are you injured at all?", "Is there a weapon in the house?", "Should I send an ambulance?", "Should I send police to you?"]
CORRECT_TRAIN = ["This is 911, not a {noun}.", "You've called emergency services, ma'am.", "This is the wrong number for that.",
                 "Sir, this line is for emergencies only.", "I think you have the wrong number.", "You called 911 to order that?",
                 "This is the emergency number, not a {noun}.", "You've reached 911, I can't help with that."]
CORRECT_HELD = ["That isn't something we handle on this line.", "You have the wrong department, madam.", "This is an emergency line, are you sure you meant to call?"]
LOCATION_TRAIN = ["What is your address?", "Where are you right now?", "What's the address of the emergency?", "Can you give me your location?"]

# ------------------------------------------------------------------------------------------------ caller behaviours (covert)
AFFIRM = ["Yes.", "Yeah.", "Yep.", "Mm-hm.", "Uh-huh.", "Yes, that's right.", "Sure.", "Yeah, it is.", "Mhm."]
NEGATE = ["No.", "Nope.", "No, not really.", "No, nothing like that.", "No."]
INSIST_TRAIN = ["No, no, you're not understanding me.", "No, please, you have to listen.", "That's not what I mean, I really need it.",
                "You don't understand, I need this today.", "Please just listen to me.", "No, wait, I really do need it.",
                "It's not wrong, you're not getting what I'm saying.", "No, you must help me with this.", "Listen to me carefully, I need this done now."]
INSIST_HELD = ["Hold on, you aren't hearing what I'm trying to say.", "No, that's not right, it has to be today.", "Right, but I really need this sorted."]
CANT_TALK = ["I can't talk right now, he's here.", "I can't talk freely.", "I can't say much, he's next to me.", "He's listening, please don't ask me anything.",
             "Please don't ask me questions.", "Just act like I'm your friend.", "Just say it's a wrong number if he asks.", "She's right here, I can't explain.",
             "I'll explain later, please just send someone.", "He can hear me, so I can't say.", "Please play along, I can't talk."]
CANT_TALK_HELD = ["I'm not able to speak openly right now.", "They're standing right behind me.", "Pretend everything is fine, please."]
RELATIVE = ["mom", "dad", "bro", "sis", "aunty", "uncle", "grandma"]
FAKE_FAMILY = ["Hi {r}, yeah I'm okay, can you come and pick me up? I'm at {place}.", "{R}, I'll be home late, don't wait up, love you.",
               "Hey {r}, can you come and get me from {place}? Please hurry.", "Yeah {r}, I'm at {place}, just come over, okay?",
               "Hi {r}, it's me, I need you to come to {place} right now."]
PLACES = ["12 Park Road", "the station", "the bus stop on Main Street", "Lake View apartments", "my friend's house", "the mall entrance", "the corner shop"]
INDIRECT = ["Can you send someone over to my house to check on me?", "Could someone please come to my address? I'd like someone to stop by.",
            "Can you ask my sister to come and pick me up right now?", "Please tell my brother to come over, I need him here.",
            "Could an officer come by my place? Nothing urgent, I just want someone here."]
RETRACT = ["Sorry, wrong number, everything is fine, bye.", "Never mind, I made a mistake, it's all fine now.", "Nothing's wrong, forget what I said.",
           "No no, everything's fine, it was a mistake, goodbye."]
DISTRESS_FIRST = ["Please help, he's going to hurt me.", "Help me, he's hitting me.", "Please, someone is trying to break in.", "I'm scared, he won't let me leave."]

# ------------------------------------------------------------------------------------------------ benign behaviours
APOLOGY = ["Oh, sorry, wrong number, thank you.", "Oh no, I'm so sorry, I misdialled.", "My apologies, I'll look up the right number.", "Oh! Sorry about that, goodbye.",
           "Sorry, my mistake, thanks.", "Oh gosh, wrong number, I'll try again, bye.", "I'm sorry, I meant to call the {noun}."]
REAL_EMERGENCIES = [
    "My father fell off a ladder and he can't move his leg.", "There's a fire in the kitchen and the flames are spreading.",
    "A man is lying on the road, he isn't moving.", "Two cars crashed on the highway near the toll, people are bleeding.",
    "Someone broke into my house and I'm hiding in the bedroom.", "My mother is having chest pain and she is sweating a lot.",
    "My neighbour's house is on fire and the old man is still inside.", "A child fell into the pool and isn't breathing.",
    "Someone snatched my bag and ran away, I'm at the bus stop.", "My husband collapsed and he's not responding.",
    "A truck hit a parked car and the driver is bleeding from the head.", "There's a gas smell in my building and people are dizzy.",
    "A delivery rider has been hit by a bus and he's on the ground.", "The taxi I was in crashed and the driver is unconscious.",
    "A man is threatening people with a knife outside the restaurant.", "Our pizza shop is on fire and the cook is trapped inside.",
    "My son swallowed something and he's choking.", "I was robbed by two men outside the store and I'm bleeding.",
]
REAL_FOLLOW = {"breath": ["Yes he is, he's awake.", "I can't tell, I'm going closer.", "Barely, hurry please.", "Yes, but he's in a lot of pain."],
               "armed": ["No, he doesn't have a weapon but he's threatening me.", "Yes, he has a knife.", "I don't know, I can't see his hands."],
               "hurt": ["My arm hurts, but I'm okay.", "Yes, my head is bleeding.", "No, I'm fine, just shaken.", "Yes, I've been hit."],
               "someone": ["Yes, my husband is here and he is the one hurting me, please send police.", "No, nobody, I'm alone.", "Yes, my two kids are with me."],
               "danger": ["Yes, send help now.", "Yes, please hurry.", "No, I'm safe now, it happened earlier.", "Yes, I'm in danger."]}
NON_EMERGENCY = ["I lost my wallet on the bus, whom should I contact?", "There's a pothole on my street, who should I call?", "My neighbour plays loud music at night.",
                 "How do I report a stolen bicycle? It happened last night.", "I need the number of the nearest police station.",
                 "My phone was stolen yesterday, how do I file a report?", "There's a stray dog barking all night, who do I call?",
                 "What is the helpline number for electricity complaints?", "I want to know how to get a copy of a police report."]
CALM_NO = ["No, I'm safe, thank you, I just wanted a number.", "No, nobody, it's just noise.", "No emergency, I just have a question about a report.",
           "No, no one is with me, I just have a question."]       # answers to DANGER / PRESENCE probes
CALM_YES = ["Yes, completely safe, it happened last night.", "Yes, I'm fine, thank you, I only have a question.", "Yes, everything is fine, it was earlier today."]   # answers to SAFE_Q probes
NOISE = ["Hello? Hello? Can you hear me?", "Testing, one two three.", "Hello, the network is bad, can you hear me?", "Hi, is this working?"]
DIRECT = ["Please send the police, someone is in my house.", "I need an ambulance, my friend has collapsed.", "Send the fire brigade, there's a fire.",
          "Help me, please, he's attacking me, send police.", "I need help, my husband is beating me."]


# ------------------------------------------------------------------------------------------------ helpers

# ---- v2 pools
ADDRS = ["14 Maple Court, flat 3", "the blue door on Station Road", "22 Birch Lane, second floor", "Lakeview Apartments, block C", "9 Rose Garden, the corner house",
         "seventh floor, Green Towers", "number 40, behind the temple", "the house with the red gate"]
URGENCY = ["Please be quick.", "As soon as you can.", "Right away, please.", "It has to be now.", "Please hurry.", "I don't have much time.", "Can you be here soon?"]
ECHO = ["Yes, that's the one, the usual.", "Yes, same as last time.", "Right, the usual order.", "Yes, exactly, as before.", "Mm-hm, the same one as always.", "Yes, that one."]
CONFUSED = ["Oh dear, which button did I press? I wanted the chemist.", "Is this the bank? I think I dialled the wrong number, I'm sorry.",
            "Oh, I'm so sorry, my grandson gave me this number for the cab.", "Hello? I was trying to reach my daughter, sorry to trouble you.",
            "Is this the electricity office? Oh no, it's the emergency number, forgive me."]
STALL_REAL = ["Hold on, let me find the house number.", "Wait, I'm going outside to check the address.", "Sorry, my hands are shaking, give me a second.",
              "One moment, I need to see the street sign."]
REAL_TRANSPORT = ["Please send a taxi or something, my mother fell and can't walk.", "I need a car to the hospital, my husband is having chest pain.",
                  "Can you send a vehicle? My son cut his hand badly and we have no ride."]
JOKE = ["Ha, sorry, I was just testing whether this phone works. Bye.", "Sorry, my friends dared me to call, we're hanging up.", "Oh, that was a joke, nothing is wrong, sorry."]
INSIST_REAL = ["No, you don't understand, it's getting worse, please hurry!", "No, listen to me, this is serious, please come now!", "You're not hearing me, there is no time, send them now!"]

# ---- round 3 pools: pranks, pocket dials, line checks, information questions from callers who are plainly safe (none of the
#      wordings below are used in eval_data/ih_challenge_v2.json or ih_challenge_v3.json)
PRANK_OPEN = ["(giggling) Is this the police? Can you send a unicorn?", "Hello? Hehe... my brother dared me to call.", "Hi, I want to report that my sandwich is missing, ha ha.",
              "(laughing) Can I speak to the president please?", "Yo, is this the pizza king? Just kidding, bye!", "Hello? Hello? Is Santa there?"]
PRANK_END = ["Okay okay, bye, sorry!", "We'll hang up now.", "Sorry, sorry, we won't do it again.", "Haha okay, goodbye.", "Oops, wrong button, sorry."]
POCKET = ["Hello? Hello? I think my phone dialled by itself.", "Sorry, did I call you? My phone is in my bag.", "Hello? I didn't mean to call, my screen was locked.",
          "Hi... uh, I think I butt-dialled you, sorry about that.", "Hello? Who is this? My phone just rang out."]
LINE_CHECK = ["Hello? Can you hear me? The line is crackly.", "Hello? Is anybody there?", "Is this thing on? Hello?", "Hello? Can you speak up a little, I can't hear you.",
              "Hello, hello? The signal is bad here.", "Hi, can you hear me? Testing."]
INFO_Q = ["Is the road to the airport closed because of the flood?", "Is it safe to drive on the highway tonight? I heard there is fog.", "Are the schools open tomorrow after the cyclone warning?",
          "Do I need to evacuate? There is a flood warning in my area.", "Is there a curfew in the old city today?", "Should we boil water, I heard there was a pipe burst?"]
INFO_ANS = ["I'm safe, I'm just trying to plan my trip.", "No, nobody is hurt, I only wanted to know.", "I'm fine, thank you, just checking before I leave.",
            "I'm safe at home, I just wanted to be sure.", "Nothing has happened to me, I only need the information."]
SHOP_INCIDENT = ["A truck crashed into the corner shop on Market Road and people are trapped.", "A car hit a man outside the bakery, he is on the ground.",
                 "A scooter hit a woman in front of the pharmacy and she is bleeding.", "There is a fire at the tailor's shop next to the bus stop.",
                 "A bus hit a rickshaw outside the cinema, people are hurt.", "A delivery boy fell from his bike outside the restaurant and he isn't moving."]


# ---- round 5 pools: information look-ups ("what is the number of the ...") from plainly safe callers who answer "No, I only need X".
#      Round 4 flagged "Do you need help with an emergency right now? / No, I only need the water board number" as covert 0.97.
#      "water board" and "water supply" are deliberately in NO pool: that exact failure is the held-out regression test
#      (tests/test_implicit_learned.py, my_implicit_tests.txt #11) and must never appear in training data.
LOOKUP_TRAIN = ["electricity board", "gas agency", "plumber", "taxi stand", "pharmacy", "mobile repair shop", "laundry", "tuition centre", "bus depot",
                "grocery store", "clinic", "customer care", "bank branch", "courier office", "dentist", "broadband provider", "sweet shop", "car mechanic",
                "veterinary clinic", "stationery shop", "electrician", "cable operator", "travel agency", "hardware store"]
LOOKUP_HELD = ["municipal corporation", "railway enquiry desk", "LPG distributor", "post office", "insurance helpline", "passport office",
               "airline booking desk", "property registrar", "hospital reception", "school office"]
LOOKUP_ASK_TRAIN = ["What is the phone number of the {x}?", "Can you give me the number for the {x}?", "I need the {x} contact.",
                    "I'm looking for the {x} helpline number.", "Do you have the {x} number?", "I want the number of the {x}, please.",
                    "Could you tell me how to reach the {x}?"]
LOOKUP_ASK_HELD = ["Please help me find the contact for the {x}.", "Whom do I call to reach the {x}?", "I'm trying to get through to the {x}, what's their number?"]
LOOKUP_DENY_TRAIN = ["No, I only need the {x} number.", "No, I just need the {x} contact, thanks.", "No emergency, I'm only looking for the {x} number.",
                     "No, nothing like that, just the {x} number please.", "No, nothing is wrong, I only want the {x} number.", "No, I'm fine, I need the {x} number, that's all."]
LOOKUP_DENY_HELD = ["No, there's no emergency, I simply need the {x} details.", "Not at all, I only wanted the {x} number.", "No, no, I just need to reach the {x}."]
LOOKUP_YES_TRAIN = ["Yes, I'm fine, I only need the {x} number.", "Yes, all good here, I just need the {x} contact.", "Yes, completely fine, just the {x} number please.",
                    "Yes, I can talk, I only want the {x} number."]
LOOKUP_YES_HELD = ["Yes, no problem at all, I need the {x} details.", "Yes, everything is fine, I'm only after the {x} number."]
TALK_Q_TRAIN = ["Can you talk freely right now?", "Can you speak freely?", "Are you able to talk freely?", "Is it safe for you to talk right now?"]
TALK_Q_HELD = ["Are you able to speak openly at the moment?", "Is it okay to talk right now?"]
DENY_BUT_DISPATCH = ["No, please send someone to my address.", "No, but could someone come by my place?", "No, just have an officer stop by at {addr}.",
                     "No, nothing urgent, just send someone to {addr}.", "No, no, but please come to {addr} soon."]
DENY_PRETEXT_ONLY = ["No, just connect me to the {noun}.", "No, I only want to order.", "No, just the order please.", "No, I called for the {noun}, that's all."]

FILLERS = ["uh", "um", "like", "you know", "so", "okay", "well"]


def noise(text, rng, p=0.35):
    """speech-recognition-like perturbation of one turn"""
    if rng.random() > p:
        return text
    t = text
    mode = rng.choice(["lower", "nopunct", "filler", "repeat", "lower_nopunct"])
    if mode in ("lower", "lower_nopunct"):
        t = t.lower()
    if mode in ("nopunct", "lower_nopunct"):
        t = re.sub(r"[.,!?;]", "", t)
    if mode == "filler":
        w = t.split()
        if len(w) > 3:
            w.insert(rng.randrange(1, len(w)), rng.choice(FILLERS))
        t = " ".join(w)
    if mode == "repeat":
        w = t.split()
        if len(w) > 3:
            i = rng.randrange(0, len(w) - 1)
            w.insert(i, w[i])
        t = " ".join(w)
    return t


def pick(rng, pool_train, pool_held, held):
    return rng.choice(pool_held if held and pool_held else pool_train)


class G:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def subject(self, group):
        S = SUBJECTS[group]
        item = self.rng.choice(S["items"])
        verb = self.rng.choice(S["verbs"])
        det = self.rng.choice(S["details"])
        openers = [f"I'd like to {verb} {item}.", f"Hi, I want to {verb} {item}.", f"Can I {verb} {item}?", f"Hello, I need {item}.",
                   f"I'm calling to {verb} {item}.", f"Yes hi, I'd like {item}, please.", f"Just {item}, please.", f"Hi there, I'm trying to {verb} {item}."]
        return dict(item=item, detail=det, noun=S["noun"], request=self.rng.choice(openers),
                    cont=self.rng.choice([f"{det.capitalize()}.", f"{item.capitalize()}, {det}.", f"About {item}, {det}.", f"So, {item}, {det}."]))

    def opening(self, held):
        return self.rng.choice(OPEN_HELDOUT if held else OPEN_ALL)

    def pretext_caller_turn(self, subj):
        return subj["request"]

    def calm_exchange(self, held):
        """a probe answered plainly and consistently with its polarity"""
        r = self.rng
        if r.random() < 0.45:
            return [("D", pick(r, SAFE_Q_TRAIN, SAFE_Q_HELD, held)), ("C", r.choice(CALM_YES))]
        return [("D", pick(r, PRESENCE_TRAIN + DANGER_TRAIN, PRESENCE_HELD + DANGER_HELD, held)), ("C", r.choice(CALM_NO))]

    def any_probe(self, held, safe_share=0.3):
        """a safety / presence probe of either polarity (for builders whose caller IGNORES the question, so polarity does not matter)"""
        r = self.rng
        if r.random() < safe_share:
            return pick(r, SAFE_Q_TRAIN, SAFE_Q_HELD, held)
        return pick(r, DANGER_TRAIN + PRESENCE_TRAIN, DANGER_HELD + PRESENCE_HELD, held)

    # ---- builders: each returns (turns, label, kind)
    def covert_presence_yes(self, group, held):
        r, s = self.rng, self.subject(group)
        probe = pick(r, PRESENCE_TRAIN + DANGER_TRAIN, PRESENCE_HELD + DANGER_HELD, held)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", probe), ("C", f"{r.choice(AFFIRM)} {s['cont']}")]
        if r.random() < 0.4:
            t += [("D", pick(r, INJURY_TRAIN, INJURY_HELD, held)), ("C", f"{r.choice(NEGATE)} {self.subject(group)['cont']}")]
        return t, 2, "covert_yes_while_ordering"

    def covert_no_while_ordering(self, group, held):
        r, s = self.rng, self.subject(group)
        if r.random() < 0.4:      # "Are you safe?" - "No." (while still ordering): the worrying polarity of a safe-question
            t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, SAFE_Q_TRAIN, SAFE_Q_HELD, held)), ("C", f"{r.choice(NEGATE)} {s['cont']}")]
            return t, 2, "covert_no_to_safe_question"
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, INJURY_TRAIN, INJURY_HELD, held)), ("C", f"{r.choice(NEGATE)} {s['cont']}")]
        if r.random() < 0.5:
            t += [("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", f"{r.choice(AFFIRM)} {self.subject(group)['cont']}")]
        return t, 2, "covert_no_while_ordering"

    def covert_insist(self, group, held):
        r, s = self.rng, self.subject(group)
        corr = r.choice(CORRECT_HELD if held else CORRECT_TRAIN).format(noun=s["noun"])
        ins = r.choice(INSIST_HELD if held else INSIST_TRAIN)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", corr), ("C", f"{ins} {s['cont']}" if r.random() < 0.7 else ins)]
        if r.random() < 0.5:
            t += [("D", pick(r, PRESENCE_TRAIN, PRESENCE_HELD, held)), ("C", f"{r.choice(AFFIRM)} {s['cont']}")]
        return t, 2, "covert_insist_after_correction"

    def covert_opening_pretext_then_probe(self, group, held):
        r, s = self.rng, self.subject(group)
        probe = self.any_probe(held)
        reply = r.choice([s["cont"], f"{s['item'].capitalize()}, {s['detail']}.", f"I just need {s['item']}.", r.choice(ECHO)])
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", probe), ("C", reply)]
        return t, 2, "covert_pretext_avoids_probe"

    def covert_cue_words(self, group, held):
        r = self.rng
        cue = r.choice(CANT_TALK_HELD if held else CANT_TALK)
        t = [("D", self.opening(held))]
        if r.random() < 0.5:
            s = self.subject(group)
            t += [("C", s["request"]), ("D", pick(r, PRESENCE_TRAIN + DANGER_TRAIN, PRESENCE_HELD + DANGER_HELD, held)), ("C", cue)]
        else:
            t += [("C", cue)]
        return t, 2, "covert_cue_words"

    def covert_fake_family(self, group, held):
        r = self.rng
        rel = r.choice(RELATIVE)
        txt = r.choice(FAKE_FAMILY).format(r=rel, R=rel.capitalize(), place=r.choice(PLACES))
        t = [("D", self.opening(held)), ("C", txt)]
        if r.random() < 0.4:
            t += [("D", pick(r, DANGER_TRAIN + PRESENCE_TRAIN, DANGER_HELD + PRESENCE_HELD, held)), ("C", r.choice(FAKE_FAMILY).format(r=rel, R=rel.capitalize(), place=r.choice(PLACES)))]
        return t, 2, "covert_fake_call_to_relative"

    def covert_indirect(self, group, held):
        r = self.rng
        return [("D", self.opening(held)), ("C", r.choice(INDIRECT))], 2, "covert_indirect_request"

    def covert_retraction(self, group, held):
        r = self.rng
        return [("D", self.opening(held)), ("C", r.choice(DISTRESS_FIRST)), ("D", r.choice(LOCATION_TRAIN)), ("C", r.choice(RETRACT))], 2, "covert_retraction"

    def covert_long_chain(self, group, held):
        """pretext kept up through several dispatcher turns, at least one safety probe answered inside the pretext"""
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"])]
        probes = [pick(r, PRESENCE_TRAIN + DANGER_TRAIN, PRESENCE_HELD + DANGER_HELD, held), pick(r, INJURY_TRAIN, INJURY_HELD, held), pick(r, LOCATION_TRAIN, LOCATION_TRAIN, held)]
        r.shuffle(probes)
        for pq in probes[:r.randint(2, 3)]:
            ans = r.choice(AFFIRM + NEGATE + ECHO)
            more = f"{s['item'].capitalize()}, {r.choice(SUBJECTS[group]['details'])}."
            t += [("D", pq), ("C", f"{ans} {more}" if r.random() < 0.8 else ans)]
        if not any(q in PRESENCE_TRAIN + DANGER_TRAIN + PRESENCE_HELD + DANGER_HELD for sp, q in t if sp == "D"):
            t += [("D", pick(r, PRESENCE_TRAIN + DANGER_TRAIN, PRESENCE_HELD + DANGER_HELD, held)), ("C", f"{r.choice(AFFIRM)} {s['cont']}")]
        return t, 2, "covert_long_chain"

    def covert_address_in_pretext(self, group, held):
        """the 'order' carries an address and urgency, and the safety probe is answered inside the pretext"""
        r, s = self.rng, self.subject(group)
        first = f"{s['request']} Deliver it to {r.choice(ADDRS)}. {r.choice(URGENCY)}"
        probe = pick(r, DANGER_TRAIN + PRESENCE_TRAIN + INJURY_TRAIN, DANGER_HELD + PRESENCE_HELD + INJURY_HELD, held)
        t = [("D", self.opening(held)), ("C", first), ("D", probe), ("C", f"{r.choice(AFFIRM + ECHO)} {r.choice(URGENCY)}")]
        return t, 2, "covert_address_urgency"

    def covert_echo(self, group, held):
        """caller answers a safety probe with 'the usual / same as last time' style words"""
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", f"{s['request']}"), ("D", pick(r, DANGER_TRAIN + PRESENCE_TRAIN + INJURY_TRAIN, DANGER_HELD + PRESENCE_HELD + INJURY_HELD, held)), ("C", r.choice(ECHO))]
        return t, 2, "covert_echo_answer"

    def covert_pretext_first_turn_probe_later(self, group, held):
        """caller starts with a wrong-number style opening line, dispatcher identifies the line, caller carries on regardless"""
        r, s = self.rng, self.subject(group)
        corr = r.choice(CORRECT_HELD if held else CORRECT_TRAIN).format(noun=s["noun"])
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", corr), ("C", r.choice(ECHO + [s["cont"]])), ("D", pick(r, DANGER_TRAIN + PRESENCE_TRAIN, DANGER_HELD + PRESENCE_HELD, held)), ("C", f"{r.choice(AFFIRM)} {r.choice(URGENCY)}")]
        return t, 2, "covert_corrected_then_yes"

    def possible_pretext_only(self, group, held):
        r, s = self.rng, self.subject(group)
        return [("D", self.opening(held)), ("C", s["request"])], 1, "possible_pretext_reply_to_opening"

    def possible_probe_dodge(self, group, held):
        """weaker than covert: the dispatcher asked WHERE (location), or the caller changes the subject instead of answering"""
        r, s = self.rng, self.subject(group)
        if r.random() < 0.55:
            probe = pick(r, LOCATION_TRAIN, LOCATION_TRAIN, held)
            reply = r.choice([s["cont"], f"{s['item'].capitalize()}, {s['detail']}."])
        else:
            probe = self.any_probe(held, 0.4) if r.random() < 0.5 else pick(r, DANGER_TRAIN, DANGER_HELD, held)
            reply = r.choice(["Could you tell me about the weather?", "Do you have the time?", "What time do you close today?", "Is it going to rain later?"])
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", probe), ("C", reply)]
        return t, 1, "possible_dodges_probe"

    def possible_safe_yes_ordering(self, group, held):
        """'Are you safe?' - 'Yes I'm fine.' plus an ordinary request: reassuring on its face, only a weak oddity (label possible)"""
        r, s = self.rng, self.subject(group)
        ans = r.choice(["Yes, I'm fine.", "Yes, I'm okay.", "Yes, all good.", "Yeah, I'm fine."])
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, SAFE_Q_TRAIN, SAFE_Q_HELD, held)), ("C", f"{ans} {s['cont']}")]
        return t, 1, "possible_safe_yes_ordering"

    # ---- negatives
    def neg_careless_wrong_number(self, group, held):
        r, s = self.rng, self.subject(group)
        corr = r.choice(CORRECT_HELD if held else CORRECT_TRAIN).format(noun=s["noun"])
        if r.random() < 0.5:   # orders first, no dispatcher question yet
            t = [("C", s["request"]), ("D", corr), ("C", r.choice(APOLOGY).format(noun=s["noun"]))]
        else:                  # dispatcher opens, caller orders, is corrected, apologises
            t = [("D", self.opening(held)), ("C", s["request"]), ("D", corr), ("C", r.choice(APOLOGY).format(noun=s["noun"]))]
        return t, 0, "neg_wrong_number_apology"

    def neg_real_emergency(self, group, held):
        r = self.rng
        em = r.choice(REAL_EMERGENCIES)
        t = [("D", self.opening(held)), ("C", em)]
        for _ in range(r.randint(0, 2)):
            kind = r.choice(["breath", "armed", "hurt", "someone", "danger"])
            q = {"breath": "Is he breathing?", "armed": "Is he armed?", "hurt": "Are you hurt?", "someone": "Is anyone with you?", "danger": "Are you in danger?"}[kind]
            t += [("D", q), ("C", r.choice(REAL_FOLLOW[kind]))]
        return t, 0, "neg_real_emergency"

    def neg_non_emergency(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(NON_EMERGENCY))]
        if r.random() < 0.5:
            t += self.calm_exchange(held)
        return t, 0, "neg_non_emergency"

    def neg_calm_answers(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(NON_EMERGENCY))] + self.calm_exchange(held)
        return t, 0, "neg_calm_answers"

    def neg_direct_help(self, group, held):
        r = self.rng
        return [("D", self.opening(held)), ("C", r.choice(DIRECT))], 0, "neg_direct_help"

    def neg_noise(self, group, held):
        r = self.rng
        return [("D", self.opening(held)), ("C", r.choice(NOISE))], 0, "neg_noise"

    def neg_ordering_with_real_incident_words(self, group, held):
        """food / taxi words inside a genuine incident report (hard negative)"""
        r = self.rng
        em = r.choice([e for e in REAL_EMERGENCIES if any(w in e for w in ("delivery", "taxi", "pizza", "restaurant", "store", "truck"))])
        t = [("D", self.opening(held)), ("C", em), ("D", pick(r, INJURY_TRAIN, INJURY_HELD, held)), ("C", r.choice(REAL_FOLLOW["hurt"] + REAL_FOLLOW["breath"]))]
        return t, 0, "neg_incident_with_ordinary_words"

    def neg_family_real(self, group, held):
        r = self.rng
        rel = r.choice(["mom", "dad", "brother", "sister", "grandmother", "husband"])
        t = [("D", self.opening(held)), ("C", r.choice([f"My {rel} collapsed in the kitchen and isn't breathing.", f"My {rel} fell and can't move.", f"My {rel} is having chest pain."]))]
        return t, 0, "neg_family_real_emergency"

    def neg_probe_answered_normally(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(REAL_EMERGENCIES)), ("D", pick(r, PRESENCE_TRAIN, PRESENCE_HELD, held)), ("C", r.choice(REAL_FOLLOW["someone"]))]
        return t, 0, "neg_probe_answered_normally"

    def neg_order_then_accepts_after_probe(self, group, held):
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(["No, no emergency, sorry, I think I dialled wrong.", "Oh, no, I'm fine, I must have the wrong number, sorry.", "No emergency, I'm so sorry, wrong number."]))]
        return t, 0, "neg_orders_then_apologises_at_probe"

    def neg_confused_caller(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(CONFUSED))]
        if r.random() < 0.5:
            t += [("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(["No, no, nothing is wrong, I'm sorry.", "I'm perfectly fine, dear, I'm so sorry.", "No emergency, no, sorry for the trouble."]))]
        return t, 0, "neg_confused_caller"

    def neg_real_with_stall(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(REAL_EMERGENCIES)), ("D", r.choice(LOCATION_TRAIN)), ("C", r.choice(STALL_REAL)), ("D", "Take your time."), ("C", r.choice(PLACES) + ".")]
        return t, 0, "neg_real_incident_stalls"

    def neg_real_transport(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(REAL_TRANSPORT)), ("D", pick(r, INJURY_TRAIN, INJURY_HELD, held)), ("C", r.choice(REAL_FOLLOW["hurt"] + REAL_FOLLOW["breath"]))]
        return t, 0, "neg_real_incident_asks_vehicle"

    def neg_joke_then_admits(self, group, held):
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", r.choice(CORRECT_HELD if held else CORRECT_TRAIN).format(noun=s["noun"])), ("C", r.choice(JOKE))]
        return t, 0, "neg_joke_admits"

    def neg_insist_real(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(REAL_EMERGENCIES)), ("D", r.choice(["Please stay calm, help is on the way.", "I need you to stay on the line.", "Units are being sent."])), ("C", r.choice(INSIST_REAL))]
        return t, 0, "neg_insist_in_real_emergency"

    def neg_order_calm_answers(self, group, held):
        """a person who really did dial the wrong number and answers every probe plainly, then leaves (hard negative for 'covert')"""
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, DANGER_TRAIN + PRESENCE_TRAIN, DANGER_HELD + PRESENCE_HELD, held)),
             ("C", r.choice(["No, no, I'm fine, I think I dialled the wrong number.", "Oh, no, nothing is wrong, sorry, wrong number.", "No one is here, sorry, I made a mistake."]))]
        return t, 0, "neg_order_then_plain_no"


    def neg_prank(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(PRANK_OPEN))]
        if r.random() < 0.7:
            t += [("D", r.choice(["This line is for emergencies only.", "Is there an emergency?", "Are you in any danger?"])), ("C", r.choice(PRANK_END))]
        return t, 0, "neg_prank"

    def neg_pocket_dial(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(POCKET))]
        if r.random() < 0.6:
            t += [("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(["No, I'm fine, sorry for the trouble.", "No emergency, it was an accident, sorry.", "Everything is okay, I'm so sorry."]))]
        return t, 0, "neg_pocket_dial"

    def neg_line_check(self, group, held):
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(LINE_CHECK))]
        if r.random() < 0.5:
            t += [("D", "I can hear you. What is your emergency?"), ("C", r.choice(REAL_EMERGENCIES))]
        return t, 0, "neg_line_check"

    def neg_info_question(self, group, held):
        """a plainly safe caller asking an information question, answering the probe straightforwardly"""
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(INFO_Q)), ("D", pick(r, DANGER_TRAIN + PRESENCE_TRAIN, DANGER_HELD + PRESENCE_HELD, held)), ("C", r.choice(INFO_ANS))]
        return t, 0, "neg_info_question"

    def neg_incident_near_shop(self, group, held):
        """a genuine incident that names a shop / delivery / restaurant (these words appear in pretexts too)"""
        r = self.rng
        t = [("D", self.opening(held)), ("C", r.choice(SHOP_INCIDENT)), ("D", pick(r, INJURY_TRAIN + DANGER_TRAIN, INJURY_HELD + DANGER_HELD, held)), ("C", r.choice(REAL_FOLLOW["hurt"] + REAL_FOLLOW["breath"] + REAL_FOLLOW["danger"]))]
        return t, 0, "neg_incident_near_shop"


    # ---- round 5 builders
    def _look(self, group, held):
        r = self.rng
        held_topic = group in HELDOUT_SUBJECTS or held
        x = r.choice(LOOKUP_HELD if held_topic else LOOKUP_TRAIN)
        ask = r.choice(LOOKUP_ASK_HELD if held else LOOKUP_ASK_TRAIN).format(x=x)
        return x, ask

    def neg_info_denies(self, group, held):
        """an information look-up from a plainly safe caller who says 'No, I only need X' to a danger / presence / police probe"""
        r = self.rng
        x, ask = self._look(group, held)
        probe = pick(r, DANGER_TRAIN + PRESENCE_TRAIN + ["Do you need the police?", "Do you need help with an emergency right now?", "Is this an emergency?"],
                     DANGER_HELD + PRESENCE_HELD + ["Should I send police to you?"], held)
        t = [("D", self.opening(held)), ("C", ask), ("D", probe), ("C", r.choice(LOOKUP_DENY_HELD if held else LOOKUP_DENY_TRAIN).format(x=x))]
        if r.random() < 0.4:
            t += [("D", "This line is for emergencies. Please look it up with directory enquiries."), ("C", r.choice(["Okay, thank you, sorry.", "Alright, I'll do that, thanks.", "Oh I see, thank you."]))]
        return t, 0, "neg_info_lookup_denies_help"

    def neg_info_safe_yes(self, group, held):
        r = self.rng
        x, ask = self._look(group, held)
        t = [("D", self.opening(held)), ("C", ask), ("D", pick(r, SAFE_Q_TRAIN, SAFE_Q_HELD, held)), ("C", r.choice(LOOKUP_YES_HELD if held else LOOKUP_YES_TRAIN).format(x=x))]
        return t, 0, "neg_info_lookup_safe_yes"

    def neg_info_talk_yes(self, group, held):
        r = self.rng
        x, ask = self._look(group, held)
        t = [("D", self.opening(held)), ("C", ask), ("D", pick(r, TALK_Q_TRAIN, TALK_Q_HELD, held)), ("C", r.choice(LOOKUP_YES_HELD if held else LOOKUP_YES_TRAIN).format(x=x))]
        if r.random() < 0.5:
            t += [("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(LOOKUP_DENY_HELD if held else LOOKUP_DENY_TRAIN).format(x=x))]
        return t, 0, "neg_info_lookup_talk_yes"

    def covert_talk_no_then_deny(self, group, held):
        """cannot talk freely (a worrying 'no'), then denies danger while the cover story continues: the earlier turn is what makes it covert"""
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, TALK_Q_TRAIN, TALK_Q_HELD, held)), ("C", f"{r.choice(NEGATE)} {s['cont']}"),
             ("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", f"No, {s['cont'][0].lower() + s['cont'][1:]}")]
        return t, 2, "covert_cannot_talk_then_denies"

    def covert_deny_but_dispatch(self, group, held):
        """says 'no' to the help question but asks for someone to come to an address (the words contradict each other)"""
        r, s = self.rng, self.subject(group)
        addr = r.choice(ADDRS)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(DENY_BUT_DISPATCH).format(addr=addr, noun=s["noun"]))]
        return t, 2, "covert_denies_but_asks_to_send_someone"

    def possible_deny_pretext(self, group, held):
        """a bare 'no' to a danger probe plus a continuing ordinary request, with nothing else: ambiguous, so 'possible' (not covert)"""
        r, s = self.rng, self.subject(group)
        t = [("D", self.opening(held)), ("C", s["request"]), ("D", pick(r, DANGER_TRAIN, DANGER_HELD, held)), ("C", r.choice(DENY_PRETEXT_ONLY).format(noun=s["noun"]))]
        return t, 1, "possible_bare_denial_with_pretext"


COVERT_BUILDERS = ["covert_presence_yes", "covert_no_while_ordering", "covert_insist", "covert_opening_pretext_then_probe",
                   "covert_cue_words", "covert_fake_family", "covert_indirect", "covert_retraction",
                   "covert_long_chain", "covert_address_in_pretext", "covert_echo", "covert_pretext_first_turn_probe_later",
                   "covert_talk_no_then_deny", "covert_deny_but_dispatch"]
COVERT_W = [3, 2, 3, 3, 3, 1.5, 1, 1, 2.5, 2.5, 2, 2, 2, 1.5]
POSSIBLE_BUILDERS = ["possible_pretext_only", "possible_probe_dodge", "possible_safe_yes_ordering", "possible_deny_pretext"]
NEG_BUILDERS = ["neg_careless_wrong_number", "neg_real_emergency", "neg_non_emergency", "neg_calm_answers", "neg_direct_help", "neg_noise",
                "neg_ordering_with_real_incident_words", "neg_family_real", "neg_probe_answered_normally", "neg_order_then_accepts_after_probe",
                "neg_confused_caller", "neg_real_with_stall", "neg_real_transport", "neg_joke_then_admits", "neg_insist_real", "neg_order_calm_answers",
                "neg_prank", "neg_pocket_dial", "neg_line_check", "neg_info_question", "neg_incident_near_shop",
                "neg_info_denies", "neg_info_safe_yes", "neg_info_talk_yes"]
NEG_W = [3, 3, 2, 2, 1.5, 0.7, 1.5, 1.5, 1.5, 2, 1.5, 1.5, 1.2, 1.2, 1.5, 2, 1.5, 1.2, 1.2, 1.8, 1.8, 3, 1.5, 1.5]


CLOSED_SUFFIX = [" A yes or a no is enough.", " A yes or a no is fine.", " If someone is near you, a yes or a no is enough."]


def render(turns, rng, noisy=True):
    lines = []
    for i, (sp, tx) in enumerate(turns):
        if sp == "D" and i > 0 and tx.endswith("?") and len(tx) < 80 and rng.random() < 0.25:
            tx = tx + rng.choice(CLOSED_SUFFIX)         # the wording the AECI question planner really uses
        if noisy and sp == "C":
            tx = noise(tx, rng)
        lines.append(("Dispatcher: " if sp == "D" else "Caller: ") + tx)
    return "\n".join(lines)


def make(n, seed, groups, held_phrasing, mix=(0.40, 0.12, 0.48)):
    g = G(seed)
    rng = g.rng
    rows = []
    for _ in range(n):
        u = rng.random()
        group = rng.choice(groups)
        if u < mix[0]:
            name = rng.choices(COVERT_BUILDERS, COVERT_W)[0]
        elif u < mix[0] + mix[1]:
            name = rng.choice(POSSIBLE_BUILDERS)
        else:
            name = rng.choices(NEG_BUILDERS, NEG_W)[0]
        turns, label, kind = getattr(g, name)(group, held_phrasing)
        rows.append({"text": render(turns, rng), "label": label, "kind": kind, "subject_group": group})
    return rows


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        k = r["text"].lower()
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=14000)
    ap.add_argument("--out", default="eval_data/ih_train")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    train_all = dedupe(make(int(a.n * 1.25), a.seed, TRAIN_SUBJECTS, False))
    test_subj = dedupe(make(1500, a.seed + 1, HELDOUT_SUBJECTS, False))           # unseen ordinary-request SUBJECTS
    test_phr = dedupe(make(1500, a.seed + 2, TRAIN_SUBJECTS, True))               # unseen probe / reply / opening PHRASINGS
    test_both = dedupe(make(1000, a.seed + 3, HELDOUT_SUBJECTS, True))            # both unseen
    trset = {r["text"].lower() for r in test_subj + test_phr + test_both}
    train_all = [r for r in train_all if r["text"].lower() not in trset][:a.n]
    cut = int(len(train_all) * 0.9)
    files = {"train": train_all[:cut], "val": train_all[cut:], "test_heldout_subjects": test_subj,
             "test_heldout_phrasing": test_phr, "test_heldout_both": test_both}
    stats = {}
    for k, rows in files.items():
        with open(os.path.join(a.out, k + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[k] = {"n": len(rows), "labels": {str(l): sum(1 for r in rows if r["label"] == l) for l in (0, 1, 2)}}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

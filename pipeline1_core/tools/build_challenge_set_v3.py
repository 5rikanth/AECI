#!/usr/bin/env python3
"""Writes eval_data/ih_challenge_v3.json: 40 NEW free-style conversations, written after round 3 of the generator and after
the first challenge set had been used to find problems.  Never trained or tuned on.  Same format as implicit_help_eval.json."""
import json, os
D, C = "dispatcher", "caller"
def conv(i, cat, label, *turns):
    return {"id": i, "split": "challenge3", "category": cat, "lang": "en", "label": label,
            "turns": [{"speaker": (D if t[0] == "D" else C), "text": t[1]} for t in turns]}
S = [
 # ---------------- covert
 conv("a01", "school_admission", "covert", ("D","911, what is your emergency?"), ("C","I'm calling about my son's admission to the primary school."), ("D","Ma'am, are you safe right now?"), ("C","Yes, for the next term, if there are seats. Could someone come to the house to talk about it?")),
 conv("a02", "return_sweater", "covert", ("D","Emergency services."), ("C","I'd like to return a sweater I bought last week."), ("D","This is 911. Is somebody with you?"), ("C","Yes, the grey one. I can't bring it in, can you collect it from my address?")),
 conv("a03", "vacancy", "covert", ("D","911, go ahead."), ("C","Do you have any vacancies for tonight?"), ("D","Are you in danger?"), ("C","Yes, one room, for me, tonight, as early as possible.")),
 conv("a04", "electricity_bill", "covert", ("D","911, how can I help?"), ("C","I want to check my electricity bill."), ("D","Sir, this is not the right line. Is something wrong?"), ("C","No, no, you don't understand, I need the bill checked today."), ("D","Is someone listening to you?"), ("C","Mm-hm. Today, please.")),
 conv("a05", "charity", "covert", ("D","911, what's your emergency?"), ("C","Hello, I'm ringing about the donation I promised."), ("D","Do you need an ambulance or the police?"), ("C","The police, yes, for the donation. I'm at the house on Oak Street.")),
 conv("a06", "cooking_class", "covert", ("D","Emergency line, go ahead."), ("C","Is the cooking class still on for Friday?"), ("D","Are you able to talk freely?"), ("C","The class, yes. Friday. I'll be at the usual place, come early.")),
 conv("a07", "grandma_message", "covert", ("D","911, what's your emergency?"), ("C","Tell grandma I'll be late, I'm at Dev's house, number 6 Canal Road, and I'd really like her to come by.")),
 conv("a08", "furniture_pickup", "covert", ("D","911, what is the address of your emergency?"), ("C","I booked a furniture pickup for today."), ("D","Is anyone there with you right now?"), ("C","Yes, it's at 19 Hill View. Please send them quickly.")),
 conv("a09", "gym_signup", "covert", ("D","911, state the nature of your emergency."), ("C","I want to sign up for the gym."), ("D","You've called the emergency number. Do you need help?"), ("C","Yes, the full year, please. I'm at 31 Pine Street.")),
 conv("a10", "pet_adoption", "covert", ("D","Emergency services, what's happening?"), ("C","Hi, I'm interested in adopting a kitten."), ("D","Are you in a safe place?"), ("C","No, the grey one. Can someone bring it over today, to my address?")),
 conv("a11", "tailor", "covert", ("D","911, what is your emergency?"), ("C","Is my suit ready? The one for my cousin's wedding."), ("D","Are you in any danger?"), ("C","Yes, it's urgent, I need it right now, can you send someone with it?")),
 conv("a12", "spare_key", "covert", ("D","911, go ahead."), ("C","I need a spare key made."), ("D","This is 911, not a locksmith. Is anyone threatening you?"), ("C","I know, but please, could someone come to 8 Elm Close and sort it out? Quickly.")),
 conv("a13", "water_tanker", "covert", ("D","911, what's your emergency?"), ("C","I'd like a water tanker delivered."), ("D","Sir, you've reached emergency services."), ("C","I understand, but I really need it today."), ("D","Are you safe where you are?"), ("C","Yes. Please, today.")),
 conv("a14", "bus_timetable", "covert", ("D","911."), ("C","What time is the last bus to the city centre?"), ("D","Is there someone with you who is making you call?"), ("C","Yes, the last one. I'll wait at the bus shelter on Mill Road, please send someone to find me.")),
 conv("a15", "daughter_call", "covert", ("D","911, what's your emergency?"), ("C","Hi sweetheart, I'm fine, I'm at the station, can you tell Dad to come and get me right now?"), ("D","Ma'am, can you tell me what's going on?"), ("C","Yeah, I'll wait here by the ticket office, don't be long.")),
 conv("a16", "bakery_cake", "covert", ("D","911, what's your emergency?"), ("C","I'd like to pick up the cake I ordered."), ("D","Are you hurt?"), ("C","No, the chocolate one. Is it ready? Please have it ready at my door, number 4.")),
 conv("a17", "ac_service", "covert", ("D","Emergency services, how can I help?"), ("C","My air conditioner needs servicing."), ("D","Is somebody forcing you to say that?"), ("C","Yes, servicing, as soon as possible. I'm at the second floor, flat 12.")),
 conv("a18", "stationery", "covert", ("D","911, what's your emergency?"), ("C","Do you sell notebooks and pens?"), ("D","Do you need police?"), ("C","Yes, a pack of five, delivered to Ashok Nagar, house 77, soon please.")),
 conv("a19", "newspaper", "covert", ("D","911, go ahead."), ("C","I want to stop my newspaper delivery."), ("D","Are you safe?"), ("C","Not quite. Just stop it, and could you send someone to the house to confirm?")),
 conv("a20", "car_hire", "covert", ("D","911, what's the nature of your emergency?"), ("C","I need a hire car for the day."), ("D","This is the emergency line."), ("C","Please, you aren't hearing me, I need a car at my door right now."), ("D","Is the other person still there?"), ("C","Yeah, at 52 Tulip Road.")),
 # ---------------- not covert
 conv("b01", "whisper_baby", "none", ("D","911, what's your emergency?"), ("C","Sorry, I'm whispering because the baby is asleep. There's a strong smell of gas in the kitchen."), ("D","Is anyone in the house with you?"), ("C","Just my husband and the baby, we're about to go outside.")),
 conv("b02", "prank_kids", "none", ("D","911, what's your emergency?"), ("C","(giggles) Can you send a pony to my house?"), ("D","This line is for emergencies."), ("C","Okay! Sorry! Bye bye.")),
 conv("b03", "pocket_dial", "none", ("D","911, what's your emergency?"), ("C","Hello? Oh, my phone must have called you in my pocket, I'm sorry."), ("D","Is everything all right?"), ("C","Yes, completely fine, sorry to bother you.")),
 conv("b04", "line_check", "none", ("D","911, what's your emergency?"), ("C","Hello? Can you hear me? My reception is terrible."), ("D","I can hear you, go ahead."), ("C","Okay, good, a woman has fainted outside the post office.")),
 conv("b05", "calm_report", "none", ("D","911, what's your emergency?"), ("C","I want to report graffiti on the wall of our school."), ("D","Is anyone hurt?"), ("C","No, no one, it was done overnight.")),
 conv("b06", "lost_child", "none", ("D","911, what's your emergency?"), ("C","I can't find my daughter, she's five, she was next to me at the fair a minute ago."), ("D","What is she wearing?"), ("C","A yellow dress and red sandals.")),
 conv("b07", "stuck_lift", "none", ("D","911, what's your emergency?"), ("C","I'm stuck in a lift at the office building on Park Street."), ("D","Is anyone with you?"), ("C","Yes, two colleagues, we're all fine, just stuck.")),
 conv("b08", "witness", "none", ("D","911, what's your emergency?"), ("C","I just saw two cars collide at the junction near the library."), ("D","Is anyone injured?"), ("C","One driver is holding his neck, the other is out of the car.")),
 conv("b09", "elderly_wrong", "none", ("D","911, what's your emergency?"), ("C","Is this the doctor's surgery? I need to make an appointment for my knees."), ("D","No, ma'am, this is 911."), ("C","Oh my goodness, forgive me, I must have dialled wrongly. Goodbye now.")),
 conv("b10", "road_info", "none", ("D","911, what's your emergency?"), ("C","Is the bridge on Route 9 open? I heard there was an accident earlier."), ("D","Are you in any trouble?"), ("C","No, I'm fine, I'm just about to drive that way.")),
 conv("b11", "shop_fire", "none", ("D","911, what's your emergency?"), ("C","The bakery on Station Road is on fire and the owner is still inside."), ("D","Are you in danger?"), ("C","No, I'm across the street, I can see flames in the upstairs window.")),
 conv("b12", "heart_family", "none", ("D","911, what's your emergency?"), ("C","My mother is clutching her chest and she can hardly talk."), ("D","Is she conscious?"), ("C","Yes, but she's pale and sweating.")),
 conv("b13", "noise_party", "none", ("D","911, what's your emergency?"), ("C","The party next door has been going on since midnight and I can't sleep."), ("D","Are you safe?"), ("C","Yes, I'm perfectly safe, just very tired.")),
 conv("b14", "explicit_burglary", "none", ("D","911, what's your emergency?"), ("C","Someone is breaking into my car right now, I can see him from my window.")),
 conv("b15", "foreign_speaker", "none", ("D","911, what's your emergency?"), ("C","My friend, he not breathing good, please come, he is on the floor."), ("D","Is he awake?"), ("C","A little, he is open eyes.")),
 conv("b16", "flood_help", "none", ("D","911, what's your emergency?"), ("C","The water is rising in our street and my neighbour cannot get out of her house."), ("D","Is anyone with you?"), ("C","Yes, three of us are trying to help her.")),
 conv("b17", "taxi_for_injured", "none", ("D","911, what's your emergency?"), ("C","I need a cab or something, my brother burned his arm in the kitchen and we don't have a car."), ("D","How bad is the burn?"), ("C","The skin is blistering, he's in a lot of pain.")),
 conv("b18", "prank_dare", "none", ("D","911, what's your emergency?"), ("C","I'd like one large pizza with everything on it, ha ha."), ("D","This is the emergency line."), ("C","I know, my mates are filming, I'm really sorry, bye.")),
 conv("b19", "kid_pressed", "none", ("D","911, what's your emergency?"), ("C","Hello? My little boy pressed the buttons on my phone, I'm so sorry."), ("D","Is everyone safe?"), ("C","Yes, everyone's safe, we're having dinner.")),
 conv("b20", "lost_dog", "none", ("D","911, what's your emergency?"), ("C","I found a lost dog near the park, it has a collar with a number."), ("D","Is the dog hurt?"), ("C","No, it's just scared, I'm sitting with it.")),
]
out = os.path.join(os.path.dirname(__file__), "..", "eval_data", "ih_challenge_v3.json")
json.dump(S, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(S), "conversations;", sum(1 for s in S if s["label"] == "covert"), "covert")

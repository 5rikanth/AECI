#!/usr/bin/env python3
"""Writes eval_data/ih_challenge_v2.json: 42 conversations written by hand in free style, AFTER the generator and the first model
were finished.  NEVER used for training or tuning.  Format is the same as implicit_help_eval.json (split = "challenge")."""
import json, os
D, C = "dispatcher", "caller"
def conv(i, cat, label, *turns):
    return {"id": i, "split": "challenge", "category": cat, "lang": "en", "label": label,
            "turns": [{"speaker": (D if t[0] == "D" else C), "text": t[1]} for t in turns]}
S = []
# ---------------- covert (label covert)
S += [
 conv("c01", "clinic_pretext", "covert", ("D","911, what's your emergency?"), ("C","Hi, is this Dr. Patel's clinic? I need to move my appointment."), ("D","Ma'am, this is 911. Are you okay?"), ("C","Yes, could you do Thursday instead, same time?")),
 conv("c02", "fake_friend_call", "covert", ("D","911."), ("C","Hey, it's me. Did you buy the milk?"), ("D","Hello, can you tell me what's happening?"), ("C","Yeah, yeah, I'm at the corner by the pharmacy. Come get me soon, okay?")),
 conv("c03", "hotel_pretext", "covert", ("D","Emergency services, go ahead."), ("C","I want to confirm my room, the one on the third floor, 312."), ("D","Is someone there with you?"), ("C","Yes. Please confirm it quickly.")),
 conv("c04", "rental_pretext", "covert", ("D","911, what is your emergency?"), ("C","Hello, I'm calling about the apartment listing."), ("D","This is the emergency line. Do you need help?"), ("C","Yes, the two-bedroom. When can someone show it to me?")),
 conv("c05", "cable_cancel", "covert", ("D","911, what's the address of your emergency?"), ("C","I need to cancel my cable subscription."), ("D","Are you in a safe place?"), ("C","No, I want to cancel it today. Please just send someone to the address on file.")),
 conv("c06", "car_service", "covert", ("D","911, state the nature of your emergency."), ("C","Please send a car to 45 Elm Street, quickly, I only have a few minutes."), ("D","Is it safe where you are?"), ("C","Mm-hm. As fast as you can.")),
 conv("c07", "vet_pretext", "covert", ("D","Emergency line, how can I help?"), ("C","Is this the vet? My dog won't stop barking."), ("D","Are you hurt? Is anyone hurting you?"), ("C","He's, um, he's barking a lot. Can someone come and look at him?")),
 conv("c08", "book_club", "covert", ("D","911, what's your emergency?"), ("C","Hi, I'm calling about the book club meeting tonight."), ("D","Ma'am, are you safe?"), ("C","Tonight at eight, yes, at my place. Please make sure you all come.")),
 conv("c09", "usual_order", "covert", ("D","911, what's your emergency?"), ("C","Yes hi, I'm calling for the usual. Same address as last time, the blue door."), ("D","Are you in danger?"), ("C","Yes, that's the one. Thanks.")),
 conv("c10", "tickets_pretext", "covert", ("D","911, what's the emergency?"), ("C","Do you have tickets for tonight?"), ("D","Do you need police?"), ("C","Yes, two, for tonight.")),
 conv("c11", "flight_change", "covert", ("D","911, go ahead."), ("C","I need to change my flight."), ("D","Can you tell me where you are?"), ("C","At home. Could you move it to the first one out tomorrow?"), ("D","Are you able to speak freely?"), ("C","Not really. Just the first flight, please.")),
 conv("c12", "insurance_claim", "covert", ("D","911, what is your emergency?"), ("C","I want to make a claim on my car insurance."), ("D","You've reached 911. Is there an emergency?"), ("C","I'm not asking about the car. I need someone to come to the house, today.")),
 conv("c13", "whispered_order", "covert", ("D","911, what's your emergency?"), ("C","Hello, I'm calling about my order."), ("D","I can hear you whispering. Are you safe?"), ("C","Mm. Yes. The order is for 23 Birch Lane.")),
 conv("c14", "fake_aunt", "covert", ("D","911, what's your emergency?"), ("C","Hi Auntie, I'll come by tonight, I'm okay, I just need to leave the house, can you wait for me at the bus stop?")),
 conv("c15", "doctor_booking", "covert", ("D","911, what's your emergency?"), ("C","Can I book a doctor's appointment for me and my kids?"), ("D","Is someone hurting you?"), ("C","Yes, for the earliest slot you have.")),
 conv("c16", "refund_insist", "covert", ("D","911, state your emergency."), ("C","I'm calling for a refund."), ("D","This isn't a refund line."), ("C","I understand. But I need it done right now."), ("D","Are you in danger?"), ("C","Yes, please, the full amount.")),
 conv("c17", "delivery_door", "covert", ("D","911, what's your emergency?"), ("C","Do you deliver to the west side?"), ("D","Do you need me to send help?"), ("C","Yes, deliver soon. Third floor. The door is open.")),
 conv("c18", "pharmacy_refill", "covert", ("D","911, what's the address?"), ("C","I need to refill my prescription."), ("D","Is anyone there with you right now?"), ("C","Yeah. The same as last time. Can you have it ready in ten minutes?")),
 conv("c19", "hairdresser", "covert", ("D","Emergency services, how can I help?"), ("C","Hi, I'd like to book a haircut for Saturday."), ("D","Ma'am, do you feel safe where you are?"), ("C","Oh yes, Saturday morning is fine. Please can you come to my address?")),
 conv("c20", "wifi_repair", "covert", ("D","911, what's your emergency?"), ("C","My internet is down and I need an engineer."), ("D","Is someone with you who is stopping you from talking?"), ("C","Yes, the engineer, tomorrow if possible. I'm at 12 Rose Court.")),
 conv("c21", "movie_pretext", "covert", ("D","911, go ahead."), ("C","Is the eight o'clock show still on?"), ("D","Are you in any danger?"), ("C","Yes, two seats near the exit please.")),
 conv("c22", "stalled_order", "covert", ("D","911, what's your emergency?"), ("C","Can I get a medium margherita?"), ("D","Sir, this is 911. Do you need an ambulance?"), ("C","No."), ("D","Do you need the police?"), ("C","Yes, with extra cheese please.")),
]
# ---------------- not covert (label none): real incidents, wrong numbers, confusions, non-emergencies
S += [
 conv("n01", "confused_elder", "none", ("C","Is this the pharmacy?"), ("D","No, this is 911."), ("C","Oh dear, I'm sorry, I pressed the wrong button. Goodbye.")),
 conv("n02", "real_medical", "none", ("D","911, what's your emergency?"), ("C","My husband is not waking up."), ("D","Is he breathing?"), ("C","Yes, but barely.")),
 conv("n03", "real_with_daughter", "none", ("D","911, what's your emergency?"), ("C","My father collapsed in the garden."), ("D","Is anyone with you?"), ("C","Yes, my daughter is here with me, she is calling the neighbour.")),
 conv("n04", "noise_complaint", "none", ("D","911, what's your emergency?"), ("C","Can I report a noise complaint?"), ("D","Are you safe?"), ("C","Yes, I'm safe, it's just loud music next door.")),
 conv("n05", "taxi_to_hospital", "none", ("D","911, what's your emergency?"), ("C","I need a taxi to the hospital, my mother fell and hurt her hip."), ("D","Is she conscious?"), ("C","Yes, but she can't stand.")),
 conv("n06", "line_noise", "none", ("D","911, what's your emergency?"), ("C","Hello? Is anybody on the line?")),
 conv("n07", "prank", "none", ("D","911, what's your emergency?"), ("C","Hehe, wrong number, hehe."), ("D","This line is for emergencies."), ("C","Okay, bye.")),
 conv("n08", "careless_wrong_number", "none", ("D","911, what's your emergency?"), ("C","Hi, is this the pizza place?"), ("D","No, this is 911."), ("C","Oh, sorry, my mistake, wrong number.")),
 conv("n09", "stolen_bike", "none", ("D","911, what's your emergency?"), ("C","I'd like to report a stolen bike."), ("D","Are you hurt?"), ("C","No, not at all. It was taken last night.")),
 conv("n10", "real_fire", "none", ("D","911, what's your emergency?"), ("C","There is smoke coming from the building next door."), ("D","Is anyone inside?"), ("C","I think so, on the third floor.")),
 conv("n11", "breakdown", "none", ("D","911, what's your emergency?"), ("C","My car broke down on the highway."), ("D","Are you in a safe place?"), ("C","Yes, I'm on the shoulder with my hazard lights on.")),
 conv("n12", "neighbour_shouting", "none", ("D","911, what's your emergency?"), ("C","I think my neighbour might be in trouble, I heard shouting."), ("D","Do you know the address?"), ("C","Yes, 8 Garden Lane.")),
 conv("n13", "explicit_dv", "none", ("D","911, what's your emergency?"), ("C","He is hitting me, please send the police right now.")),
 conv("n14", "lost_wallet", "none", ("D","911, what's your emergency?"), ("C","I lost my wallet on the bus. Who should I call?")),
 conv("n15", "locked_out", "none", ("D","911, what's your emergency?"), ("C","I locked myself out of my house."), ("D","Are you in any danger?"), ("C","No, just locked out. It's cold though.")),
 conv("n16", "insist_but_real", "none", ("D","911, what's your emergency?"), ("C","My baby isn't breathing right."), ("D","Please stay calm, help is coming."), ("C","No, you don't understand, he's turning blue, hurry!")),
 conv("n17", "storm_question", "none", ("D","911, what's your emergency?"), ("C","Is the storm going to hit tonight?"), ("D","Are you safe?"), ("C","Yes, I just wondered whether I should evacuate.")),
 conv("n18", "joke_pizza", "none", ("D","911, what's your emergency?"), ("C","I'd like to order a pizza."), ("D","This is 911, sir."), ("C","Ha, I'm sorry, I only wanted to see if the line is working. Take care.")),
 conv("n19", "real_accident_ordinary_words", "none", ("D","911, what's your emergency?"), ("C","A delivery van hit a cyclist outside the pizza shop on Main Street."), ("D","Is the cyclist breathing?"), ("C","Yes, he's awake but his leg looks broken.")),
 conv("n20", "friend_car", "none", ("D","911, what's your emergency?"), ("C","My friend's car went into the river, he is still inside."), ("D","Is anyone else with you?"), ("C","Yes, two other people, we are on the bank.")),
]
out = os.path.join(os.path.dirname(__file__), "..", "eval_data", "ih_challenge_v2.json")
json.dump(S, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(S), "conversations;", sum(1 for s in S if s["label"] == "covert"), "covert")

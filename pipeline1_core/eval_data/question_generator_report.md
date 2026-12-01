# Generated dispatcher questions (real model)

## Fire, father collapsed
Scenario: fire  | generated: True

- [rule] What is the address or the nearest landmark? Include the building, floor and any gate or entrance.  (Aap kahan hain? Address ya paas ka landmark bataiye, building aur floor bhi.)
- [model] Where is the fire located?
- [model] Is your father breathing?

## Road accident
Scenario: accident  | generated: True

- [model] Are there any other vehicles involved in the accident?
- [model] Is there any blood or other visible injuries besides the head injury?
- [rule] Is anyone hurt? What kind of injuries can you see?  (Kya kisi ko chot lagi hai? Kaisi chot dikh rahi hai?)

## House break-in
Scenario: personal_safety  | generated: True

- [rule] What is the address or the nearest landmark? Include the building, floor and any gate or entrance.  (Aap kahan hain? Address ya paas ka landmark bataiye, building aur floor bhi.)
- [model] Are there any weapons in the house?
- [model] Is the person who broke in still inside the house?

## Medical, chest pain
Scenario: medical_emergency  | generated: True

- [rule] What is the address or the nearest landmark? Include the building, floor and any gate or entrance.  (Aap kahan hain? Address ya paas ka landmark bataiye, building aur floor bhi.)
- [model] Is your mother awake and responsive?
- [rule] Is your mother breathing? Is the breathing normal?  (Kya woh saans le rahe hain? Saans normal hai?)

## Trapped in lift
Scenario: accident  | generated: True

- [rule] What is the address or the nearest landmark? Include the building, floor and any gate or entrance.  (Aap kahan hain? Address ya paas ka landmark bataiye, building aur floor bhi.)
- [model] What floor are you on?
- [model] Are there any other people trapped with you?

## Pizza order (no emergency)
Scenario: None  | generated: False

- [rule] Is there an emergency, or are you in any danger right now? Do you need the police, an ambulance or the fire service?  (Kya koi emergency hai, ya aap kisi khatre mein hain? Kya aapko police, ambulance ya fire brigade chahiye?)
- [rule] Can you talk freely right now? If someone is near you, a yes or a no is enough.  (Kya aap abhi khul kar baat kar sakte hain? Agar koi paas hai to bas haan ya na kahiye.)
- [rule] Tell me exactly what happened.  (Bataiye, kya hua hai?)


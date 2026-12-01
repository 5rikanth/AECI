# Caller-cannot-leave detection: rules vs rules + model

26 positive and 30 negative short scripted sentences (written by the author; not emergency-call audio).

| Method | Caught (of 26) | Missed | False alarms (of 30) | Correctly ignored |
|---|---|---|---|---|
| Rules only | 19 | 7 | 0 | 30 |
| Rules + model | 20 | 6 | 0 | 30 |

Model time: 45 s for 56 sentences.

## Errors

- MISSED: 'Aag lagi hai aur hamare liye neeche jaane ka koi raasta nahi bacha'  (rule=False, model=no, quote=None)
- MISSED: 'Hum chhat par fans gaye hain, seedhi jal gayi hai'  (rule=False, model=no, quote=None)
- MISSED: 'The fire is blocking the only exit and I am in the bedroom'  (rule=False, model=no, quote=None)
- MISSED: 'We are on the balcony, fire below us, no way to come down'  (rule=False, model=no, quote=None)
- MISSED: 'main lift mein hoon aur lift ruk gayi hai'  (rule=False, model=no, quote=None)
- MISSED: 'Pani bahut badh gaya hai aur hum chhat tak nahi pahunch pa rahe'  (rule=False, model=no, quote=None)

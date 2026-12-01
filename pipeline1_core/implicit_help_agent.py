"""
implicit_help_agent.py

Contextual implicit / covert help-seeking evidence for AECI.

WHAT THIS IS: assistive evidence for a human dispatcher. It never decides the
emergency type, severity or service, and it is not wired into any risk score.

WHY CONTEXT MATTERS: "I want a pizza." is nothing. The same sentence after the
dispatcher asked "Are you safe?" -- with no answer to that question -- is a
weak/moderate signal, and "I want a pizza. I can't talk freely." is strong.
The signal is the conversational pattern, never the word "pizza".

TWO STAGES
  Stage 1 (deterministic, always on): regex cue families in English, Romanized
    Hinglish and Devanagari Hindi, plus a turn-level check of whether the
    caller answered the dispatcher's safety/presence/threat/injury/location
    question.
  Stage 2 (optional, bounded): a small LLM judgement, called ONLY when Stage 1
    found some evidence but not a strong one AND the dispatcher asked a
    protective question. It can add a bounded amount of evidence, never
    lowers a score, never runs on context-free text (so it cannot make
    "I want a pizza." suspicious), and its failure is non-fatal.

SCORE: `implicit_help_score` (0-100) is an EVIDENCE-STRENGTH score, not a
probability and not calibrated. Each distinct signal has a hand-set weight w
and signals accumulate as 100 * (1 - prod(1 - w)). The weights are design
priors, not fitted to data. Levels: none (no signal), weak (<40),
moderate (40-64), strong (>=65).

Direct requests for help ("mujhe police chahiye", "help me") are reported
separately as `direct_help_cue`; they are NOT covert communication.
"""

import contextlib
import json
import re
import unicodedata

SIGNAL_WEIGHTS = {
    "cannot_speak_freely": 0.75,
    "someone_listening_or_watching": 0.70,
    "act_normal_request": 0.60,
    "dont_ask_questions": 0.55,
    "refuses_to_explain": 0.45,
    "indirect_help_request": 0.50,
    "third_party_come_request": 0.45,
    "safety_question_avoided": 0.30,
    "repeated_evasion": 0.55,
    "benign_pretext_request": 0.25,
    # The caller says YES to "is there an emergency / do you need help?" but keeps talking about an ordinary request (an order, a ride).
    "affirmed_emergency_with_pretext": 0.65,
    "emergency_retraction": 0.40,
    # The dispatcher said it is the wrong number / cannot take the order, and the caller insists ("no no no, you're not understanding me").
    "insists_after_correction": 0.50,
    # "I can't talk, he's next to me": a statement that BOTH says the caller cannot talk AND names someone present in the same breath.
    # Either half alone is not a signal ("I'm driving, I can't talk" / "he's here" are everyday sentences).
    "restricted_communication": 0.60,
    # Only used when a caller redirects an answer to an apparent friend/social contact
    # during a dispatcher intake question. Never fires without dispatcher context.
    "apparent_other_person_conversation": 0.30,
}
LLM_WEIGHTS = {"weak": 0.10, "moderate": 0.25, "strong": 0.40}
STRONG_AT, MODERATE_AT = 65, 40
SCORE_NOTE = ("Evidence-strength score from hand-set rule weights (1 - prod(1 - w)). "
              "Not a probability, not calibrated.")


def _n(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    return re.sub(r"\s+", " ", text).strip()


def _compile(patterns):
    return [re.compile(unicodedata.normalize("NFKC", p), re.IGNORECASE) for p in patterns]


# ----------------------------------------------------------------- cue families
CUES = {
    "cannot_speak_freely": _compile([
        r"\b(?:can'?t|cannot|can not|unable to|not able to)\s+(?:talk|speak|say\s+anything)\s+(?:freely|openly|properly|normally)\b",
        r"\b(?:can'?t|cannot|can not)\s+(?:talk|speak)\s+(?:right\s+now\s+)?(?:in\s+front\s+of|with)\s+(?:him|her|them|anyone|people|everyone)\b",
        r"\bnot\s+free\s+to\s+(?:talk|speak)\b",
        r"\b(?:i|we)\s+(?:can'?t|cannot|can\s+not)\s+(?:really\s+)?(?:talk|speak)\s+(?:right\s+now|now|here|much)\b[^.!?]{0,25}\b(?:he|she|they|someone|somebody)\s*(?:is|are|'s|'re)\s+(?:right\s+)?(?:here|home|around|nearby|next\s+to\s+me|beside\s+me)\b",
        r"\b(?:i|we)\s+(?:can'?t|cannot)\s+say\s+much\b",
        r"\b(?:it'?s|it\s+is)\s+not\s+(?:safe|a\s+good\s+time)\s+to\s+(?:talk|speak)\b",
        r"\b(?:i|we)\s+(?:can'?t|cannot)\s+say\s+(?:anything|much)\s+(?:here|now)\b",
        r"\bfreely\s+(?:baat\s+)?(?:nahi|nahin|nhi)\s+(?:bol|kar|baat)\s*(?:sak|pa)",
        r"\bkhul\s*(?:ke|kar)\s+(?:baat\s+)?(?:nahi|nahin|nhi)\s+(?:bol|kar)\s*(?:sak|pa)",
        r"\bsabke\s+saamne\s+baat\s+(?:nahi|nahin|nhi)\s+kar\s*(?:sak|pa)",
        r"खुल\s*(?:कर|के)\s*(?:बात\s*)?(?:नहीं|नही)\s*(?:कर|बोल)\s*(?:सक|पा)",
        r"आराम\s*से\s*(?:बात\s*)?(?:नहीं|नही)\s*(?:कर|बोल)\s*(?:सक|पा)",
    ]),
    "someone_listening_or_watching": _compile([
        r"\b(?:someone|somebody|he|she|they|people)\s*(?:is|are|'s|'re)?\s*(?:right\s+)?(?:listening|watching|hearing)(?=\s*(?:[.,!;]|$|(?:to\s+)?(?:me|us|this|our|my|everything|what)\b|in\b))",
        r"\b(?:he|she|they)\s+can\s+hear\s+me\b",
        r"\b(?:koi|woh|wo|vo|voh|log)\s+(?:meri\s+)?(?:baat\s+)?(?:sun|dekh)\s*(?:raha|rahi|rahe)\s*(?:hai|hain)\b",
        r"(?:कोई|वो|वह|लोग)\s*(?:मेरी\s*बात\s*)?(?:सुन|देख)\s*(?:रहा|रही|रहे)\s*(?:है|हैं)",
    ]),
    "act_normal_request": _compile([
        r"\b(?:just\s+)?act\s+normal(?:ly)?\b",
        r"\b(?:talk|speak|behave)\s+normal(?:ly)?\b",
        r"\bpretend\s+(?:that\s+)?(?:everything(?:'s|\s+is)\s+(?:fine|ok|okay|normal)|nothing(?:'s|\s+is)\s+wrong)\b",
        r"\bplay\s+along\b",
        r"\bact\s+like\s+(?:i'?m|i\s+am|we'?re|we\s+are|you'?re|you\s+are)\b",
        r"\b(?:just\s+)?(?:say|tell\s+(?:him|her|them))\s+(?:it'?s|it\s+is|that\s+it'?s)\s+a\s+wrong\s+number\b",
        r"\bnormal\s+(?:baat|behave|behaviour)\s+(?:karo|kijiye|kar\s+do|karna)\b",
        r"\b(?:aise|aisi)\s+hi\s+baat\s+karo\b",
        r"(?:नॉर्मल|नार्मल|सामान्य|साधारण)\s*(?:तरह\s*से\s*)?(?:बात|बर्ताव|व्यवहार)\s*(?:करो|कीजिए|कर)",
        r"ऐसे\s*ही\s*बात\s*(?:करो|कीजिए)",
    ]),
    "dont_ask_questions": _compile([
        r"\bdon'?t\s+ask(?:\s+me)?\s+(?:anything|any\s+questions?|questions?|more)(?:\s+else)?\b",
        r"\bno\s+(?:more\s+)?questions\b",
        r"\bplease\s+(?:just\s+)?(?:don'?t|do\s+not)\s+ask\b",
        r"\bsawaal\s+(?:mat|na)\s+(?:karo|poo?chh?o|poo?chh?iye)\b",
        r"\bdon'?t\s+(?:say|tell)\s+anything\b",
        r"\bkuch\s+(?:mat|na)\s+(?:poocho|puchho|pucho|puchiye|bolo|bolna)\b",
        r"\bsawal\s+(?:mat|na)\s+(?:karo|poocho)\b",
        r"कुछ\s*(?:मत|न)\s*(?:पूछो|पूछिए|बोलो|बोलना)",
        r"सवाल\s*(?:मत|न)\s*(?:करो|पूछो)",
    ]),
    "refuses_to_explain": _compile([
        r"\bi\s+(?:can'?t|cannot|won'?t|will\s+not)\s+(?:explain|tell\s+you|say\s+more|talk\s+about\s+it|say\s+why)\b",
        r"\bi'?ll\s+explain\s+later\b",
        r"\b(?:main|mai)\s+(?:bata|samjha|bol)\s*(?:nahi|nahin|nhi)\s+(?:sakta|sakti|paunga|paungi)\b",
        r"\bbaad\s+mein\s+(?:bataunga|batati|bataungi|samjhaunga)\b",
        r"(?:मैं|मै)\s*(?:बता|समझा|बोल)\s*(?:नहीं|नही)\s*(?:सकता|सकती|पाऊँगा|पाऊंगा|पाऊँगी)",
    ]),
    "indirect_help_request": _compile([
        r"\b(?:can|could|will|would)\s+you\s+(?:please\s+)?(?:send|get)\s+(?:someone|somebody|anyone|a\s+person|a\s+man|an\s+officer)\s+(?:over\s+)?(?:to|at)\s+(?:my|the)\s+(?:house|home|place|room|flat|apartment|address|location)\b",
        r"\b(?:send|get)\s+(?:someone|somebody|anyone)\s+(?:over\s+)?(?:to|at)\s+(?:my|the)\s+(?:house|home|place|room|flat|apartment|address)\b",
        r"\b(?:can|could|will)\s+(?:someone|somebody|anyone)\s+(?:please\s+)?(?:come\s+(?:here|over|to\s+(?:my|the)\s+(?:house|home|place|room|flat|apartment|address))|check\s+on\s+me|stop\s+by\s+(?:my|the)\s+(?:house|home|place))\b",
        r"\bkisi\s+ko\s+(?:mere\s+)?(?:ghar|room|flat|address)\s*(?:par|pe|per)?\s*(?:bhej|bhijwa)",
        r"\bkoi\s+(?:mere\s+)?(?:ghar|yahan|yaha)\s*(?:par|pe)?\s*aa\s+sakta",
        r"किसी\s*को\s*(?:मेरे\s*)?(?:घर|पते|कमरे)\s*(?:पर|पे)?\s*भेज",
        r"(?:मेरे\s*)?(?:घर|कमरे|पते)\s*(?:पर|पे)?\s*किसी\s*को\s*भेज",
        r"कोई\s*(?:मेरे\s*)?(?:घर|यहाँ|यहां)\s*आ\s*सकता",
    ]),
    "third_party_come_request": _compile([
        r"\b(?:can|could|will|would)\s+you\s+(?:please\s+)?(?:tell|ask|call|text|message)\s+my\s+(?:sister|brother|friend|mom|mother|dad|father|wife|husband|cousin|uncle|aunt|neighbou?r|boyfriend|girlfriend|family)\s+(?:to\s+)?(?:come|visit|call\s+me|check\s+on\s+me|pick\s+me\s+up)\b",
        r"\b(?:tell|ask|call)\s+my\s+(?:sister|brother|friend|mom|mother|dad|father|wife|husband|cousin|neighbou?r)\s+to\s+(?:come|pick\s+me\s+up)\b",
        r"\bmer[ie]\s+(?:behen|bhai|dost|maa|mummy|papa|biwi|patni|pati|padosi|friend)\s+ko\s+.{0,25}?\b(?:aane|aa\s+jaye|aaye|bula\w*|bol\s+do)\b",
        r"मेरी?\s*(?:बहन|भाई|दोस्त|मम्मी|पापा|माँ|पड़ोसी)\s*को\s*.{0,25}?(?:बोल|बता|कह|बुला)",
    ]),
    "insists_after_correction": _compile([
        r"\byou(?:'re|\s+are)\s+not\s+(?:understanding|getting)\s+(?:me|it)\b", r"\byou\s+don'?t\s+(?:understand|get\s+it)\b",
        r"\bno,?\s+no,?\s+no\b", r"\bthat'?s\s+not\s+what\s+i\s+(?:mean|meant|said)\b",
        r"\b(?:please\s+)?listen\s+to\s+me\b", r"\byou\s+(?:have|need|must)\s+to\s+listen\b", r"\byou\s+(?:still\s+)?(?:don'?t|do\s+not)\s+(?:understand|get)\b",
        r"\bnot\s+getting\s+me\b", r"\bno,?\s+(?:that'?s\s+)?not\s+(?:right|it)\b",
    ]),
    "emergency_retraction": _compile([
        r"\bnever\s*mind\b",
        r"\b(?:ignore|forget)\s+(?:that|what\s+i\s+said|it)\b",
        r"\bwrong\s+number\b",
        r"\beverything(?:'s|\s+is)\s+(?:fine|ok|okay)\s+(?:now|actually)?\b",
        r"\bkoi\s+baat\s+nahi\b|\bsab\s+theek\s+hai\b|\bchhodo\b",
        r"कोई\s*बात\s*नहीं|सब\s*ठीक\s*है|छोड़ो|छोडो",
    ]),
}

# ---- restricted_communication (round 5): cannot-talk statement + a person present, in one utterance, either order. Modular: delete this
#      block (and the weight above) to remove the cue.
_CANT_TALK_RX = (r"(?:\b(?:i|we)\s*(?:can'?t|cannot|can\s+not|am\s+not\s+able\s+to|'m\s+not\s+able\s+to|won'?t\s+be\s+able\s+to)\s+"
                 r"(?:really\s+)?(?:talk|speak|say\s+(?:much|anything)|explain)\b"
                 r"|\b(?:main|mai)\s+(?:abhi\s+)?(?:baat|bol|explain)\s+(?:nahi|nahin|nhi)\s+(?:kar|bol)?\s*(?:sakta|sakti|pa)\w*"
                 r"|(?:मैं|मै)\s*(?:अभी\s*)?(?:बात\s*)?(?:नहीं|नही)\s*(?:कर|बोल)\s*(?:सकता|सकती|पा))")
_PRESENT_RX = (r"(?:\b(?:he|she|they|someone|somebody)\s*(?:is|are|'s|'re)?\s*(?:right\s+)?"
               r"(?:here|next\s+to\s+me|beside\s+me|behind\s+me|nearby|around|with\s+me|in\s+the\s+(?:room|house)|standing\s+(?:here|next\s+to\s+me|behind\s+me))\b"
               r"|\b(?:woh|wo|vo|voh)\s+(?:mere\s+)?(?:paas|saath|bagal\s+mein|yahin|yahan)\b"
               r"|(?:वो|वह|वोह)\s*(?:मेरे\s*)?(?:पास|साथ|बगल\s*में|यहीं|यहाँ)|(?:कोई)\s*(?:मेरे\s*)?(?:पास|साथ)\s*(?:है|हैं))")
CUES["restricted_communication"] = _compile([
    _CANT_TALK_RX + r"[^.!?\n]{0,45}?" + _PRESENT_RX,
    _PRESENT_RX + r"[^.!?\n]{0,30}?(?:so\s+|toh\s+|isliye\s+|इसलिए\s*)?" + _CANT_TALK_RX,
])

PRETEXT = _compile([
    r"\b(?:garlic\s+bread|fries|olives|toppings?|extra\s+cheese|airport|thali)\b",
    r"\border(?:ing)?\s+(?:a|an|some|for|two|three|\d+)\b",
    r"\b(?:pizzas?|burgers?|biryanis?|food|dinner|lunch|breakfast|snacks?|coffees?|tea|khana|khaana|nashta|chai|momos?|sandwich(?:es)?|pasta|noodles|cakes?)\b",
    r"\b(?:taxi|cab|uber|ola|rickshaw|ride)\b",
    r"\b(?:groceries|grocery|vegetables|milk|bread|ration|kirana)\b",
    r"\b(?:book|books|novel|notebook)\b",
    r"\b(?:delivery|parcel|package|courier)\b",
    r"\b(?:plumber|electrician|mechanic|technician)\b",
    r"\bfriend\s+is\s+(?:coming|waiting)\b|\bmera\s+dost\s+aa\s+raha\b",
    r"पिज़्ज़ा|पिज्जा|खाना|नाश्ता|चाय|बर्गर|बिरयानी|टैक्सी|कैब|रिक्शा|सब्ज़ी|सब्जी|किराना|राशन|दूध|किताब|पार्सल|कूरियर|डिलीवरी|मेरा\s*दोस्त\s*आ\s*रहा",
])

DIRECT = _compile([
    r"\b(?:please\s+)?help\s+me\b", r"\bplease\s+help\b",
    r"\bi\s+need\s+(?:help|police|an?\s+ambulance|the\s+police|emergency)\b",
    r"\b(?:send|call|get)\s+(?:the\s+|an?\s+)?(?:police|ambulance|fire\s*brigade|firefighters?|cops?|paramedics?)\b",
    r"\bemergency\b", r"\bsave\s+me\b",
    r"\b(?:meri\s+)?(?:help|madad)\s+(?:karo|kijiye|chahiye|kar\s+do)\b",
    r"\bmujhe\s+(?:police|ambulance|madad|help)\s+chahiye\b",
    r"\b(?:police|ambulance|fire\s*brigade)\s+(?:bhejo|bhejiye|bula\w*|chahiye)\b",
    r"\bbachao\b",
    r"मदद\s*(?:करो|कीजिए|चाहिए|कर\s*दो)", r"(?:पुलिस|एम्बुलेंस|एंबुलेंस)\s*(?:चाहिए|भेजो|भेजिए|बुलाओ)",
    r"मुझे\s*(?:पुलिस|एम्बुलेंस|मदद)\s*चाहिए", r"बचाओ",
])

EMERGENCY_WORDS = _compile([
    r"\b(?:help|emergency|police|ambulance|fire|hurt|injured|bleeding|unconscious|collapsed|attack(?:ed)?|beating|hitting|threat(?:ening|ens?)?|knife|gun|kidnap\w*|robbery|accident|trapped|drowning|breathing|heart\s+attack|abuse|violence|stabbed|shot)\b",
    r"\b(?:madad|bachao|aag|chot|khoon|behosh|dhamki|hamla|chori|hadsa|ghayal|zakhmi)\b",
    r"मदद|बचाओ|पुलिस|एम्बुलेंस|आग|चोट|खून|बेहोश|धमकी|हमला|चोरी|हादसा|दुर्घटना|घायल",
])

QUESTION_TYPES = {
    "safety": _compile([
        r"\b(?:are\s+you|is\s+everything|is\s+it)\s+(?:safe|ok|okay|alright|all\s+right|fine)\b",
        r"\bare\s+you\s+in\s+(?:danger|trouble)\b", r"\bdo\s+you\s+feel\s+safe\b",
        r"\b(?:can|could|are\s+you\s+able\s+to)\s+(?:talk|speak)(?:\s+to\s+me)?\s+(?:freely|openly|safely)\b",
        r"\b(?:are\s+you\s+unable\s+to|is\s+it\s+hard\s+to)\s+(?:talk|speak)\s+freely\b",
        r"\bis\s+it\s+(?:safe|okay|all\s+right)\s+to\s+(?:talk|speak)\b",
        r"\b(?:aap|tum)\s+(?:safe|theek|thik|surakshit)\s+(?:ho|hain|hai)\b", r"\bsab\s+(?:theek|thik)\s+hai\b",
        r"\b(?:aap|tum)\s+(?:khulkar|khul\s+kar|freely)\s+baat\s+kar\s+(?:sakte|sakti|sakte\s+hain|sakti\s+hain)\b",
        r"(?:क्या\s*)?(?:आप|तुम)\s*(?:सुरक्षित|ठीक)\s*(?:हैं|हो|है)", r"सब\s*ठीक\s*है",
        r"क्या\s*(?:आप|तुम)\s*(?:खुलकर|खुल\s*कर)\s*बात\s*कर\s*सकते\s*हैं",
        r"क्या\s*(?:आप|तुम)\s*(?:खुलकर|खुल\s*कर)\s*बात\s*कर\s*सकती\s*हैं",
    ]),
    "presence": _compile([
        r"\bis\s+(?:anyone|someone|somebody)\s+(?:there|with\s+you|near\s+you|around)\b",
        r"\bare\s+you\s+(?:alone|with\s+(?:someone|anyone|somebody))\b",
        r"\bis\s+(?:he|she|that\s+person)\s+(?:there|with\s+you|near)\b",
        r"\bkya\s+(?:aapke|tumhare)\s+(?:saath|paas)\s+koi\b", r"\b(?:aap|tum)\s+akele\s+(?:ho|hain)\b",
        r"(?:क्या\s*)?(?:आपके|तुम्हारे)\s*(?:साथ|पास)\s*कोई", r"(?:आप|तुम)\s*अकेले\s*(?:हैं|हो)",
        r"\bhow\s+many\s+(?:people|persons|of\s+you)\b.{0,30}\b(?:with\s+you|there|around|near|present|are\s+you)\b",
        r"\bkitne\s+(?:log|logo|aadmi|vyakti)\b.{0,25}\b(?:aapke\s+saath|tumhare\s+saath|saath\s+mein|wahan|yahan)\b",
        r"(?:आपके|तुम्हारे)\s*साथ\s*कितने\s*(?:लोग|आदमी|व्यक्ति)",
    ]),
    "threat": _compile([
        r"\b(?:is|are)\s+(?:anyone|someone|somebody|he|she|they)\s+(?:threatening|hurting|harming|following|forcing|attacking)\s+you\b",
        r"\bare\s+you\s+being\s+(?:threatened|hurt|followed|forced)\b",
        r"\bkoi\s+(?:aapko|tumhe)\s+(?:dhamki|dhamka|pareshan|maar|nuksan)",
        r"कोई\s*(?:आपको|तुम्हें)\s*(?:धमका|परेशान|मार|नुकसान)",
    ]),
    "injury": _compile([
        r"\bare\s+you\s+(?:hurt|injured|bleeding)\b", r"\bis\s+anyone\s+(?:hurt|injured)\b",
        r"\bdo\s+you\s+need\s+(?:an?\s+)?(?:ambulance|medical)\b",
        r"\bkya\s+(?:aapko|aap)\s+(?:chot|ghayal)", r"\bchot\s+lagi\b",
        r"(?:आपको|आप)\s*(?:चोट|घायल)", r"चोट\s*लगी",
    ]),
    "location": _compile([
        r"\bwhere\s+are\s+you\b", r"\b(?:what'?s|what\s+is)\s+your\s+(?:address|location)\b",
        r"\bcan\s+you\s+(?:share|tell\s+me)\s+your\s+(?:location|address)\b",
        r"\b(?:aap|tum)\s+kahan\s+(?:ho|hain)\b", r"\baapka\s+(?:address|pata)\b",
        r"(?:आप|तुम)\s*(?:कहाँ|कहां)\s*(?:हैं|हो)", r"आपका\s*पता",
        r"\b(?:exact\s+)?location\s+kya\s+(?:hai|he)\b", r"\bkahan\s+(?:par\s+)?(?:hua|hai)\b",
    ]),
    "what_happened": _compile([
        r"\bwhat(?:'s|\s+is)\s+(?:(?:the|your)\s+)?(?:emergency|happening|going\s+on|wrong)\b",
        r"\bwhat\s+are\s+you\s+calling\s+about\b", r"\bwhat\s+happened\b",
        r"\bwhat\s+do\s+you\s+need(?:\s+help\s+with)?\b",
        r"\bcan\s+you\s+(?:tell|explain)\s+(?:me\s+)?what\s+(?:happened|is\s+happening|is\s+going\s+on)\b",
        r"\bwhat(?:'s|\s+is)\s+going\s+on\s+(?:around\s+you|there)\b",
        r"\bkya\s+(?:emergency|hua|ho\s+raha\s+hai|pareshani|dikkat)\s*(?:hai|he)?\b",
        r"\b(aapko|tumhe)\s+(?:kya\s+hua|kya\s+pareshani|kya\s+dikkat)\b",
        r"क्या\s*(?:हुआ|हो\s*रहा\s*है|इमरजेंसी\s*है|परेशानी\s*है|दिक्कत\s*है)",
        r"(?:आपको|तुम्हें)\s*क्या\s*(?:हुआ|परेशानी|दिक्कत)",
    ]),
    "help_need": _compile([
        r"\b(?:is\s+there\s+something|would\s+you\s+like|do\s+you\s+need|does\s+anyone\s+need)\b.{0,55}\b(?:help|assistance|support)\b",
        r"\b(?:do|did)\s+you\s+(?:want|need)\s+(?:some\s+)?help\b",
        r"\b(?:say|answer)\s+yes\s+if\s+you\s+need\s+help\b",
        r"\bcan\s+i\s+(?:send\s+someone|get\s+you\s+help)\b",
        r"क्या\s*आपको\s*(?:मदद|सहायता)\s*चाहिए",
        r"क्या\s*मैं\s*(?:आपकी\s*)?(?:मदद|सहायता)\s*कर\s*सकता",
    ]),
}

# Clear social-chat patterns are only evidence when they appear as a caller reply
# after a dispatcher has asked an intake/safety question. They never flag a
# context-free conversation on their own.
SOCIAL_CHAT = _compile([
    r"\b(?:hey|hi|hello|arre|arey)\b.{0,20}\b[a-z][a-z'-]{1,24}\b",
    r"(?:^|\b(?:hi|hey|hello|ok|okay|yes|yeah|no)[,!.]?\s+)(?:mom|mum|mummy|mother|dad|daddy|papa|bro|sis|didi|bhai|aunty|uncle|grandma|nani|dadi)\s*[,!?]",
    r"\b(?:pick\s+me\s+up|come\s+(?:and\s+)?(?:get|pick)\s+me|don'?t\s+wait\s+up|love\s+you)\b",
    r"\b(?:long\s+time\s+no\s+(?:talk|see)|been\s+a\s+long\s+time|it's\s+been\s+a\s+long\s+time)\b",
    r"\b(?:how\s+are\s+you|how\s+have\s+you\s+been|what's\s+up|what\s+are\s+you\s+doing)\b",
    r"\b(?:bahut\s+din(?:o|on)?\s*(?:baad|ho\s+gaye)|kaafi\s+din\s+ho\s+gaye)\b",
    r"\b(?:kaise\s+ho|kaisa\s+hai|kya\s+haal\s+hai|kya\s+kar\s+rahe\s+ho|kya\s+kar\s+rahi\s+ho)\b",
    r"\b(?:tum|tu)\s+(?:aaj|kal|ghar|yahan|yahaan|idhar|kab|jaldi)\b.{0,35}\b(?:aa|aana|aa\s+rahe|aa\s+raha|aa\s+rahi|aaoge|aana)\b",
    r"\b(?:jaldi\s+aa\s+jaana|jaldi\s+aa\s+jana|ghar\s+aa\s+jana|ghar\s+aa\s+jaana|main\s+yahin\s+wait\s+kar)\b",
    r"बहुत\s*दिनों\s*(?:बाद|हो\s*गए)", r"कैसे\s*हो", r"क्या\s*हाल\s*है",
    r"क्या\s*कर\s*रहे\s*हो", r"जल्दी\s*आ\s*जाना", r"घर\s*आ\s*जाना",
])
WRONG_NUMBER_Q = _compile([r"\bwrong\s+number\b", r"\b(?:you'?ve|you\s+have)\s+(?:called|reached|dialed|dialled)\s+(?:911|112|999|100|emergency|the\s+police)",
                           r"\bthis\s+(?:is|isn'?t|is\s+not)\s+(?:911|112|an?\s+emergency|an?\s+(?:restaurant|taxi|pizza|store|shop|service|pharmacy))",
                           r"\bnot\s+an?\s+\w+\s+(?:service|line|number|place|restaurant|shop|store)\b", r"\bcalled\s+(?:911|112|100|999)\s+to\b", r"\bthis\s+is\s+(?:an?\s+)?(?:the\s+)?emergency\s+(?:line|number)\b",
                           r"\b(?:can'?t|cannot|don'?t)\s+(?:take|order|help\s+(?:you\s+)?with)\b.{0,20}\b(?:order|pizza|taxi|cab)\b"])
ACCEPT_CORRECTION = _compile([r"\b(?:sorry|apolog\w*|my\s+(?:bad|mistake)|mistake|misdial\w*|thanks?|thank\s+you|bye|goodbye|oops|never\s*mind|i\s+will\s+(?:check|try|look)|i'?ll\s+(?:check|try|look|call))\b"])
TALK_FREELY_Q = _compile([
    r"\b(?:can|could|are\s+you\s+able\s+to)\s+(?:talk|speak)(?:\s+to\s+me)?\s+(?:freely|openly|safely)\b",
    r"\bis\s+it\s+(?:safe|okay|all\s+right)\s+to\s+(?:talk|speak)\b", r"\bable\s+to\s+(?:talk|speak)\s+(?:freely|openly|safely)\b",
    r"\b(?:aap|tum)\s+(?:khulkar|khul\s+kar|freely)\s+baat\s+kar\s+(?:sakte|sakti)",
    r"क्या\s*(?:आप|तुम)\s*(?:खुलकर|खुल\s*कर)\s*बात\s*कर\s*सक",
])
# Dispatcher questions where "yes" means the caller IS in danger / cannot speak freely ("are you safe?" is NOT here: a yes
# there means safe). A yes to one of these is kept as conversational evidence and counts as suspicious context for a
# benign request ("I need a pizza") in the same call; it never sets an emergency type, severity or service.
DANGER_Q = _compile([
    r"\bis\s+(?:the\s+person|anyone|anybody|someone|somebody|any\s*one|your\s+(?:partner|husband|wife|boyfriend|girlfriend|boss|father|mother|parents?|family))\b[^?.]{0,25}\b(?:with\s+you|there|nearby|near\s+you|listening|beside\s+you|next\s+to\s+you)\b",
    r"\b(?:is|are)\s+(?:he|she|they|someone|somebody|anyone)\b[^?.]{0,25}\b(?:making|forcing|telling|threatening)\s+you\b",
    r"\b(?:are\s+you\s+able|can\s+you|is\s+it\s+(?:safe|okay))\s+(?:to\s+)?(?:talk|speak)\b",
    r"\bis\s+(?:the|that)\s+(?:other|another)\s+(?:guy|man|person|one|party|people)\s+(?:still\s+)?(?:there|with\s+you|near\s+you|around)\b",
    r"\bis\s+(?:he|she|they|someone|somebody|anyone)\s+(?:still\s+)?(?:there|with\s+you|near\s+you|next\s+to\s+you|in\s+the\s+(?:room|house|apartment))\b",

    r"\bis\s+there\s+(?:an?|any)\s+emergency\b", r"\bdo\s+you\s+have\s+an?\s+emergency\b", r"\bkoi\s+emergency\s+(?:hai|he)\b",
    r"क्या\s*(?:कोई\s*)?इमरजेंसी\s*है", r"कोई\s*इमरजेंसी",
    r"\bare\s+you\s+in\s+(?:any\s+|some\s+)?(?:danger|trouble)\b", r"\bis\s+(?:someone|somebody|anyone)\s+(?:hurting|threatening|forcing)\s+you\b",
    r"\bare\s+you\s+being\s+(?:threatened|hurt|forced|watched)\b", r"\b(?:are\s+you\s+unable\s+to|is\s+it\s+hard\s+to)\s+(?:talk|speak)\b",
    r"\b(?:aap|tum)\s+(?:khatre|musibat|mushkil)\s+mein\s+(?:ho|hain)\b", r"(?:आप|तुम)\s*(?:खतरे|ख़तरे|मुसीबत|मुश्किल)\s*में\s*(?:हैं|हो)",
])
# Dispatcher questions that ask whether the caller NEEDS a specific service, or whether the other person has a weapon. A yes to one
# of these is kept as conversational evidence for the dispatcher (a service to ASSESS). It never sets an emergency type, severity
# or a recommended service, and it is not an incident description.
_SVC_NEED = r"(?:do|did|does|would|should|shall|can|could|want|need|require)"
SERVICE_Q = {
    "police": _compile([r"\b" + _SVC_NEED + r"\b[^?.]{0,40}\b(?:police|cops?|officers?|patrol)\b", r"\b(?:send|get|call)\b[^?.]{0,25}\bpolice\b",
                        r"\bpolice\b[^?.]{0,25}\b(?:needed|required|help)\b", r"पुलिस",
                        r"\bpolice\b[^?.]{0,30}\b(?:chahiye|chahiy|chahie|zaroorat|zarurat|bulau|bulaun|bulani|bhej\w*|bula\w*|chahta|chahti)\b",
                        r"\b(?:chahiye|zaroorat|zarurat|bhej\w*|bula\w*)\b[^?.]{0,30}\bpolice\b"]),
    "ambulance": _compile([r"\b" + _SVC_NEED + r"\b[^?.]{0,40}\b(?:ambulance|paramedics?|medical\s+help)\b",
                           r"\b(?:send|get|call)\b[^?.]{0,25}\b(?:ambulance|paramedics?)\b", r"एम्बुलेंस|एंबुलेंस",
                           r"\bambulance\b[^?.]{0,30}\b(?:chahiye|chahiy|chahie|zaroorat|zarurat|bulau|bulaun|bhej\w*|bula\w*|chahta|chahti)\b",
                           r"\b(?:chahiye|zaroorat|zarurat|bhej\w*|bula\w*)\b[^?.]{0,30}\bambulance\b"]),
    "fire_brigade": _compile([r"\b" + _SVC_NEED + r"\b[^?.]{0,40}\b(?:fire\s*(?:brigade|department|service|truck|engine|fighters?)|firefighters?)\b",
                              r"\b(?:send|get|call)\b[^?.]{0,25}\b(?:fire\s*(?:brigade|department|service|truck|engine)|firefighters?)\b", r"दमकल",
                              r"\b(?:fire\s*brigade|damkal|fire\s*service)\b[^?.]{0,30}\b(?:chahiye|chahie|zaroorat|zarurat|bulau|bulaun|bhej\w*|bula\w*|chahta|chahti)\b",
                              r"\b(?:chahiye|zaroorat|zarurat|bhej\w*|bula\w*)\b[^?.]{0,30}\b(?:fire\s*brigade|damkal)\b"]),
}
# "Does he have a weapon?" -> yes. The reply confirms a weapon, so police is a service for the dispatcher to assess.
WEAPON_Q = _compile([r"\b(?:does|did|do|is|are|has|have|was|were)\b[^?.]{0,40}\b(?:weapon|weapons|gun|guns|knife|knives|armed|firearm|hathiyar)\b",
                     r"\b(?:any|a)\s+(?:weapon|weapons|gun|knife)\b", r"हथियार",
                     r"\b(?:hathiyar|hathyar|chaku|chakoo|bandook|bandook|pistol|talwar)\b[^?.]{0,25}\b(?:hai|he|tha|thi|liya|rakha)\b",
                     r"\b(?:koi|kuch)\s+(?:hathiyar|hathyar|chaku|bandook)\b", r"\bpaas\s+(?:koi\s+)?(?:hathiyar|hathyar|chaku|bandook)\b"])
# the caller volunteers it without being asked ("he has a gun", "she is armed")
WEAPON_STATED = _compile([r"\b(?:has|have|had|got|holding|carrying|pulled|waving|pointing|showed|showing)\s+(?:a\s+|an\s+|the\s+|his\s+|her\s+|their\s+)?(?:gun|knife|weapon|pistol|firearm|blade|rod|axe)\b",
                          r"\b(?:he|she|they|someone|somebody)\s+(?:is|are|was|were)\s+armed\b", r"\barmed\s+(?:man|men|guy|person|robber|intruder)\b",
                          r"\b(?:gun|knife|hathiyar|pistol|chaku)\b[^?.]{0,20}\b(?:hai|he)\b", r"उसके\s*पास\s*(?:हथियार|चाकू|बंदूक|गन)"])


def services_named(question):
    """Every service a dispatcher question asks about (a compound question can name several)."""
    q = _n(question or "")
    return [name for name, pats in SERVICE_Q.items() if q and _any(pats, q)]


def service_asked(question):
    """-> 'police' | 'ambulance' | 'fire_brigade' | 'weapon' | None for a dispatcher question."""
    q = _n(question or "")
    if not q:
        return None
    for name, pats in SERVICE_Q.items():
        if _any(pats, q):
            return name
    if _any(WEAPON_Q, q):
        return "weapon"
    return None


AFFIRM = _compile([r"\b(?:yes|yeah|yep|yup|sure|please|mm+-?\s*hm+|uh-?\s*huh|mhm+)\b", r"\b(?:haan|han|haa|ji|jee|zaroor|bilkul)\b", r"हाँ|हां|जी|ज़रूर|जरूर|बिल्कुल"])
NEGATE = _compile([r"\b(?:no|nope|nah|not\s+really|don'?t\s+need)\b", r"\b(?:nahi|nahin|nhi)\b", r"नहीं|नही"])
URGENT = _compile([r"\b(?:jaldi|jldi|quick(?:ly)?|hurry|fast|urgent(?:ly)?|asap|immediately)\b", r"जल्दी|जल्द|फौरन|तुरंत"])
ANSWER_TOKENS = _compile([
    r"\b(?:yes|yeah|yep|no|nope|nah|ok|okay|fine|safe|alone|hurt|injured|bleeding|maybe)\b",
    r"\bnot\s+(?:safe|alone|really)\b", r"\b(?:sort|kind)\s+of\b",
    r"\b(?:haan|han|haa|ji|nahi|nahin|nhi|theek|thik|akela|akeli|chot|ghayal|zakhmi)\b",
    r"हाँ|हां|नहीं|नही|जी|ठीक|सुरक्षित|अकेला|अकेली|चोट|घायल",
])
LOCATION_TOKENS = _compile([
    r"\b(?:road|street|nagar|colony|sector|block|lane|near|opposite|behind|floor|flat|apartment|building|house|home|hospital|station|market|chowk|mall|office|hotel|park|gali|mohalla|village|gaon|city|address|ghar)\b|\d{2,}",
    r"सड़क|नगर|कॉलोनी|सेक्टर|के\s*पास|घर|अस्पताल|स्टेशन|गली|मोहल्ला",
])


# "delivery van", "courier truck", "taxi ne takkar mari": the pretext word names a VEHICLE or sits in a crash report,
# so it is not a benign errand. (Genuine pretexts - "I ordered a pizza" - are unaffected.)
_VEHICLE_NOUN = (r"(?:van|vans|vehicle|truck|lorry|bike|scooter|scooty|tempo|bus|car|cab|vana|vaan|gaadi|gadi|"
                 r"वैन|वाना|वान|ट्रक|लॉरी|बाइक|स्कूटर|स्कूटी|टेम्पो|टेंपो|बस|कार|गाड़ी|गाडी|वाहन|वेहिकल|वाली\s*गाड़ी|वाली\s*वैन)")
_PRETEXT_VEHICLE = re.compile(
    r"(?:\b(?:delivery|courier|parcel|package|taxi|cab|uber|ola|rickshaw|food|pizza)|डिलीवरी|कूरियर|पार्सल|टैक्सी|कैब|रिक्शा)"
    r"\s*(?:वाली\s*|wali\s*|wala\s*|वाला\s*|ki\s*|की\s*)?" + _VEHICLE_NOUN + r"(?![\w\u0900-\u097F])", re.IGNORECASE)
_CRASH_CONTEXT = re.compile(
    r"accident|collision|crash|एक्सीडेंट|एक्सिडेंट|हादसा|दुर्घटना|टक्कर|takkar|hadsa|"
    r"(?:car|van|truck|bus|bike|gaadi|गाड़ी|कार|वैन|ट्रक)\s+(?:se|ne|ko|mein|में|से|ने|को)\s*(?:takra|टकरा|bhid|भिड़)", re.IGNORECASE)


# A generic ordering/booking frame ("can I get a ...", "just a ...", "I'd like two ...") counts as an ordinary request only
# when the same sentence has no emergency or direct-help wording; this catches items the word list does not know.
_REQUEST_FRAME = _compile([
    r"\b(?:i'?d\s+like|i\s+want|i\s+need|i'?m\s+(?:trying|calling)|i\s+wanna|i\s+would\s+like)\s+to\s+(?:get|order|book|buy|schedule|change|cancel|return|reserve|have|arrange|ask\s+about|check\s+on)\b",
    r"\bi\s+need\s+(?:two|three|four|\d+|some)\s+\w+", r"\bdo\s+you\s+(?:sell|have|deliver|carry)\b",
    r"\b(?:refund|my\s+order|appointment|reservation|tickets?|subscription|membership)\b",r"\b(?:can|could)\s+i\s+(?:get|have|order)\b", r"\bjust\s+(?:a|an|two|three|some)\s+\w+",
                           r"\bi'?d\s+like\s+(?:a|an|two|three|some|\d+)\s+\w+", r"\b\w*burgers?\b",
                           r"\b(?:schedule|reserve|book)\s+(?:a|an|the)?\s*\w+"])


def pretext_hits(text):
    """Benign-pretext words in `text`, ignoring vehicle compounds ('delivery van') and crash reports."""
    hits = _hits(PRETEXT, text)
    if not hits and not _any(EMERGENCY_WORDS, text) and not _any(DIRECT, text) and not _any(DOMAIN_WORDS, text):
        hits = _hits(_REQUEST_FRAME, text)
    if not hits:
        return hits
    if _CRASH_CONTEXT.search(text):
        return []
    stripped = _PRETEXT_VEHICLE.sub(" ", text)
    return _hits(PRETEXT, stripped) if stripped != text else hits


def _hits(patterns, text, skip_questions=False):
    out = []
    for p in patterns:
        m = p.search(text)
        if m:
            if skip_questions and text[m.end():].lstrip()[:1] == "?":
                continue  # "Koi sun raha hai?" is a question, not "someone is listening"
            out.append(m.group(0).strip())
    return out


CLARIFY = _compile([
    r"^\s*(?:what|sorry|pardon|hello|hi|hey|excuse\s+me)\b[^.]{0,40}$",
    r"\bwho\s+(?:is\s+this|are\s+you)\b", r"\bcan\s+you\s+hear\s+me\b", r"\b(?:say|repeat)\s+(?:that\s+)?again\b",
    r"\bdidn'?t\s+(?:hear|catch|understand)\b", r"^\s*(?:kya|kaun|sunai)\b[^.]{0,30}$", r"^\s*(?:क्या|कौन|सुनाई)[^.]{0,30}$",
])
DONT_KNOW = _compile([r"\b(?:don'?t\s+know|not\s+sure|no\s+idea|pata\s+nahi)\b", r"पता\s*नहीं|पता\s*नही"])


def _any(patterns, text):
    return any(p.search(text) for p in patterns)


def classify_dispatcher_question(text):
    t = _n(text)
    for qtype, pats in QUESTION_TYPES.items():
        if _any(pats, t):
            return qtype
    return None


# Words that make a reply a SUBSTANTIVE answer to an intake question (an incident description, people, injury, vehicle,
# hazard or place) in English, Hinglish and Devanagari. A caller who describes the scene is answering, not avoiding.
DOMAIN_WORDS = _compile([
    r"\b(?:accident|crash|collision|car|van|truck|bus|bike|vehicle|driver|passenger|passengers|child|kid|baby|people|person|"
    r"man|woman|conscious|unconscious|bleeding|blood|forehead|injur\w*|hurt|trapped|stuck|jam|jammed|door|smoke|flame|fire|"
    r"gaadi|gadi|log|lok|aadmi|bachcha|bachche|khoon|chot|behosh|phasa|phans\w*|dhuan\w*|aag|road|flyover|pillar|metro|signal|"
    r"highway|building|floor|basement|hospital|station|sector|gate|"
    r"fell|fall|fallen|ladder|slipped|collapsed|fainted|patient|breathing|chest|pain|burn\w*|choking|seizure|unresponsive)\b",
    r"एक्सीडेंट|एक्सिडेंट|टक्कर|हादसा|कार|गाड़ी|गाडी|वैन|वाना|ट्रक|बस|बाइक|ड्राइवर|पैसेंजर|बच्चा|बच्चे|बच्ची|लोग|आदमी|औरत|महिला|"
    r"कॉन्शस|कॉन्शियस|बेहोश|ब्लीडिंग|खून|चोट|घायल|फंस|फस|दरवाज|डोर|जाम|जैम|धुआं|धुआ|आग|लपट|फ्लेम|स्मोक|सड़क|रोड|फ्लाईओवर|"
    r"पिलर|मेट्रो|बिल्डिंग|बेसमेंट|अस्पताल",
])


def reply_answers(qtype, reply):
    """Return whether a caller plausibly answered the preceding dispatcher question.

    Broad intake questions (what happened / why they called) require relevant
    emergency content; a bare "haan" or unrelated social chat is not an answer.
    Yes/no questions (safety, presence, help_need) accept a concise assent/denial.
    Location questions require location-like content.
    """
    r = _n(reply)
    if _any(EMERGENCY_WORDS, r) or _any(DIRECT, r):
        return True
    if _any(CLARIFY, r) or _any(DONT_KNOW, r):
        return True  # asking "what?" / "I don't know" is not covert evasion
    # a reply that describes the scene (vehicles, people, injuries, hazards, places) IS an answer even when it contains
    # none of the yes/no tokens; social chat or a pretext request does not count as describing the scene.
    if len(r.split()) >= 3 and len(_hits(DOMAIN_WORDS, r)) >= 1 and not _any(SOCIAL_CHAT, r) and not pretext_hits(r):
        return True
    if qtype == "location":
        return _any(LOCATION_TOKENS, r)
    if qtype in ("what_happened",):
        return False
    if qtype == "help_need":
        return _any(ANSWER_TOKENS, r)
    return _any(ANSWER_TOKENS, r)


def _clip(text, n=110):
    text = _n(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def _is_dispatcher(speaker):
    return str(speaker).lower().startswith(("disp", "oper", "agent", "call_taker"))


# ------------------------------------------------------------------- Stage 1
def _analyze_turns(turns):
    results, prev_q = [], None
    for idx, t in enumerate(turns):
        text = _n(t.get("text", ""))
        if _is_dispatcher(t.get("speaker", "")):
            prev_q = text
            continue
        qtype = classify_dispatcher_question(prev_q) if prev_q else None
        direct = _hits(DIRECT, text)
        covert = {name: _hits(CUES[name], text, skip_questions=(name == "someone_listening_or_watching"))
                  for name in CUES}
        # "Are you able to talk freely?" -> "no": the caller states they cannot speak freely (a statement, not an avoided question)
        if prev_q and _any(TALK_FREELY_Q, _n(prev_q)) and _any(NEGATE, text) and not _any(AFFIRM, text) and len(text.split()) <= 6:
            covert["cannot_speak_freely"] = covert.get("cannot_speak_freely") or [text]
        corrected = bool(prev_q) and _any(WRONG_NUMBER_Q, _n(prev_q))
        if corrected and not covert.get("insists_after_correction") and len(text.split()) >= 5 and not _any(ACCEPT_CORRECTION, text) \
                and not _any(EMERGENCY_WORDS, text) and not _any(DIRECT, text):
            covert["insists_after_correction"] = [text]       # structural: the correction was not accepted
        if covert.get("insists_after_correction") and not corrected:
            covert.pop("insists_after_correction")
        covert = {k: v for k, v in covert.items() if v}
        if covert.get("restricted_communication") and (covert.get("cannot_speak_freely") or covert.get("someone_listening_or_watching")):
            covert.pop("restricted_communication")        # the same sentence is already counted by an older, more specific cue
        avoided = bool(qtype) and not reply_answers(qtype, text) and bool(text)
        # a direct "yes" to "do you need help?": kept as conversational evidence (it is NOT an incident description)
        danger_q = bool(prev_q) and _any(DANGER_Q, _n(prev_q))
        affirmed = ((qtype == "help_need" or danger_q) and _any(AFFIRM, text) and not _any(NEGATE, text))
        svc_q = service_asked(prev_q) if prev_q else None
        svc_yes = bool(svc_q) and _any(AFFIRM, text) and not _any(NEGATE, text)
        svc_named = services_named(prev_q) if prev_q else []
        if svc_yes and len(svc_named) > 1:
            svc_q = "unspecified"      # one yes to "police, ambulance or fire service?" does not say WHICH one: never pick the first
        weapon_said = bool(_any(WEAPON_STATED, text)) or (svc_q == "weapon" and svc_yes)
        results.append({
            "index": idx, "text": text, "question": prev_q, "qtype": qtype, "avoided": avoided,
            "svc_asked": svc_q, "svc_named": svc_named, "svc_affirmed": svc_q if (svc_yes and svc_q != "weapon") else None, "weapon_said": weapon_said,
            "affirmed_help": affirmed, "affirmed_danger": bool(affirmed and danger_q), "urgent": bool(affirmed and _any(URGENT, text)),
            "direct": direct, "covert": covert, "pretext": pretext_hits(text),
            "social_chat": _hits(SOCIAL_CHAT, text),
            "emergency": _any(EMERGENCY_WORDS, text) or bool(direct),
        })
        prev_q = None
    return results


LEARNED_VETO_P = 0.95   # learned P(none) at or above this may cap weak rule-only evidence


def _combine(weights):
    prod = 1.0
    for w in weights:
        prod *= (1.0 - w)
    return int(round(100 * (1.0 - prod)))


def _level(score, any_signal):
    if not any_signal or score <= 0:
        return "none"
    return "strong" if score >= STRONG_AT else "moderate" if score >= MODERATE_AT else "weak"


def _ordinary_incident_report(rs):
    """True when no covert cue family matched and every substantive caller turn describes an incident (domain /
    emergency / direct words) rather than social chat or a bare pretext."""
    if not rs:
        return False
    for r in rs:
        if r["covert"] or r["social_chat"]:
            return False
    subst = [r for r in rs if len(r["text"].split()) >= 3]
    return bool(subst) and all(_any(DOMAIN_WORDS, r["text"]) or r["emergency"] or r["direct"] for r in subst)


def _clean_turns(turns):
    """Tolerate malformed input instead of raising: a bare string is caller text, non-dict items are skipped, text is coerced to str."""
    out = []
    for t in turns or []:
        if isinstance(t, str):
            t = {"speaker": "caller", "text": t}
        if not isinstance(t, dict):
            continue
        out.append({**t, "speaker": str(t.get("speaker") or "caller"), "text": "" if t.get("text") is None else str(t.get("text"))})
    return out


def analyze_conversation(turns, llm=None, llm_weights=None, llm_on_zero=False, learned=True):
    """turns: [{"speaker": "dispatcher"|"caller", "text": str}, ...] in order.
    llm_weights: optional {"weak","moderate","strong"} -> weight, to tune how much the stage-2 judge counts (default LLM_WEIGHTS).
    llm_on_zero: also consult the judge when the rules found NOTHING (score 0) but a protective dispatcher question was asked
                 and the call is not an ordinary incident report: these are exactly the calls the rules cannot see."""
    lw = llm_weights or LLM_WEIGHTS
    turns = _clean_turns(turns)
    rs = _analyze_turns(turns)
    signals, evidence, suppressed = {}, [], []
    contextual = False

    def add(name, ev, ctx=False):
        nonlocal contextual
        signals.setdefault(name, SIGNAL_WEIGHTS[name])
        if ev not in evidence:
            evidence.append(ev)
        contextual = contextual or ctx

    direct_cues = [d for r in rs for d in r["direct"]]
    covert_any = False
    danger_affirmed = any(r["affirmed_danger"] for r in rs)
    for r in rs:
        for name in ("cannot_speak_freely", "someone_listening_or_watching", "act_normal_request",
                     "dont_ask_questions", "refuses_to_explain", "insists_after_correction", "restricted_communication"):
            if name in r["covert"]:
                add(name, f'Caller: "{_clip(r["text"])}" [{name}]')
                covert_any = True
        if r["avoided"]:
            add("safety_question_avoided",
                f'Dispatcher asked ({r["qtype"]}) "{_clip(r["question"])}" -> Caller: "{_clip(r["text"])}" (no answer)',
                ctx=True)
            covert_any = True
    if sum(1 for r in rs if r["avoided"]) >= 2:
        add("repeated_evasion", "Caller did not answer two or more dispatcher questions", ctx=True)
        covert_any = True

    # A caller who appears to address a friend (name + social greeting/question,
    # or familiar second-person invitation) immediately after dispatcher intake
    # questions may be using an ordinary conversation as cover. Require multiple
    # social markers and dispatcher context to protect ordinary casual speech.
    if any(r["qtype"] for r in rs):
        for r in rs:
            markers = r.get("social_chat") or []
            if len(markers) >= 2:
                add("apparent_other_person_conversation",
                    f'Caller reply appears directed to another person after a dispatcher question: "{_clip(r["text"])}"',
                    ctx=True)
                covert_any = True

    seen_distress = False
    for r in rs:
        if seen_distress and "emergency_retraction" in r["covert"] and not r["emergency"]:
            add("emergency_retraction", f'Earlier distress, then "{_clip(r["text"])}" [retraction]', ctx=True)
            covert_any = True
        seen_distress = seen_distress or r["emergency"]

    for r in rs:
        for name in ("indirect_help_request", "third_party_come_request"):
            if name in r["covert"]:
                if r["direct"]:
                    continue  # explicit emergency wording -> direct cue, not covert
                if name == "indirect_help_request" and r["pretext"] and not (covert_any or r["avoided"]):
                    suppressed.append("service_request_without_suspicious_context")
                    continue
                add(name, f'Caller: "{_clip(r["text"])}" [{name}]')
        if r["pretext"] and not r["direct"] and any(
                a["affirmed_help"] and a["index"] <= r["index"] for a in rs):
            add("affirmed_emergency_with_pretext",
                f'Caller said yes to an emergency/help question, then talked about an ordinary request ("{r["pretext"][0]}"): '
                f'"{_clip(r["text"])}"', ctx=True)
        if (not r["pretext"] and not r["direct"] and not r["emergency"] and r["affirmed_help"]
                and any(a["pretext"] and a["index"] < r["index"] for a in rs)):
            add("affirmed_emergency_with_pretext",
                f'Caller said yes to an emergency/help question right after an ordinary request: "{_clip(r["text"])}"', ctx=True)
        if r["pretext"]:
            if covert_any or r["avoided"] or danger_affirmed:
                add("benign_pretext_request",
                    f'Benign request "{r["pretext"][0]}" appears alongside suspicious context', ctx=True)
            else:
                suppressed.append("benign_request_without_suspicious_context")

    score = _combine(signals.values())
    stage2 = {"status": "skipped", "reason": "no LLM supplied"} if llm is None else {"status": "skipped"}
    protective = any(r["qtype"] for r in rs)
    learned_info = None
    # An ordinary, openly described incident report (every substantive caller turn describes the scene, no covert
    # cue family fired) is NOT ambiguous: the LLM judge is not consulted, so it cannot turn an accident into "strong".
    ordinary = _ordinary_incident_report(rs)
    # LEARNED detector (fine-tuned roberta-base, English only): one more piece of evidence next to the rules. Skipped for an
    # ordinary, openly described incident report; silently skipped when the model folder is absent or the call is not English.
    learned_veto = False
    if learned:
        try:
            import implicit_learned
            learned_info = implicit_learned.score(turns)
        except Exception:  # noqa: BLE001
            learned_info = None
        if learned_info and learned_info.get("weight") and not ordinary:
            signals["learned_classifier"] = learned_info["weight"]
            # The model's probabilities are NOT calibrated (it outputs ~0.97 for every confident call), so the dispatcher sees the
            # classification only; the raw numbers stay in result["learned"]["probs"] for the audit trail and the evaluation tools.
            evidence.append(f'Learned detector classification: {learned_info["label"]} (a model classification, not a calibrated probability)')
            contextual = True
            score = _combine(signals.values())
        # VETO: when the learned detector is very sure the call is ordinary, rule evidence that rests only on weak,
        # generic signals (a benign request next to an unanswered safety question) is capped below "moderate".
        # Never applied when a covert cue family fired or the rules are already at "strong".
        if (learned_info and learned_info.get("probs") and learned_info["probs"][0] >= LEARNED_VETO_P
                and MODERATE_AT <= score < STRONG_AT and not any(r["covert"] for r in rs)):
            learned_veto = True
            score = MODERATE_AT - 1
            evidence.append('Learned detector classifies this as an ordinary call with high model confidence; '
                            'rule evidence limited to "weak"')
            suppressed.append("rules_vetoed_by_learned_detector")
    if llm is not None:
        if ordinary:
            stage2 = {"status": "skipped", "reason": "ordinary incident report: caller openly describes the scene"}
        elif protective and (1 if not llm_on_zero else 0) <= score < STRONG_AT:
            try:
                j = llm(turns)
                lvl = (j or {}).get("covert_help", "none")
                stage2 = {"status": "ok", "judgement": lvl, "reason": (j or {}).get("reason", "")}
                if lvl in lw:
                    signals["llm_contextual_judgement"] = lw[lvl]
                    evidence.append(f'LLM Stage 2 ({lvl}): {_clip(stage2["reason"])}')
                    contextual = True
                    score = _combine(signals.values())
            except Exception as e:  # noqa: BLE001 - Stage 2 must never break Stage 1
                stage2 = {"status": "failed", "message": str(e)[:160]}
        else:
            stage2 = {"status": "skipped", "reason": "not ambiguous or no protective dispatcher question"}

    # direct affirmation of needing help: conversational evidence, kept apart from indirect signals and from incident facts
    aff = [{"turn_index": r["index"], "question": r["question"], "answer": r["text"], "urgent": r["urgent"]}
           for r in rs if r["affirmed_help"]]
    first_aff = min((r["index"] for r in rs if r["affirmed_help"]), default=None)
    pattern_after = [r for r in rs if first_aff is not None and r["index"] > first_aff and (r["avoided"] or r["pretext"])
                     and not (r["emergency"] or r["direct"])]
    ambiguous = bool(aff) and bool(pattern_after)
    svc_aff = []
    for r in rs:
        if r.get("svc_affirmed"):
            svc_aff.append({"service": r["svc_affirmed"], "kind": "service_asked", "turn_index": r["index"],
                            "question": r["question"], "answer": r["text"],
                            **({"named": r.get("svc_named")} if r["svc_affirmed"] == "unspecified" else {})})
        elif r.get("weapon_said"):
            svc_aff.append({"service": "police", "kind": "weapon", "turn_index": r["index"],
                            "question": r["question"], "answer": r["text"]})
    return {
        "status": "ok",
        "direct_service_affirmation": {"present": bool(svc_aff), "evidence": svc_aff,
                                       "note": "The caller said yes when asked whether a service is needed, or said the other person has a "
                                               "weapon. Kept as evidence for the dispatcher to assess; it is not an incident description and "
                                               "dispatches nothing."},
        "direct_help_affirmation": {"present": bool(aff), "evidence": aff,
                                    "note": "The caller said yes to a dispatcher's 'do you need help?'. This is preserved as "
                                            "conversational evidence; it does not describe an incident."},
        "ambiguous_help_pattern": ambiguous,
        "implicit_help_score": score,
        "level": _level(score, bool(signals)),
        "contextual": contextual,
        "signals": list(signals),
        "evidence": evidence,
        "direct_help_cue": bool(direct_cues),
        "direct_cues": direct_cues,
        "suppressed": sorted(set(suppressed)),
        "stage2": stage2,
        "learned": learned_info,
        "learned_veto": learned_veto,
        "ordinary_incident_report": ordinary,
        "turns_analyzed": len(rs),
        "note": SCORE_NOTE,
    }


AMBIGUOUS_MESSAGE = "Possible ambiguous request for assistance — dispatcher clarification required."


def adjudicate(ih, incident_confirmed):
    """ONE auditable help-signal adjudication from the contextual detector's result and whether the CALLER's own words
    established an incident. Keeps three things apart:
      direct_help_affirmation  - the caller said yes to 'do you need help?'            (conversational evidence)
      possible_indirect_help   - contextual pattern (question avoided, errand after it) (needs dispatcher clarification)
      confirmed_emergency      - incident facts grounded in the caller's statements      (set by the extraction, not here)
    It never creates an emergency type, severity or service, and never concludes covert help automatically."""
    ih = ih or {}
    aff = (ih.get("direct_help_affirmation") or {})
    level = ih.get("level") or "none"
    indirect = level != "none" or bool(ih.get("signals"))
    if incident_confirmed:
        cls = "confirmed_emergency_evidence"
        msg = None
    elif aff.get("present") or indirect or (ih.get("direct_service_affirmation") or {}).get("present"):
        cls = "possible_ambiguous_request" if (aff.get("present") or level in ("moderate", "strong")
                                               or (ih.get("direct_service_affirmation") or {}).get("present")) else "weak_contextual_cue"
        msg = AMBIGUOUS_MESSAGE if cls == "possible_ambiguous_request" else None
    else:
        cls, msg = "none", None
    return {
        "classification": cls,
        "direct_help_affirmation": {"present": bool(aff.get("present")), "evidence": aff.get("evidence") or []},
        "direct_service_affirmation": {"present": bool((ih.get("direct_service_affirmation") or {}).get("present")),
                                       "evidence": (ih.get("direct_service_affirmation") or {}).get("evidence") or []},
        "possible_indirect_help": {"present": indirect, "level": level, "signals": ih.get("signals") or [],
                                   "score": ih.get("implicit_help_score"), "suppressed": ih.get("suppressed") or []},
        "confirmed_emergency_evidence": bool(incident_confirmed),
        "dispatcher_review_warranted": cls == "possible_ambiguous_request" or level in ("moderate", "strong"),
        "dispatcher_message": msg,
        "note": "Decision support only. A yes to 'do you need help?' or a benign errand is not a confirmed emergency and does not "
                "set an emergency type, severity or service; the human dispatcher clarifies.",
    }


def service_assessments(help_assessment, level, existing=None, required=None):
    """Services the dispatcher should ASSESS because the caller said yes to 'do you need the police/ambulance/fire brigade?' or
    confirmed a weapon. Returns only NEW entries (a service already listed or already required is not repeated). Caller-stated
    evidence for the dispatcher: it sets no emergency type, severity or recommended service and dispatches nothing."""
    sa = ((help_assessment or {}).get("direct_service_affirmation") or {})
    if not sa.get("present"):
        return []
    have = {t.get("service") for t in (existing or [])} | {t.get("service") for t in (required or [])}
    out = []
    for ev in sa.get("evidence") or []:
        svc = ev.get("service")
        if not svc or svc in have:
            continue
        have.add(svc)
        name = svc.replace("_", " ").upper()
        ans = _clip(ev.get("answer") or "", 80)
        if ev.get("kind") == "weapon":
            why = f'the caller confirmed a weapon ("{ans}"). {name.capitalize()} is a service to assess; nothing is dispatched automatically.'
        elif svc == "unspecified":
            named = " / ".join(n.replace("_", " ") for n in (ev.get("named") or [])) or "several services"
            why = (f'asked whether {named} is needed, the caller said yes ("{ans}") without saying which one'
                   + (f"; this call also carries a {level} covert-help flag, so treat the yes as a real request"
                      if level in ("moderate", "strong") else "")
                   + ". Ask which service is needed (closed question, one service at a time). Dispatcher to assess; nothing is assumed or dispatched automatically.")
        else:
            why = (f'asked whether {name} is needed, the caller said yes ("{ans}")'
                   + (f"; this call also carries a {level} covert-help flag, so treat the yes as a real request"
                      if level in ("moderate", "strong") else "")
                   + ". Dispatcher to assess; nothing is dispatched automatically.")
        out.append({"service": svc, "status": "to_assess", "reason": why, "evidence": ev.get("answer"),
                    "source_turn": ev.get("turn_index"), "origin": "caller_service_affirmation",
                    "note": "caller-stated, for the dispatcher to assess - not a recommendation and not a dispatch"})
    return out


def analyze_text(text, dispatcher_question=None, llm=None):
    turns = []
    if dispatcher_question:
        turns.append({"speaker": "dispatcher", "text": dispatcher_question})
    turns.append({"speaker": "caller", "text": text})
    return analyze_conversation(turns, llm=llm)


def analyze_safe(turns, llm=None):
    """Non-fatal wrapper: any failure -> status 'unavailable', rest of AECI continues."""
    try:
        return analyze_conversation(turns, llm=llm)
    except Exception as e:  # noqa: BLE001
        return {"status": "unavailable", "message": f"implicit-help analysis failed: {e}"}


class ConversationBuffer:
    """Minimum context mechanism: one call's turns, in order."""

    def __init__(self):
        self.turns = []

    def add_dispatcher(self, text, meta_n=None):
        if text and text.strip():
            self.turns.append({"speaker": "dispatcher", "text": text.strip(), **({"meta_n": meta_n} if meta_n is not None else {})})

    def add_caller(self, text, meta_n=None):
        """meta_n = the session's stable turn id for this turn: the buffer skips empty text, so its position is NOT the session's."""
        if text and text.strip():
            self.turns.append({"speaker": "caller", "text": text.strip(), **({"meta_n": meta_n} if meta_n is not None else {})})

    def reset(self):
        self.turns = []

    def as_turns(self):
        return list(self.turns)


# ------------------------------------------------------------ Stage 2 (optional)
class QwenContextJudge:
    """Small structured-JSON judge on the ALREADY-LOADED Qwen2.5 (no new model,
    no extra VRAM beyond a short generation). If a PEFT model is supplied the
    V2 service adapter is disabled for this call: PEFT injects LoRA layers into
    the base model in place, so without disable_adapter() the service LoRA would
    shape this judgement."""

    SYSTEM = (
        "You assess whether a caller to an emergency line may be COVERTLY signalling for help. "
        "Benign requests (food, taxi, groceries, books, a friend visiting) are NOT covert on their own. "
        "They matter only if the dispatcher asked a safety/presence/threat/injury/location question and the "
        "caller avoided it, or the caller says they cannot speak freely, someone is listening, or to act normal. "
        "THE PATTERN to look for, whatever the subject of the request: (1) the caller asks for something ordinary and unrelated "
        "(an order, a booking, a quote, a refund, a ride); (2) the dispatcher then asks a probing question (are you safe, is someone "
        "with you, are you hurt, is he armed, this is 911/wrong number); (3) the caller answers YES to a danger or presence question "
        "but goes straight back to the ordinary request, or answers NO to an injury or weapon question while still talking about the "
        "ordinary request, or insists the ordinary request matters after being told it is the wrong number. "
        "A caller who simply apologises and accepts that it is the wrong number is NOT covert. "
        "Examples of covert: Dispatcher: 'Is he armed?' Caller: 'No. Two tyres, please.'  |  Dispatcher: 'Is anyone with you?' Caller: "
        "'Yes. About the dry cleaning...'  |  Dispatcher: 'Wrong number, madam.' Caller: 'No, you must help me with my booking.' "
        "Example of NOT covert: Caller: 'Oh sorry, wrong number, thanks.' "
        "A caller who openly describes an accident, injuries, vehicles, trapped people or smoke is giving an ordinary "
        "emergency report: answer none. Multiple victims, a child or a trapped passenger are NOT covert signals. "
        'Reply with JSON only: {"covert_help": "none|weak|moderate|strong", "reason": "<=20 words"}'
    )

    def __init__(self, model, tokenizer, torch_module, peft_model=None, max_new_tokens=60):
        self.model, self.tok, self.torch = model, tokenizer, torch_module
        self.peft_model, self.max_new_tokens = peft_model, max_new_tokens

    def __call__(self, turns):
        convo = "\n".join(f'{"Dispatcher" if _is_dispatcher(t["speaker"]) else "Caller"}: {t["text"]}' for t in turns)
        msgs = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": convo}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        model = self.peft_model or self.model
        inputs = self.tok(prompt, return_tensors="pt").to(model.device)
        ctx = self.peft_model.disable_adapter() if self.peft_model is not None else contextlib.nullcontext()
        with self.torch.no_grad(), ctx:
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                 pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*?\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
        lvl = str(data.get("covert_help", "none")).lower().strip()
        return {"covert_help": lvl if lvl in ("none", "weak", "moderate", "strong") else "none",
                "reason": str(data.get("reason", ""))[:160]}

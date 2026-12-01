"""All agent prompts. YES/NO questions are preferred; open questions are used only where a yes/no cannot carry the
information (an address, a count), and have yes/no fallbacks for callers who cannot speak freely."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

COMPLETION_QUESTION = ("I have collected the information I need. Is it okay to finish this conversation now? "
                       "Please answer yes or no.")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    slot: str | None = None          # IncidentState slot attribute
    kind: str = "yesno"              # yesno | open | choice
    yes: Any = None                  # value stored on "yes"
    no: Any = None                   # value stored on "no"
    yesno_fallback: str | None = None   # question id to use when the caller can only say yes/no


Q = {q.id: q for q in [
    Question("coded_check", "Are you placing a normal food order, or are you somewhere unsafe and asking for help?",
             "coded_clarified", "choice", yesno_fallback="coded_yesno"),
    Question("coded_yesno", "If you are not safe and cannot talk freely, just say yes. Are you in danger?",
             "immediate_danger", yes=True, no=False),
    Question("acoustic_gunshot", "I may be hearing gunshots. Are you in immediate danger?", "immediate_danger",
             yes=True, no=False),
    Question("acoustic_violence", "I may be hearing {cues}. Are you safe right now? You can just answer yes or no.",
             "immediate_danger", yes=False, no=True),
    Question("acoustic_fire", "I may be hearing {cues}. Is there a fire or smoke where you are?", None),
    Question("acoustic_explosion", "I may have heard an explosion. Are you in immediate danger?", "immediate_danger",
             yes=True, no=False),
    Question("acoustic_distress", "I may be hearing someone in distress. Is someone hurt or in danger?",
             "immediate_danger", yes=True, no=False),
    Question("danger", "Are you in immediate danger?", "immediate_danger", yes=True, no=False),
    Question("needs_help", "Do you need emergency assistance?", "needs_help", yes=True, no=False),
    Question("non_emergency_check", "It sounds like a normal request, and I don't hear anything worrying. "
             "Do you need emergency help?", "needs_help", yes=True, no=False),
    Question("location_can", "Can you safely tell me your location?", "location_slot", yes="will_tell", no="cannot"),
    Question("location_open", "Please tell me the address, or a landmark nearby.", "location_slot", "open",
             yesno_fallback="location_home_yesno"),
    Question("location_city", "Which city or town is that in?", "location_slot", "open",
             yesno_fallback=None),
    Question("location_street", "What is the street name, or a landmark nearby?", "location_slot", "open",
             yesno_fallback="location_home_yesno"),
    Question("location_home_yesno", "Are you at your home address?", "location_slot", yes="home", no="not_home"),
    Question("threat_nearby", "Is the person who is threatening you still nearby?", "threat_nearby",
             yes=True, no=False),
    Question("threat_nearby_gunfire", "Is the shooting still happening near you?", "threat_nearby",
             yes=True, no=False),
    Question("injuries", "Is anyone injured?", "injuries", yes=True, no=False),
    Question("victim_conscious", "Is the injured person awake and breathing?", "victim_conscious",
             yes=True, no=False),
    Question("people_others", "Are there other people with you?", "people_count", yes="others", no=1),
    Question("people_count_open", "How many people are there, including you?", "people_count", "open",
             yesno_fallback="people_more_than_two"),
    Question("people_more_than_two", "Are there more than two people?", "people_count",
             yes="more than two", no="two"),
    Question("everyone_out", "Is everyone out of the building or away from the danger?", "everyone_out",
             yes=True, no=False),
    Question("situation_open", "Can you briefly tell me what is happening?", "situation", "open",
             yesno_fallback="needs_help"),
    Question("situation_detail", "Please go ahead and tell me briefly what is happening.", "situation", "open"),
    Question("after_reject", "What additional assistance or information do you need?", None, "open"),
    Question("after_reject_detail", "Please tell me briefly what else you need.", None, "open"),
    Question("completion", COMPLETION_QUESTION, None, "yesno"),
]}

GREETING = "Emergency assistance. I am listening. Tell me what is happening."
CLOSING_ACCEPTED = ("Thank you. I have saved the information for a human operator to review. "
                    "If anything changes, call again. Goodbye.")
UNCLEAR_PREFIX = "Sorry, I didn't catch that."
# 15 Nov 2026: a caller who keeps making sound (heavy breathing, crying) but no clear words may be unable to speak.
# After SILENT_CALLER_AFTER unclear turns in a row the agent stops asking them to repeat and says this instead.
SILENT_CALLER_AFTER = 3
SILENT_CALLER = ("If you cannot speak, stay on the line. Make any sound, like tapping the phone, if you need help. "
                 "I am still listening.")
SILENT_CALLER_AGAIN = "I am still listening. Make any sound if you need help."
YESNO_HINT = "You can just answer yes or no."
SILENCE_REPROMPT = "Are you still there? If you cannot talk, you can just say yes or no."
SILENCE_HINT = "If you are unable to speak, make any sound, like tapping the phone, and I will keep listening."
SILENCE_REVIEW = "I am still listening. I have marked this conversation for a human operator to review."
MIC_FAILURE = "I cannot hear you because of a microphone problem. This conversation has been flagged for review."

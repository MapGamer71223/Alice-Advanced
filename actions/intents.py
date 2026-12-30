"""Deterministic fast-path for clear commands: "open youtube" needs no LLM. Ambiguous => None => LLM decides."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from actions.builtin import normalize_url

_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty five": 45,
              "sixty": 60, "half an": 0.5, "half a": 0.5}
_UNIT_MIN = {"second": 1 / 60, "sec": 1 / 60, "minute": 1, "min": 1, "hour": 60, "hr": 60}


@dataclass
class IntentMatch:
    tool: str
    args: dict


def normalize(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower().strip())
    t = re.sub(r"^(?:hey |hi |ok |okay |yo )?alice[,.! ]+", "", t)
    t = re.sub(r"^(?:please |hey |ok |okay |and |also )+", "", t)
    t = re.sub(r"^(?:can|could|would|will) you (?:please |kindly )?", "", t)
    t = re.sub(r"^i (?:want|need|would like) (?:you )?to ", "", t)
    t = re.sub(r"(?:,? (?:for me|please|alice|now|thanks|thank you))+[.!?]*$", "", t)
    return t.strip(" .!?,")


def _to_minutes(num: str, unit: str) -> Optional[float]:
    num = num.strip()
    try:
        n = float(num)
    except ValueError:
        n = _NUM_WORDS.get(num)
    if n is None:
        return None
    return (n * _UNIT_MIN.get(unit.rstrip("s"), 0)) or None


class IntentRouter:
    def __init__(self, registry):
        self.registry = registry

    def route(self, text: str) -> Optional[IntentMatch]:
        t = normalize(text)
        if re.fullmatch(r"good morning|(?:give me |read )?(?:my |the )?(?:daily|morning) briefing|what(?:'s| is) on my agenda(?: today)?", t):
            return IntentMatch("daily_briefing", {})
        if re.fullmatch(r"(?:list|show|read) (?:me )?(?:my )?reminders|what are my reminders", t):
            return IntentMatch("list_reminders", {})
        if m := re.fullmatch(r"cancel reminder (?:number |#)?(\d+|[a-z]+)", t):
            number = int(m[1]) if m[1].isdigit() else _NUM_WORDS.get(m[1])
            if number:
                return IntentMatch("cancel_reminder", {"reminder_id": number})
        clock = r"(?:(?:today|tomorrow|every day) )?at \d{1,2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?"
        if m := re.fullmatch(rf"remind me ({clock}) to (.+)", t):
            return IntentMatch("set_reminder", {"when": m[1], "label": m[2]})
        if m := re.fullmatch(rf"remind me to (.+?) ({clock})", t):
            return IntentMatch("set_reminder", {"when": m[2], "label": m[1]})
        if not t or (len(t.split()) > 14 and not t.startswith(("remember", "remind me", "forget"))):
            return None

        if re.fullmatch(r"(?:what(?:'s| is)? (?:the )?(?:current )?time(?: is it)?(?: now)?|what time is it|tell me the time|"
                        r"what(?:'s| is)? (?:the |today's )?date(?: today)?|what day is it(?: today)?|what(?:'s| is) today's date)", t):
            return IntentMatch("get_time", {})

        if re.fullmatch(r"(?:(?:check|show|tell me|what(?:'s| is)) (?:my |the )?)?(?:pc|computer|system|cpu|ram|memory|battery)(?: doing| usage| level| status)?|"
                        r"how(?:'s| is) (?:my )?(?:pc|computer|system|cpu|ram|memory|battery)(?: doing| status)?", t):
            return IntentMatch("system_status", {})

        if m := re.fullmatch(r"(?:set|start|create) (?:a |an )?(?:timer|alarm)(?: (?:for|of))? (half an?|[a-z]+(?: [a-z]+)?|[\d.]+) ?(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?: (?:called|named|for) (.+))?", t):
            mins = _to_minutes(m.group(1), m.group(2))
            if mins:
                return IntentMatch("set_timer", {"minutes": mins, "label": m.group(3) or ""})
        if m := re.fullmatch(r"remind me in ([\d.]+|[a-z]+) ?(seconds?|minutes?|mins?|hours?|hrs?) to (.+)", t):
            mins = _to_minutes(m.group(1), m.group(2))
            if mins:
                return IntentMatch("set_reminder", {"when": f"in {mins} minutes", "label": m.group(3)})

        if m := re.fullmatch(r"remember(?: that)? (.{3,300})", t):
            return IntentMatch("remember", {"text": m.group(1)})
        if m := re.fullmatch(r"forget(?: that| about)? (.{3,200})", t):
            return IntentMatch("forget", {"text": m.group(1)})

        if m := re.fullmatch(r"(?:search|look up|google)(?: for)? (.+?) on (google|youtube|wikipedia|github|maps)", t):
            return IntentMatch("web_search", {"query": m.group(1), "site": m.group(2)})
        if m := re.fullmatch(r"search (youtube|google|wikipedia|github|maps)(?: for)? (.+)", t):
            return IntentMatch("web_search", {"query": m.group(2), "site": m.group(1)})
        if m := re.fullmatch(r"(?:search for|search|look up|google) (.+)", t):
            return IntentMatch("web_search", {"query": m.group(1), "site": "google"})

        if m := re.fullmatch(r"(?:open|launch|start|run|go to|take me to|pull up) (.+)", t):
            target = m.group(1)
            if self.registry.launcher.resolve(target):
                return IntentMatch("open_app", {"name": target})
            if normalize_url(target):
                return IntentMatch("open_website", {"target": target})
        return None

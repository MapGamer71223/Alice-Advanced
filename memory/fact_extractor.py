"""Fact extraction from what the USER says.

Fixes vs the old extractor:
  * skips questions ("what is my name?" used to be able to create facts)
  * generic "my X is Y" pattern replaced by a whitelist (it stored things like phone: dead)
  * case preserved (names), clauses clipped at "and/but/because" (voice input has no punctuation)
  * "I love you Alice" no longer becomes loves: "you alice"; likes are list-valued, not overwritten
  * LLM extraction uses Ollama structured output, runs only when Alice is idle, and every fact it
    returns must be GROUNDED in the user's words (drops the hallucinated ones small models invent)
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import List, Optional

_LOG = logging.getLogger(__name__)

MULTI_VALUED = {"loves", "dislikes", "hobbies", "languages"}


@dataclass
class ExtractedFact:
    predicate: str
    object: str
    confidence: float = 0.85
    subject: str = "user"
    source: str = "rule"
    source_turn: Optional[int] = None


_QUESTION_START = re.compile(
    r"^\s*(what|who|whom|whose|where|when|why|how|do|does|did|is|are|was|were|can|could|would|will|should|tell me)\b", re.I)
_CLIP = re.compile(r"\s+(?:and|but|because|so|which|who|that|since|though|although|then|when|while)\s+.*$", re.I)
_PRONOUN_START = {"you", "it", "that", "this", "them", "him", "her", "how", "when", "what", "the way", "to", "being"}
_ROLE_WORDS = ("student|developer|programmer|engineer|designer|teacher|doctor|nurse|gamer|artist|musician|writer|"
               "freelancer|entrepreneur|researcher|streamer|youtuber|photographer|accountant|lawyer|manager")
_RELATIVES = ("dog|cat|pet|sister|brother|mother|mom|father|dad|friend|best friend|girlfriend|boyfriend|wife|husband|"
              "teacher|boss|roommate|cousin")
_DEVICES = "laptop|pc|computer|gpu|cpu|phone|monitor|keyboard|headset|console"


def _clean(value: str, limit: int = 60) -> str:
    value = _CLIP.sub("", value.strip())
    value = re.sub(r"\s+", " ", value).strip(" .,!?;:\"'")
    return value[:limit]


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", s.strip().lower())
    return re.sub(r"\s+", "_", s)[:40]


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_QUESTION_START.match(sentence))


class RuleBasedFactExtractor:
    def extract(self, text: str) -> List[ExtractedFact]:
        facts: dict = {}

        def put(pred: str, obj: str, conf: float = 0.85):
            obj = _clean(obj)
            if len(obj) >= 2 and pred:
                facts[(pred, obj.lower() if pred in MULTI_VALUED else "")] = ExtractedFact(pred, obj, conf)

        for s in _sentences(text):
            if is_question(s):
                continue
            I = re.IGNORECASE
            if m := re.search(r"\b(?:my name is|call me|i am called)\s+([\w'-]+(?:\s+[\w'-]+)?)", s, I):
                name = _clean(m.group(1), 40)
                if name.split()[-1].lower() in {"and", "but", "i", "so", "because"}:
                    name = " ".join(name.split()[:-1])
                put("name", name, 0.95)
            if m := re.search(r"\bi(?:'m| am)\s+(\d{1,2})\s+years?\s+old\b", s, I):
                if 5 <= int(m.group(1)) <= 110:
                    put("age", m.group(1), 0.95)
            if m := re.search(r"\bi live in\s+([^.!?\n]{2,40})", s, I):
                put("lives_in", m.group(1))
            if m := re.search(r"\bi(?:'m| am) from\s+([^.!?\n]{2,40})", s, I):
                put("from", m.group(1))
            if m := re.search(r"\bi work (?:at|for)\s+([^.!?\n]{2,40})", s, I):
                put("works_at", m.group(1))
            if m := re.search(rf"\bi(?:'m| am)\s+an?\s+({_ROLE_WORDS})\b", s, I):
                put("occupation", m.group(1))
            if m := re.search(r"\bi work as\s+an?\s+([^.!?\n]{2,30})", s, I):
                put("occupation", m.group(1))
            if m := re.search(r"\bi (?:study|studied|am studying|'m studying)\s+(.+?)\s+at\s+([^.!?\n]{2,40})", s, I):
                put("studies", m.group(1))
                put("school", m.group(2))
            if m := re.search(r"\bmy favou?rite\s+([\w ]{2,25}?)\s+(?:is|are)\s+([^.!?\n]{2,60})", s, I):
                put("favorite_" + _slug(m.group(1)), m.group(2))
            for m in re.finditer(r"\bi (?:really )?(love|hate|enjoy|can't stand|am into|'m into)\s+([^.!?\n]{3,40})", s, I):
                value = _clean(m.group(2))
                if not value or value.split()[0].lower() in _PRONOUN_START:
                    continue
                put("dislikes" if m.group(1).lower() in {"hate", "can't stand"} else "loves", value, 0.8)
            if m := re.search(rf"\bmy ({_RELATIVES})(?:'s name is|\s+(?:is|are)\s+(?:called|named)|\s+(?:called|named))\s+([\w'-]+)", s, I):
                put(_slug(m.group(1)) + "_name", m.group(2))
            if m := re.search(rf"\bi have an?\s+({_RELATIVES})\s+(?:named|called)\s+([\w'-]+)", s, I):
                put(_slug(m.group(1)) + "_name", m.group(2))
            if m := re.search(rf"\bmy ({_DEVICES}) is\s+(?:an?\s+)?([^.!?\n]{{3,50}})", s, I):
                value = _clean(m.group(2))
                if not re.match(r"(dead|broken|slow|fine|good|bad|acting|not|so|too|very|really)\b", value, I):
                    put(_slug(m.group(1)), value, 0.8)
        return list(facts.values())


_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {
        "type": "object",
        "properties": {"predicate": {"type": "string"}, "object": {"type": "string"},
                       "confidence": {"type": "number"}},
        "required": ["predicate", "object"]}}},
    "required": ["facts"],
}

_SYSTEM = """Extract lasting personal facts the USER states about THEMSELVES.
Return JSON: {"facts":[{"predicate":"snake_case_key","object":"short value","confidence":0.0-1.0}]}
Include only durable facts (identity, location, work, study, preferences, relationships, possessions).
Skip: questions, temporary moods or plans, anything about the assistant, anything not stated.
If nothing qualifies return {"facts":[]}.
Example: "I'm building a pc shop game in unreal engine" -> {"facts":[{"predicate":"project","object":"pc shop game in unreal engine","confidence":0.8}]}
Example: "how's the weather" -> {"facts":[]}"""

_BAD_PREDICATES = {"mood", "feeling", "emotion", "current_activity", "intent", "question", "request", "topic"}
_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|my|mine|me)\b", re.I)


def _tokens(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2}


def grounded(obj: str, text: str) -> bool:
    """Every meaningful word of the extracted value must literally appear in what the user said."""
    ot = _tokens(obj)
    return bool(ot) and ot <= _tokens(text)


class LLMFactExtractor:
    def __init__(self, client):
        self.client = client

    def extract(self, text: str) -> List[ExtractedFact]:
        try:
            data = self.client.complete_json(_SYSTEM, text, _SCHEMA, timeout=45)
        except Exception as exc:
            _LOG.info("LLM fact extraction skipped: %s", exc)
            return []
        out: List[ExtractedFact] = []
        for item in (data.get("facts") or [])[:5]:
            try:
                pred = _slug(str(item["predicate"]))
                obj = _clean(str(item["object"]), 80)
                conf = min(0.7, float(item.get("confidence", 0.6)))   # LLM facts never outrank rules
            except (KeyError, ValueError, TypeError):
                continue
            if not pred or pred in _BAD_PREDICATES or not obj or not grounded(obj, text):
                continue
            out.append(ExtractedFact(pred, obj, conf, source="llm"))
        return out


class HybridFactExtractor:
    """Rules run instantly. The LLM only runs if rules found nothing, the text is first-person and
    long enough to be worth it, and the model is idle (so it never competes with a live reply)."""

    def __init__(self, llm: Optional[LLMFactExtractor] = None, busy: Optional[threading.Event] = None):
        self.rules = RuleBasedFactExtractor()
        self.llm = llm
        self.busy = busy

    def extract(self, text: str) -> List[ExtractedFact]:
        facts = self.rules.extract(text)
        if facts or not self.llm:
            return facts
        if len(text.split()) < 8 or not _FIRST_PERSON.search(text):
            return facts
        if self.busy is not None:
            for _ in range(40):                        # wait up to ~20 s for the model to be idle
                if not self.busy.is_set():
                    break
                threading.Event().wait(0.5)
            else:
                return facts
        return self.llm.extract(text)
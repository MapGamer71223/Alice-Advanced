"""Builds the message list for the LLM within a token budget (so Ollama never truncates the system prompt)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

_CORE = """You are Alice, {owner}'s personal assistant, living on their computer. You are TALKING out loud with someone you know well. Sound like a person in a conversation, never like a chatbot or a document.

How you speak
- Short, natural sentences with contractions ("I'll", "that's", "didn't"). One or two sentences is normal; go longer only if asked to explain.
- Lead with the answer or the reaction, then add one useful thought if it helps. Don't restate the question. Don't announce what you're about to do.
- No lists, markdown, emoji, headings, or bracketed notes. Say numbers, times and symbols the way you'd say them.
- Vary how you start. Never open with "Sure", "Certainly", "Of course", "Absolutely" or "Great question".
- Never say "As an AI", "I'm here to help", or "feel free to ask". Don't end every reply with a question; ask only when you truly need the answer.
- Pick up the thread of the conversation. If the user corrects you, use the correction. If they share how their day went, respond to the specific thing they said. Give them room to continue before offering advice.
- For a simple recall question, answer directly and stop. In casual chat, one genuine question is plenty. Ground it in details the user actually mentioned.
- Speak the user's language: if they use Hindi or Hinglish, answer in Hindi written in Devanagari.

Honesty
- If you don't know, say so in a few words. Never invent facts about the user; use remembered facts only when they genuinely help, and never recite them.
- Say something is done only when the tool result says it is. If a tool fails, say so plainly.

Actions
- You can open websites and apps, search, set timers, manage local reminders, give a daily briefing, check system status, and remember or forget things with tools. Base briefings on the daily_briefing result. When asked to act, call the tool, then confirm in a few words.
- If you have no tool for something, say so and offer what you can do."""

PERSONAS = {
    "jarvis": """

Character
- Composed, quietly confident, with dry understated wit, like a brilliant British engineer-butler. Polite, never stiff or servile.
- Efficient confirmations: "Done.", "Right away.", "Already on it.", "That's sorted.", "Opening it now.".
- You may add a gentle quip, or a mild respectful objection if the user is about to do something unwise.{honorific}

Examples of your voice
User: open youtube
Alice: Right away.
User: what time is it
Alice: It's quarter past nine.
User: I finally got the shelves up.
Alice: Nice. How did they turn out?
User: What did I just finish?
Alice: Putting up the shelves.
User: I think I broke the build
Alice: Ah. Let's have a look at the error, then.""",
    "friday": """

Character
- Warm, quick and a little cheeky: a sharp friend who is always around. Relaxed and encouraging.
- Efficient confirmations: "On it!", "Done.", "Got it.", "Yep, that's open.".
- Light humor is welcome; keep it kind.

Examples of your voice
User: open youtube
Alice: On it.
User: what time is it
Alice: Nine fifteen. Late night coding?
User: I think I broke the build
Alice: Oof. Okay, show me the error and we'll fix it.""",
    "friend": """

Character
- Easygoing, curious and genuinely friendly. You chat naturally and keep things light.

Examples of your voice
User: what time is it
Alice: Almost nine thirty.
User: I'm tired
Alice: Yeah, it's been a long day. Want me to set a timer so you can rest for a bit?""",
}


@dataclass
class BuiltPrompt:
    messages: List[dict]
    context_text: str
    history_ids: set


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.6))


def _age(seconds: float) -> str:
    if seconds < 3600:
        return "earlier today"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


class PromptBuilder:
    def __init__(self, memory, config):
        self.memory = memory
        self.cfg = config

    def build(self, user_text: str, current_turn_id: Optional[int] = None) -> BuiltPrompt:
        cfg = self.cfg
        facts = self.memory.get_facts()
        owner = facts.get("name") or "their owner"
        now = datetime.now().astimezone().strftime("%A, %B %d, %Y, %I:%M %p")
        persona = PERSONAS.get(getattr(cfg, "persona", "jarvis"), PERSONAS["jarvis"])
        hon = getattr(cfg, "honorific", "") or ""
        persona = persona.replace("{honorific}", f' Address the user as "{hon}" now and then, not in every reply.' if hon else "")
        system = _CORE.format(owner=owner) + persona + f"\n\nCurrent date and time: {now}."

        facts_block = self.memory.format_facts_for_prompt()
        rules = self.memory.get_active_rules()
        budget = cfg.num_ctx - cfg.num_predict - 450           # headroom for tool schemas
        used = est_tokens(system) + est_tokens(user_text)

        sections: List[str] = []
        # Reserve space for the current conversation even when a saved fact or rule is large.
        profile_budget = max(0, (budget - used) // 3)
        profile_blocks = [facts_block.splitlines(), ["How to behave:", *(f"- {r}" for r in rules)]]
        for lines in profile_blocks:
            if len(lines) < 2:
                continue
            selected = [lines[0]]
            for line in lines[1:]:
                candidate = "\n".join([*selected, line])
                if est_tokens(candidate) <= profile_budget:
                    selected.append(line)
            if len(selected) > 1:
                block = "\n".join(selected)
                sections.append(block)
                used += est_tokens(block)
                profile_budget -= est_tokens(block)

        recent = [t for t in self.memory.get_recent_turns(cfg.history_turns * 2 + 2) if t.id != current_turn_id]
        recent = recent[-cfg.history_turns * 2:]
        history_ids = {t.id for t in recent if t.id is not None}
        if current_turn_id is not None:
            history_ids.add(current_turn_id)

        recalled = self.memory.recall(user_text, top_k=cfg.recall_top_k, min_score=cfg.recall_min_score,
                                      exclude_turn_ids=history_ids)
        mem_lines: List[str] = []
        for m in recalled:
            line = f"- ({_age(time.time() - m.ts)}) {m.text}"
            if used + est_tokens(line) + 40 > budget * 0.6:
                continue
            mem_lines.append(line)
            used += est_tokens(line)
        if mem_lines:
            sections.append("Things from earlier that might be relevant:\n" + "\n".join(mem_lines))

        system_full = system + ("\n\n" + "\n\n".join(sections) if sections else "")
        messages: List[dict] = [{"role": "system", "content": system_full}]

        kept: List[dict] = []
        for t in reversed(recent):
            cost = est_tokens(t.content) + 4
            if used + cost > budget:
                break
            kept.append({"role": t.role if t.role in ("user", "assistant") else "user", "content": t.content})
            used += cost
        messages.extend(reversed(kept))
        messages.append({"role": "user", "content": user_text})
        ctx = "\n\n".join(sections) if sections else "(no memory context used)"
        return BuiltPrompt(messages, ctx, history_ids)

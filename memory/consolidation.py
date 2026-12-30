"""Turn finished conversations into episodic memories (short LLM summary), at next start-up, never on quit."""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

_LOG = logging.getLogger(__name__)

_SCHEMA = {"type": "object",
           "properties": {"summary": {"type": "string"}, "importance": {"type": "number"}, "mood": {"type": "string"}},
           "required": ["summary"]}
_SYSTEM = ("Summarise this conversation between a user and their assistant Alice in one to three plain sentences, "
           "third person ('The user asked...'). Keep concrete details worth remembering (projects, decisions, "
           "preferences, plans). Do not add anything that isn't in the text. "
           'Return JSON: {"summary": "...", "importance": 0.0-1.0, "mood": "one word"}.')


def _transcript(turns, limit: int = 3500) -> str:
    return "\n".join(f"{'User' if t.role == 'user' else 'Alice'}: {t.content}" for t in turns)[-limit:]


def summarize_pending(memory, client, max_sessions: int = 3, stop: Optional[threading.Event] = None) -> int:
    done = 0
    for sid in memory.sessions_needing_summary()[:max_sessions]:
        if stop is not None and stop.is_set():
            break
        while client.busy.is_set():
            if stop is not None and stop.is_set():
                return done
            time.sleep(0.5)
        turns = memory.session_turns(sid)
        try:
            data = client.complete_json(_SYSTEM, _transcript(turns), _SCHEMA, timeout=90)
        except Exception as exc:
            _LOG.info("Episode summary postponed: %s", exc)
            break
        summary = str(data.get("summary", "")).strip()
        if not 15 <= len(summary) <= 600:
            continue
        try:
            imp = max(0.2, min(1.0, float(data.get("importance", 0.5))))
        except (TypeError, ValueError):
            imp = 0.5
        memory.save_episode(summary, imp, str(data.get("mood") or "")[:20] or None, session_id=sid,
                            ts_start=turns[0].ts, ts_end=turns[-1].ts)
        done += 1
    return done

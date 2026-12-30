"""AIPipeline: one user message in -> streamed reply (+ sentences for TTS, + tool calls) out.

Key behaviours
  * ONE entry point (submit). The old code had two paths that both fired for voice input, so every
    spoken request ran the LLM twice (your DB shows the same utterance saved twice, 22 ms apart).
  * memory recall / prompt building happen in the worker thread, not on the GUI thread
  * fast-path intents ("open youtube") skip the LLM entirely
  * tool-calling loop (max N rounds) for everything else, when the model supports tools
  * replies are split into sentences while streaming so TTS can start speaking after the first one
  * errors surface as `error` + `response_done` (UI never soft-locks) and are never stored in memory
  * cancelling (new message, Stop button, quit) closes the HTTP stream and keeps the thread alive
    until it really finishes (no "QThread destroyed while running")
"""
from __future__ import annotations

import logging
import re
import threading
from typing import List, Optional

from PyQt5.QtCore import QObject, QThread, pyqtSignal

from ai.ollama_client import OllamaError
from ai.prompt_builder import PromptBuilder

_LOG = logging.getLogger(__name__)

_ABBREV = ("dr.", "mr.", "mrs.", "ms.", "e.g.", "i.e.", "vs.", "prof.", "st.")


class SentenceSplitter:
    """Incrementally cuts streamed text into speakable sentences."""
    _BOUNDARY = re.compile(r"""(?<=[.!?…])["')\]]*\s+|\n+""")
    _CLAUSE = re.compile(r"(?<=[,;:—])\s+")

    def __init__(self, min_len: int = 12, first_clause: bool = False, first_clause_min: int = 34):
        self.buf = ""
        self.min_len = min_len
        self.first_clause, self.first_clause_min = first_clause, first_clause_min   # split the FIRST chunk at a comma
        self._emitted = False

    def push(self, text: str) -> List[str]:
        self.buf += text
        out: List[str] = []
        start = 0
        for m in self._BOUNDARY.finditer(self.buf):
            seg = self.buf[start:m.end()].strip()
            if len(seg) < self.min_len or seg.lower().endswith(_ABBREV):
                continue
            out.append(seg)
            self._emitted = True
            start = m.end()
        self.buf = self.buf[start:]
        if self.first_clause and not self._emitted and not out:
            m = self._CLAUSE.search(self.buf, self.first_clause_min)   # a long first sentence: start speaking at the first comma
            if m and not self.buf[:m.start()].lower().endswith(_ABBREV):
                out.append(self.buf[:m.end()].strip())
                self.buf = self.buf[m.end():]
                self._emitted = True
        return out

    def flush(self) -> List[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


class LeadFilter:
    """Strips canned openers ('Certainly!', 'Of course!') from the start of a reply, in code."""
    _FILLER = re.compile(r"^\s*(?:certainly|of course|sure thing|sure|absolutely|great question|no problem)[!,.]\s*", re.I)

    def __init__(self):
        self.buf = ""
        self.done = False

    def _clean(self, text: str, keep_if_only_filler: bool) -> str:
        cleaned = self._FILLER.sub("", text, count=1)
        if cleaned == text:
            return text
        if not cleaned.strip():
            return text if keep_if_only_filler else ""      # a reply that is ONLY "Sure!" is kept
        return cleaned[:1].upper() + cleaned[1:]

    def feed(self, piece: str) -> str:
        if self.done:
            return piece
        self.buf += piece
        if len(self.buf) >= 24 or re.search(r"[.!?\n]\s", self.buf):
            self.done = True
            out, self.buf = self._clean(self.buf, keep_if_only_filler=False), ""
            return out
        return ""

    def flush(self) -> str:
        out = self._clean(self.buf, keep_if_only_filler=True) if self.buf else ""
        self.buf, self.done = "", True
        return out


_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def speech_clean(text: str) -> str:
    """Make LLM text safe to read aloud (no 'asterisk asterisk', no code, no emoji)."""
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^[#>\-\*\s]+(?=\S)", "", text, flags=re.M)
    text = re.sub(r"[*_~]{1,3}", "", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class AIWorker(QThread):
    chunk = pyqtSignal(str)
    sentence = pyqtSignal(str)
    tool_used = pyqtSignal(str, str)
    context = pyqtSignal(str)
    state = pyqtSignal(str)
    completed = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, pipe: "AIPipeline", text: str, turn_id: Optional[int], speak: bool):
        super().__init__()
        self.pipe, self.text, self.turn_id, self.speak = pipe, text, turn_id, speak
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    # -- helpers -----------------------------------------------------------
    def _emit_text(self, piece: str, lead: LeadFilter, splitter: SentenceSplitter, collected: list):
        piece = lead.feed(piece)
        if piece:
            collected.append(piece)
            self.chunk.emit(piece)
            if self.speak:
                for s in splitter.push(piece):
                    clean = speech_clean(s)
                    if clean:
                        from voice.latency import TRACKER
                        if TRACKER.current and "first_clause" not in TRACKER.current.marks:
                            TRACKER.mark("first_clause")
                        self.sentence.emit(clean)

    def run(self):
        p = self.pipe
        client = p.client
        client.busy.set()
        collected: List[str] = []
        lead, splitter = LeadFilter(), SentenceSplitter(first_clause=True, first_clause_min=20)
        from voice.latency import TRACKER
        try:
            self.state.emit("thinking")
            match = p.router.route(self.text) if p.router else None
            if match is not None:                                         # ── fast path, no LLM
                result = p.registry.execute(match.tool, match.args)
                self.tool_used.emit(match.tool, result)
                self._emit_text(result + " ", lead, splitter, collected)
            else:
                TRACKER.mark("prompt_start")
                built = p.builder.build(self.text, current_turn_id=self.turn_id)
                TRACKER.mark("prompt_done")
                self.context.emit(built.context_text)
                messages = built.messages
                use_tools = bool(p.registry) and client.supports_tools()
                tools = p.registry.schemas() if use_tools else None
                TRACKER.mark("llm_start")
                got_first = False
                for round_no in range(p.cfg.max_tool_rounds + 1):
                    calls: list = []
                    round_text: List[str] = []
                    allow_tools = tools if round_no < p.cfg.max_tool_rounds else None
                    for ev in client.chat_stream(messages, allow_tools, self.cancel_event):
                        if self.cancel_event.is_set():
                            return
                        if ev.kind == "content":
                            if not got_first:
                                got_first = True
                                TRACKER.mark("llm_first_token")
                            if not collected:
                                self.state.emit("speaking")
                            round_text.append(ev.text)
                            self._emit_text(ev.text, lead, splitter, collected)
                        elif ev.kind == "tool_calls":
                            calls = ev.tool_calls
                    if self.cancel_event.is_set():
                        return
                    if not calls:
                        break
                    messages.append({"role": "assistant", "content": "".join(round_text), "tool_calls": calls})
                    for call in calls:
                        fn = call.get("function", {})
                        name, args = fn.get("name", ""), fn.get("arguments") or {}
                        result = p.registry.execute(name, args)
                        self.tool_used.emit(name, result)
                        messages.append({"role": "tool", "tool_name": name, "content": result})
                TRACKER.mark("llm_done")
            tail = lead.flush()
            if tail:
                collected.append(tail)
                self.chunk.emit(tail)
                if self.speak:
                    for s in splitter.push(tail):
                        clean = speech_clean(s)
                        if clean:
                            self.sentence.emit(clean)
            if self.speak:
                for s in splitter.flush():
                    clean = speech_clean(s)
                    if clean:
                        self.sentence.emit(clean)
            if not self.cancel_event.is_set():
                self.completed.emit("".join(collected).strip())
        except OllamaError as exc:
            if not self.cancel_event.is_set():
                self.failed.emit(str(exc))
        except Exception as exc:
            _LOG.exception("AI worker crashed")
            if not self.cancel_event.is_set():
                self.failed.emit(f"Something went wrong: {exc}")
        finally:
            client.busy.clear()


class AIPipeline(QObject):
    chunk_ready = pyqtSignal(str)
    sentence_ready = pyqtSignal(str)
    response_text = pyqtSignal(str)
    response_done = pyqtSignal()
    error = pyqtSignal(str)
    state_changed = pyqtSignal(str)          # idle | thinking | speaking
    context_built = pyqtSignal(str)
    tool_used = pyqtSignal(str, str)

    def __init__(self, memory, builder: PromptBuilder, client, registry, router, config):
        super().__init__()
        self.memory, self.builder, self.client = memory, builder, client
        self.registry, self.router, self.cfg = registry, router, config
        self._current: Optional[AIWorker] = None
        self._old: List[AIWorker] = []

    @property
    def active(self) -> bool:
        return self._current is not None

    def submit(self, text: str, speak: bool = False) -> None:
        text = text.strip()
        if not text:
            return
        self._cancel_current(emit_done=False)
        turn = self.memory.add_turn("user", text)
        worker = AIWorker(self, text, turn.id, speak)
        self._current = worker
        worker.chunk.connect(lambda s, w=worker: self._if_current(w, self.chunk_ready, s))
        worker.sentence.connect(lambda s, w=worker: self._if_current(w, self.sentence_ready, s))
        worker.tool_used.connect(lambda n, r, w=worker: self._if_current(w, self.tool_used, n, r))
        worker.context.connect(lambda s, w=worker: self._if_current(w, self.context_built, s))
        worker.state.connect(lambda s, w=worker: self._if_current(w, self.state_changed, s))
        worker.completed.connect(lambda t, w=worker: self._on_completed(w, t))
        worker.failed.connect(lambda m, w=worker: self._on_failed(w, m))
        worker.finished.connect(lambda w=worker: self._reap(w))
        worker.start()

    def cancel(self) -> None:
        """Stop generating now (Stop button / barge-in)."""
        self._cancel_current(emit_done=True)

    def stop(self) -> None:
        self._cancel_current(emit_done=False)
        for w in list(self._old):
            w.wait(2000)

    # -- internals ---------------------------------------------------------
    def _if_current(self, worker, signal, *args):
        if worker is self._current:
            signal.emit(*args)

    def _cancel_current(self, emit_done: bool):
        w = self._current
        if w is None:
            return
        w.cancel()
        self._current = None
        if w.isRunning():
            self._old.append(w)
        if emit_done:
            self.state_changed.emit("idle")
            self.response_done.emit()

    def _reap(self, worker):
        if worker in self._old:
            self._old.remove(worker)
        worker.deleteLater()

    def _on_completed(self, worker, text: str):
        if worker is not self._current:
            return
        self._current = None
        if text:
            self.memory.add_turn("assistant", text)
            self.response_text.emit(text)
        self.state_changed.emit("idle")
        self.response_done.emit()

    def _on_failed(self, worker, message: str):
        if worker is not self._current:
            return
        self._current = None
        _LOG.error("AI error: %s", message)
        self.error.emit(message)
        self.state_changed.emit("idle")
        self.response_done.emit()

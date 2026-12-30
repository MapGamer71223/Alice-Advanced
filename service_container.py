"""Wires everything together.

Single rule: user input (typed OR spoken) enters through `handle_user_input` exactly once.
The UI only *listens* to `user_message`; it never submits to the pipeline itself.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from actions.builtin import build_default_registry
from actions.intents import IntentRouter
from ai.ollama_client import OllamaClient, OllamaError
from ai.pipeline import AIPipeline
from ai.prompt_builder import PromptBuilder
from config import Config, load_config, save_config, validate_config
from memory.consolidation import summarize_pending
from memory.fact_extractor import HybridFactExtractor, LLMFactExtractor
from memory.memory_system import MemorySystem

_LOG = logging.getLogger(__name__)


class BackgroundLLM:
    """Housekeeping LLM: tiny CPU model if installed, otherwise the main model (when it is idle)."""

    def __init__(self, small, main):
        self.small, self.main = small, main
        self.busy = main.busy                  # housekeeping waits while a live reply is generating

    def complete_json(self, system, user, schema, timeout=60.0):
        try:
            return self.small.complete_json(system, user, schema, timeout=max(timeout, 90.0))
        except OllamaError as exc:
            _LOG.info("small background model unavailable (%s); using main model", exc)
            return self.main.complete_json(system, user, schema, timeout=timeout)


class ServiceContainer(QObject):
    user_message = pyqtSignal(str, str)       # text, source ("typed" | "voice")
    status_changed = pyqtSignal(str)          # short human-readable status line
    llm_status = pyqtSignal(bool, str)        # online?, model name or error text
    notification = pyqtSignal(str)
    _timer_fired = pyqtSignal(str)

    def __init__(self, config: Optional[Config] = None, client=None, voice=None, embedder=None):
        super().__init__()
        self.cfg = config or load_config()
        self.client = client or OllamaClient(self.cfg)
        self._stop_evt = threading.Event()
        small = OllamaClient(self.cfg, background=True) if isinstance(self.client, OllamaClient) else None
        self.bg_llm = BackgroundLLM(small, self.client) if small else self.client

        extractor = None
        if self.cfg.llm_fact_extraction:
            extractor = HybridFactExtractor(LLMFactExtractor(self.bg_llm), busy=self.client.busy)
        else:
            extractor = HybridFactExtractor()
        self.memory = MemorySystem(self.cfg, embedder=embedder, fact_extractor=extractor)

        self.registry = build_default_registry(self.cfg, self.memory, on_timer=self._timer_fired.emit)
        self.router = IntentRouter(self.registry)
        self.prompt_builder = PromptBuilder(self.memory, self.cfg)
        self.ai_pipeline = AIPipeline(self.memory, self.prompt_builder, self.client,
                                      self.registry, self.router, self.cfg)

        if voice is None:
            from voice.voice_controller import VoiceController
            voice = VoiceController(self.cfg)
        self.voice = voice

        self.speak_typed = self.cfg.speak_replies
        self._last_user_text: str = ""
        self._last_user_source: str = "typed"
        self._llm_online: bool = False
        self._timer_fired.connect(self._on_timer)
        self._reminder_timer = QTimer(self)
        self._reminder_timer.setInterval(1000)
        self._reminder_timer.timeout.connect(self._deliver_reminders)
        self.voice.final_transcript.connect(lambda text: self.handle_user_input(text, "voice"))
        self.ai_pipeline.sentence_ready.connect(self.voice.speak_sentence)
        if hasattr(self.voice, "user_interrupted"):                # she was talked over: stop generating the rest too
            self.voice.user_interrupted.connect(self.ai_pipeline.cancel)
        self.ai_pipeline.error.connect(self._on_ai_error)

    # ── lifecycle ─────────────────────────────────────────────────────────
    def start(self) -> None:
        """Returns immediately; slow things (model checks, warm-up, summaries) happen in the background."""
        threading.Thread(target=self._boot, name="alice-boot", daemon=True).start()
        self.voice.start()
        self._reminder_timer.start()

    def _boot(self):
        try:
            self.status_changed.emit("Connecting to Ollama…")
            for _ in range(40):                           # Ollama can take a while to come up after launch
                if self._stop_evt.is_set():
                    return
                if self.client.is_up():
                    break
                import time as _t; _t.sleep(1)
            model = self.client.model                     # raises OllamaError if down / no models
            self._llm_online = True
            self.llm_status.emit(True, model)
            tools = "tools on" if self.client.supports_tools() else "tools off (fast-path commands only)"
            if self.cfg.preload_llm:
                self.status_changed.emit(f"Loading {model}…")
                self.client.warm()
            self.status_changed.emit(f"Ready · {model} · {tools}")
        except OllamaError as exc:
            _LOG.warning("%s", exc)
            self._llm_online = False
            self.llm_status.emit(False, str(exc))
            self.status_changed.emit(str(exc))
            return
        except Exception:
            _LOG.exception("boot failed")
            return
        if not self.cfg.summarize_on_start:
            return
        try:
            n = summarize_pending(self.memory, self.bg_llm, stop=self._stop_evt)
            if n:
                self.status_changed.emit(f"Summarised {n} earlier conversation(s)")
        except Exception:
            _LOG.exception("episode consolidation failed")

    def stop(self) -> None:
        self._reminder_timer.stop()
        self._stop_evt.set()
        self.ai_pipeline.stop()
        self.voice.stop()
        self.memory.close()

    # ── the one input path ────────────────────────────────────────────────
    def handle_user_input(self, text: str, source: str = "typed") -> None:
        text = text.strip()
        if not text:
            return
        self._last_user_text = text
        self._last_user_source = source
        self.voice.interrupt_tts()                         # barge-in: stop talking when the user speaks/types
        from voice.latency import TRACKER
        if source == "voice":
            if TRACKER.current is None or TRACKER.current.reported:
                TRACKER.new_turn()
            TRACKER.mark("service_ingress")
        else:
            t = TRACKER.new_turn()
            t.mark("service_ingress")
        self.user_message.emit(text, source)
        speak = source == "voice" or self.speak_typed
        if speak and hasattr(self.voice, "turn_started"):
            self.voice.turn_started()                      # arms the short "One moment." if the model is slow
        self.ai_pipeline.submit(text, speak=speak)

    def regenerate_last(self) -> bool:
        """Re-run the last user prompt without duplicating a user bubble in memory."""
        if not self._last_user_text:
            return False
        self.cancel_response()
        speak = self._last_user_source == "voice" or self.speak_typed
        self.ai_pipeline.submit(self._last_user_text, speak=speak)
        return True

    def update_settings(self, updates: dict, persist: bool = True, config_path=None) -> list:
        """Validate, apply live, and optionally persist config.toml updates."""
        from dataclasses import replace

        valid_fields = {f.name for f in __import__("dataclasses").fields(Config)}
        filtered = {k: v for k, v in updates.items() if k in valid_fields}
        candidate = replace(self.cfg, **filtered)
        errors = validate_config(candidate)
        if errors:
            return errors
        if persist:
            save_config(candidate, config_path)
        self.cfg = candidate
        self.speak_typed = candidate.speak_replies
        self.prompt_builder.cfg = candidate
        self.ai_pipeline.cfg = candidate
        if hasattr(self.voice, "cfg"):
            self.voice.cfg = candidate
        self.status_changed.emit(f"Settings saved · persona: {candidate.persona}")
        return []

    def cancel_response(self) -> None:
        self.ai_pipeline.cancel()
        self.voice.interrupt_tts()

    # ── misc ──────────────────────────────────────────────────────────────
    def embedder_mode(self) -> str:
        name = getattr(self.memory._embedder, "name", "loading…")
        if name.startswith("st:"):
            return f"neural ({name[3:]})"
        if "hash" in name:
            return f"hash-fallback ({name})"
        return str(name)

    def stats(self) -> dict:
        import psutil
        c = self.memory.counts()
        try:
            model = self.client._model or "—"
        except Exception:
            model = "—"
        timers = getattr(self.registry, "timers", [])
        active_timers = sum(1 for t in timers if hasattr(t, "is_alive") and t.is_alive())
        return {
            "CPU": f"{psutil.cpu_percent(interval=None):.0f}%",
            "RAM": f"{psutil.virtual_memory().percent:.0f}%",
            "Model": model,
            "Memory": f"{c['turns']}t/{c['facts']}f/{c['episodes']}e",
            "Embedder": self.embedder_mode(),
            "STT": getattr(self.voice, "_stt_status", "—") or "—",
            "TTS": getattr(self.voice, "_tts_status", "—") or "—",
            "Timers": str(active_timers),
        }

    def _deliver_reminders(self):
        for label in self.memory.take_due_reminders(time.time()):
            message = f"Reminder: {label}."
            self.notification.emit(message)
            self.voice.speak_sentence(message)

    def _on_timer(self, label: str):
        msg = f"Your {label} is done." if label != "timer" else "Your timer is done."
        self.notification.emit(msg)
        self.voice.speak_sentence(msg)

    def _on_ai_error(self, message: str):
        self._llm_online = False
        self.status_changed.emit(message)
        self.llm_status.emit(False, message)

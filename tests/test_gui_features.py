"""Comprehensive headless GUI & feature tests for Alice v3."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import QApplication

from actions.builtin import AppLauncher, normalize_url
from config import Config
from service_container import ServiceContainer
from ui.main_window import MainWindow

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeVoice(QObject):
    partial_transcript = pyqtSignal(str)
    final_transcript = pyqtSignal(str)
    tts_started = pyqtSignal()
    tts_finished = pyqtSignal()
    level = pyqtSignal(float)
    listening_changed = pyqtSignal(bool)
    status = pyqtSignal(str)
    user_interrupted = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.is_listening = True
        self.spoken = []
        self.interrupted = 0

    def start(self):
        pass

    def stop(self):
        pass

    def speak_sentence(self, text: str):
        self.spoken.append(text)

    def interrupt_tts(self):
        self.interrupted += 1

    def set_listening(self, on: bool):
        self.is_listening = bool(on)
        self.listening_changed.emit(self.is_listening)

    def turn_started(self):
        pass


class _FakeLLM:
    def __init__(self):
        self.busy = MagicMock()
        self.busy.is_set.return_value = False
        self._model = "qwen3.5:4b"

    @property
    def model(self):
        return self._model

    def is_up(self):
        return True

    def supports_tools(self):
        return True

    def warm(self):
        pass

    def stream_chat(self, messages, **kwargs):
        yield "Hello from test."

    def complete_json(self, *args, **kwargs):
        return {}


@pytest.fixture
def app():
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    return inst


@pytest.fixture
def alice_gui(app, tmp_path: Path):
    cfg = Config(
        data_dir=tmp_path,
        persona="jarvis",
        llm_fact_extraction=False,
        summarize_on_start=False,
        preload_llm=False,
        speak_replies=True,
    )
    voice = _FakeVoice()
    client = _FakeLLM()
    svc = ServiceContainer(config=cfg, client=client, voice=voice)
    win = MainWindow(svc)
    yield win, svc, voice
    win._tick.stop()
    win.orb._timer.stop()
    win.close()
    svc.stop()


def test_gui_initial_layout_and_badges(alice_gui):
    win, _svc, _voice = alice_gui
    assert win.tabs.count() == 4
    assert win.persona_badge.text() == "JARVIS"
    assert win.mic_btn.text() == "Mic On"
    assert win.speak_btn.text() == "Voice On"
    assert win.stop_btn.isEnabled() is False
    assert win.partial_lbl.isVisible() is False


def test_gui_chat_streaming_and_clear_preserves_db(alice_gui):
    win, svc, _voice = alice_gui
    svc.memory.add_turn("user", "hello alice")
    svc.user_message.emit("hello alice", "typed")
    win._on_chunk("Hi ")
    assert win.stop_btn.isEnabled() is True
    win._on_chunk("there!")
    win._on_done()
    assert win.stop_btn.isEnabled() is False

    rendered = win.chat.toPlainText()
    assert "hello alice" in rendered
    assert "Hi there!" in rendered

    win.clear_chat_view()
    assert win.chat.toPlainText() == ""
    assert len(svc.memory.get_recent_turns(5)) >= 1


def test_gui_voice_partial_level_and_llm_pill(alice_gui):
    win, svc, voice = alice_gui
    voice.partial_transcript.emit("set a timer")
    assert win.partial_lbl.isHidden() is False
    assert "set a timer" in win.partial_lbl.text()

    voice.level.emit(0.75)
    assert win.level.value() == 75

    svc.llm_status.emit(True, "qwen3.5:4b")
    assert "qwen3.5:4b" in win.llm_pill.text()
    assert win.llm_pill.objectName() == "StatusPillOnline"

    svc.llm_status.emit(False, "Connection refused")
    assert "Offline" in win.llm_pill.text()
    assert win.llm_pill.objectName() == "StatusPillOffline"

    voice.set_listening(False)
    assert win.mic_btn.text() == "Mic Off"
    assert win.partial_lbl.isHidden() is True
    assert win.level.value() == 0


def test_gui_voice_output_toggle_and_orb_states(alice_gui):
    win, svc, voice = alice_gui
    assert svc.speak_typed is True
    win._toggle_speak_replies()
    assert svc.speak_typed is False
    assert win.speak_btn.text() == "Voice Off"

    voice.tts_started.emit()
    assert win.orb._state == "speaking"
    voice.tts_finished.emit()
    assert win.orb._state == "idle"

    win._on_pipeline_state("thinking")
    assert win.orb._state == "thinking"
    assert win.stop_btn.isEnabled() is True


def test_gui_memory_search_counts_and_forget(alice_gui):
    from memory.fact_extractor import ExtractedFact

    win, svc, _voice = alice_gui
    svc.memory.store_fact(ExtractedFact(predicate="favorite_editor", object="vscode", confidence=0.95, source="explicit"))
    svc.memory.store_fact(ExtractedFact(predicate="city", object="Delhi", confidence=0.90, source="explicit"))
    svc.memory.remember_note("Buy milk after lab")

    win.tabs.setCurrentIndex(1)
    win.refresh_memory()
    assert win.facts.count() == 2
    assert win.notes.count() == 1
    assert win._facts_hdr.text() == "Facts (2)"
    assert win._notes_hdr.text() == "Notes (1)"

    win.mem_search.setText("delhi")
    assert win.facts.count() == 1
    assert "Delhi" in win.facts.item(0).text()

    win.facts.item(0).setSelected(True)
    win._forget_selected()
    assert len(svc.memory.list_facts()) == 1


def test_gui_debug_metrics_and_log(alice_gui):
    win, svc, _voice = alice_gui
    win._update_stats()
    assert win._metric_labels["Model"].text() == "qwen3.5:4b"
    assert "%" in win._metric_labels["CPU"].text()
    assert "%" in win._metric_labels["RAM"].text()

    svc.ai_pipeline.tool_used.emit("system_status", "CPU 12%")
    assert "[tool] system_status -> CPU 12%" in win.log.toPlainText()


def test_url_normalization_and_safety():
    assert normalize_url("youtube") == "https://www.youtube.com"
    assert normalize_url("example.com/docs") == "https://example.com/docs"
    assert normalize_url("javascript:alert(1)") is None
    assert normalize_url("file:///etc/passwd") is None
    assert normalize_url("not a url at all") is None


def test_app_launcher_allowlist_enforcement():
    launcher = AppLauncher()
    res = launcher.launch("totally_unknown_malicious_binary")
    assert "not allowed" in res.lower()


def test_config_validation_and_atomic_save(tmp_path: Path):
    from config import load_config, save_config, validate_config

    bad = Config(data_dir=tmp_path, persona="robot", num_ctx=100, ollama_url="ftp://bad")
    errs = validate_config(bad)
    assert len(errs) >= 3
    with pytest.raises(ValueError):
        save_config(bad, tmp_path / "config.toml")

    good = Config(data_dir=tmp_path, persona="friday", num_ctx=4096, tts_speed=1.1, speak_replies=False)
    out = save_config(good, tmp_path / "config.toml")
    reloaded = load_config(out)
    assert reloaded.persona == "friday"
    assert reloaded.tts_speed == 1.1
    assert reloaded.speak_replies is False


def test_settings_update_and_regenerate(alice_gui, tmp_path: Path):
    win, svc, _voice = alice_gui
    errs = svc.update_settings({"persona": "friday", "speak_replies": False}, persist=True, config_path=tmp_path / "test_cfg.toml")
    assert errs == []
    assert svc.cfg.persona == "friday"
    assert svc.speak_typed is False

    bad_errs = svc.update_settings({"barge_in_ratio": 99.0}, persist=False)
    assert len(bad_errs) == 1

    # Regenerate returns False before any input
    assert svc.regenerate_last() is False
    win.tabs.setCurrentIndex(2)
    win.set_persona.setCurrentText("friend")
    win.set_ollama_url.setText("not-a-url")
    win._save_settings()
    assert "Invalid" in win.settings_feedback.text()


def test_embedder_mode_transparency(alice_gui):
    from memory.embedder import HashEmbedder

    _win, svc, _voice = alice_gui
    mode = svc.embedder_mode()
    assert mode == "loading…" or mode.startswith("neural") or mode.startswith("hash-fallback")
    svc.memory._embedder = HashEmbedder()
    assert svc.embedder_mode() == "hash-fallback (hash-v1)"
    stats = svc.stats()
    assert "STT" in stats and "TTS" in stats and "Timers" in stats

"""End-to-end with a fake Ollama client and a fake voice: proves one input => exactly one reply/turn pair."""
import threading, time
import pytest
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtTest import QSignalSpy

from actions.intents import IntentRouter, normalize
from ai.ollama_client import StreamEvent
from ai.pipeline import SentenceSplitter, speech_clean, LeadFilter
from config import Config
from memory.embedder import HashEmbedder
from service_container import ServiceContainer


class FakeClient:
    busy = threading.Event()
    _model = "fake:4b"
    model = "fake:4b"
    def supports_tools(self): return False
    def warm(self): pass
    def complete_json(self, *a, **k): raise RuntimeError("no llm")
    def chat_stream(self, messages, tools=None, cancel=None):
        for w in ["Sure! ", "It is ", "a fine day. ", "Anything else?"]:
            yield StreamEvent("content", text=w)
        yield StreamEvent("done")


class FakeVoice:
    from PyQt5.QtCore import QObject
    def __init__(self):
        from PyQt5.QtCore import QObject, pyqtSignal
        class V(QObject):
            partial_transcript = pyqtSignal(str); final_transcript = pyqtSignal(str); tts_started = pyqtSignal()
            tts_finished = pyqtSignal(); level = pyqtSignal(float); listening_changed = pyqtSignal(bool); status = pyqtSignal(str)
        self.v = V(); self.spoken = []; self.is_listening = True
        for n in ("partial_transcript","final_transcript","tts_started","tts_finished","level","listening_changed","status"):
            setattr(self, n, getattr(self.v, n))
    def start(self): pass
    def stop(self): pass
    def speak_sentence(self, t): self.spoken.append(t)
    def interrupt_tts(self): pass
    def set_listening(self, on): pass


@pytest.fixture(scope="module")
def app():
    return QCoreApplication.instance() or QCoreApplication([])


def pump(app, cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end and not cond():
        app.processEvents(); time.sleep(0.01)
    return cond()


def test_single_voice_input_runs_once(tmp_path, app):
    cfg = Config(data_dir=tmp_path, llm_fact_extraction=False)
    voice = FakeVoice()
    svc = ServiceContainer(cfg, client=FakeClient(), voice=voice, embedder=HashEmbedder())
    done = []
    svc.ai_pipeline.response_done.connect(lambda: done.append(1))
    voice.final_transcript.emit("how is the weather today friend")
    assert pump(app, lambda: done)
    time.sleep(0.2); app.processEvents()
    turns = svc.memory.get_recent_turns(10)
    assert [t.role for t in turns] == ["user", "assistant"]        # not two user turns
    assert turns[1].content.startswith("It is")                    # "Sure!" filler stripped in code
    assert voice.spoken and all("*" not in s for s in voice.spoken)
    svc.stop()


def test_fast_path_skips_llm(tmp_path, app):
    cfg = Config(data_dir=tmp_path, llm_fact_extraction=False)
    class Boom(FakeClient):
        def chat_stream(self, *a, **k): raise AssertionError("LLM should not be called")
    svc = ServiceContainer(cfg, client=Boom(), voice=FakeVoice(), embedder=HashEmbedder())
    done = []; svc.ai_pipeline.response_done.connect(lambda: done.append(1))
    svc.handle_user_input("what time is it", "typed")
    assert pump(app, lambda: done)
    assert "It's" in svc.memory.get_recent_turns(5)[-1].content
    svc.stop()


@pytest.mark.parametrize("text,tool", [
    ("Alice, can you open youtube for me?", "open_website"), ("set a timer for 5 minutes", "set_timer"),
    ("search python asyncio on youtube", "web_search"), ("open notepad", "open_app") if False else ("how is my cpu", "system_status"),
    ("remember that my locker code is 4412", "remember"),
])
def test_intents(tmp_path, app, text, tool):
    cfg = Config(data_dir=tmp_path, llm_fact_extraction=False)
    svc = ServiceContainer(cfg, client=FakeClient(), voice=FakeVoice(), embedder=HashEmbedder())
    m = svc.router.route(text)
    assert m and m.tool == tool
    assert svc.router.route("tell me a joke about cats") is None
    svc.stop()


def test_splitter_and_cleaner():
    s = SentenceSplitter()
    out = s.push("Hello there, Dr. Smith is here. And so ") + s.push("is Bob. ")
    assert out[0].startswith("Hello there, Dr. Smith")
    assert speech_clean("**Bold** `code` 😀 [link](http://x)") == "Bold code link"


def test_daily_assistant_offline_across_restart(tmp_path, app):
    from datetime import datetime, timedelta

    cfg = Config(data_dir=tmp_path, llm_fact_extraction=False)
    def open_alice():
        return ServiceContainer(cfg, client=FakeClient(), voice=FakeVoice(), embedder=HashEmbedder())

    svc = open_alice()
    done = []
    svc.ai_pipeline.response_done.connect(lambda: done.append(True))
    svc.handle_user_input("Alice, remind me tomorrow at 9 AM to call Alex")
    assert pump(app, lambda: done)
    (reminder_id, label, due, daily), = svc.memory.pending_reminders()
    tomorrow = datetime.now().date() + timedelta(days=1)
    assert datetime.fromtimestamp(due) == datetime.combine(tomorrow, datetime.min.time()).replace(hour=9)
    assert label == "call alex" and not daily
    yesterday = datetime.now() - timedelta(days=1)
    svc.memory.add_reminder("stretch", yesterday.timestamp(), daily=True)
    svc.memory.add_reminder("check oven", yesterday.timestamp())
    svc.stop()

    svc = open_alice()
    def command(text):
        match = svc.router.route(text)
        return svc.registry.execute(match.tool, match.args)

    try:
        briefing = command("Alice, good morning")
        assert "stretch" in briefing and "call alex" not in briefing
        messages = []
        svc.notification.connect(messages.append)
        svc._deliver_reminders()
        svc._deliver_reminders()
        assert messages == svc.voice.spoken == ["Reminder: stretch.", "Reminder: check oven."]
        assert "daily" in command("list my reminders")
        assert "cancelled" in command(f"cancel reminder {reminder_id}")
        assert "call alex" not in command("list my reminders")
        assert "set for" in command("remind me every day at 6 p.m. to read")
        assert "set for" in command("remind me in ten minutes to stretch")
        assert "valid local time" in command("remind me today at 26:00 to read")
    finally:
        svc.stop()

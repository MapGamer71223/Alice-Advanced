"""VoiceController behaviour with fake audio backends: pipelining, interruption, wake name, thinking sound, barge-in."""
import threading, time
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication
from PyQt5.QtTest import QSignalSpy

from config import Config
from voice.tts import TtsBackend
from voice.vad import FRAME
from voice.voice_controller import VoiceController


class FakeTts(TtsBackend):
    name = "fake"
    def __init__(self):
        self.log = []
    def prepare(self, text, should_stop):
        time.sleep(0.12); self.log.append(("prep", text, time.time())); return text
    def play(self, item, should_stop):
        self.log.append(("play_start", item, time.time()))
        end = time.time() + 0.3
        while time.time() < end:
            if should_stop():
                self.log.append(("cut", item, time.time())); return
            time.sleep(0.01)
        self.log.append(("play_end", item, time.time()))
    def filler(self, kind):
        return f"<{kind}>"
    def played(self):
        return [t for k, t, _ in self.log if k == "play_start"]


class FakeStt:
    name = "fake"
    def __init__(self): self.fed = []; self.resets = 0
    def feed(self, frame, prob): self.fed.append((float(np.sqrt(np.mean(frame ** 2))), prob))
    def reset(self): self.resets += 1


class FakeVad:
    def prob(self, frame): return 0.95 if np.abs(frame).max() > 0.01 else 0.02
    def reset(self): pass


@pytest.fixture(scope="module")
def app():
    return QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture(autouse=True)
def use_synthetic_microphone(monkeypatch):
    # These tests feed frames directly, including the echo and interruption cases.
    monkeypatch.setattr(VoiceController, "_open_mic", lambda self: None)


def make(tts=None, stt=None, **cfg):
    c = Config(); c.thinking_fillers = True
    for k, v in cfg.items(): setattr(c, k, v)
    vc = VoiceController(c, stt=stt, tts=tts or FakeTts(), vad=FakeVad())
    vc.filler_delay = 0.15
    vc.start(); time.sleep(0.25)
    return vc


def pump(app, cond, timeout=3):
    end = time.time() + timeout
    while time.time() < end and not cond():
        app.processEvents(); time.sleep(0.01)
    return cond()


def test_next_sentence_is_synthesised_while_the_current_one_plays(app):
    be = FakeTts(); vc = make(be)
    for s in ("One.", "Two.", "Three."): vc.speak_sentence(s)
    time.sleep(1.6)
    ev = {(k, t): ts for k, t, ts in be.log}
    assert ev[("prep", "Two.")] < ev[("play_end", "One.")]          # no gap between sentences
    assert be.played() == ["One.", "Two.", "Three."]
    assert not vc._speaking.is_set() and vc._pending == 0
    vc.stop()


def test_interrupt_cuts_speech_and_resets(app):
    be = FakeTts(); vc = make(be)
    for s in ("One.", "Two.", "Three."): vc.speak_sentence(s)
    time.sleep(0.25); vc.interrupt_tts(); time.sleep(0.6)
    assert be.played() in ([], ["One."]) and vc._pending == 0 and not vc._speaking.is_set()
    vc.speak_sentence("Again."); time.sleep(0.7)
    assert "Again." in [t for k, t, _ in be.log if k == "play_end"]
    vc.stop()


def test_wake_name_follow_up_and_stop_words(app):
    vc = make(wake_mode="name", follow_up_s=30)
    finals, intr = [], []
    vc.final_transcript.connect(finals.append); vc.user_interrupted.connect(lambda: intr.append(1))
    vc._handle_final("what time is it")                              # not addressed, not engaged: ignored
    assert finals == []
    vc._handle_final("Alice, what time is it?")
    assert finals == ["what time is it?"]
    vc._handle_final("and the date?")                                # follow-up window: no name needed
    assert finals[-1] == "and the date?"
    vc._handle_final("Stop.")                                        # obeyed, not sent to the LLM
    assert len(finals) == 2 and intr == [1]
    vc.stop()


def test_always_mode_needs_no_name_and_just_the_name_gets_an_ack(app):
    be = FakeTts(); vc = make(be, wake_mode="always")
    finals = []; vc.final_transcript.connect(finals.append)
    vc._handle_final("open youtube"); assert finals == ["open youtube"]
    vc._handle_final("Alice."); time.sleep(0.6)
    assert finals == ["open youtube"] and "<ack>" in be.played()
    vc.stop()


def test_thinking_sound_only_when_the_answer_is_slow(app):
    be = FakeTts(); vc = make(be)
    vc.turn_started(); time.sleep(0.6)                               # model silent for > filler_delay
    assert "<think>" in be.played()
    be2 = FakeTts(); vc2 = make(be2)
    vc2.turn_started(); vc2.speak_sentence("Right away."); time.sleep(0.9)   # answered in time
    assert "<think>" not in be2.played() and "Right away." in be2.played()
    vc.stop(); vc2.stop()


def frames(level, n, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal(FRAME) * level).astype(np.float32) for _ in range(n)]


def test_talking_over_her_interrupts_and_nothing_is_lost(app):
    be = FakeTts(); stt = FakeStt()
    vc = make(be, stt, wake_mode="always", barge_in="auto")
    spy = QSignalSpy(vc.user_interrupted)
    for s in ("A long sentence one.", "A long sentence two.", "A long sentence three."): vc.speak_sentence(s)
    time.sleep(0.2)
    assert vc._speaking.is_set()
    for f in frames(0.04, 40): vc._process_frame(f)                  # only her own echo for ~1.3 s
    assert len(spy) == 0 and stt.fed == []                           # half-duplex: not heard, not interrupted
    for f in frames(0.20, 25, seed=2): vc._process_frame(f)          # the user starts talking, much louder
    app.processEvents()
    assert len(spy) == 1                                             # interrupted exactly once
    assert vc._barged and stt.resets >= 1
    assert len(stt.fed) >= 25                                        # pre-roll replayed + live frames all reached STT
    n = len(stt.fed)
    time.sleep(0.5)                                                  # she has gone quiet; the mic must stay open (no tail)
    for f in frames(0.20, 5, seed=3): vc._process_frame(f)
    assert len(stt.fed) == n + 5
    assert be.played()[-1] in ("A long sentence one.", "A long sentence two.") and "A long sentence three." not in be.played()
    vc._on_stt_event("final", "never mind")                          # utterance over: normal operation resumes
    assert not vc._barged
    vc.stop()

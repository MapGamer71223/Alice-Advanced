"""Turn-taking, wake-name, barge-in and speech-text logic. No models, no audio hardware."""
import threading, time
import numpy as np
import pytest

from voice.stt import Endpointer, FRAME_MS, clean_transcript, looks_complete
from voice.tts import speech_normalize, pause_after, parse_voice_spec
from voice.vad import FRAME
from voice.voice_controller import BargeInDetector, strip_wake

F = np.zeros(FRAME, dtype=np.float32)


def run(ep, plan):
    """plan: [(n_frames, prob)]"""
    for n, p in plan:
        for _ in range(n):
            ep.feed(F, p)


def collect():
    ev = []
    return ev, lambda k, t: ev.append((k, t))


def kinds(ev):
    return [k for k, _ in ev]


# ── endpointer ────────────────────────────────────────────────────────────
def test_finished_sentence_commits_after_short_pause_not_before():
    ev, emit = collect()
    ep = Endpointer(lambda a: "Open YouTube.", emit, sync=True, end_ms=640, end_incomplete_ms=1150)
    run(ep, [(30, 0.9), (12, 0.05)])                        # 0.38 s pause: still waiting
    assert "final" not in kinds(ev)
    run(ep, [(12, 0.05)])                                   # 0.77 s pause total
    assert ("final", "Open YouTube.") in ev
    assert kinds(ev).count("final") == 1


def test_unfinished_sentence_waits_longer_and_merges_when_you_carry_on():
    ev, emit = collect()
    calls = []

    def tr(a):
        calls.append(len(a))
        return "So what I wanted to ask is" if len(a) < 60 * FRAME else "So what I wanted to ask is, what's the weather like?"
    ep = Endpointer(tr, emit, sync=True, end_ms=640, end_incomplete_ms=1150)
    run(ep, [(40, 0.9), (26, 0.05)])                        # 0.83 s pause: long enough for a finished sentence, but this isn't one
    assert "final" not in kinds(ev)
    run(ep, [(40, 0.9), (40, 0.05)])                        # they continued; now it is complete
    finals = [t for k, t in ev if k == "final"]
    assert finals == ["So what I wanted to ask is, what's the weather like?"]
    assert len(calls) == 2 and calls[1] > calls[0]          # re-transcribed the whole thing, once more


def test_clicks_and_coughs_never_reach_whisper():
    ev, emit = collect()
    called = []
    ep = Endpointer(lambda a: called.append(1) or "x", emit, sync=True)
    run(ep, [(4, 0.9), (30, 0.02)])
    assert not called and "final" not in kinds(ev)


def test_hallucinated_silence_text_is_dropped():
    ev, emit = collect()
    ep = Endpointer(lambda a: "you", emit, sync=True)
    run(ep, [(30, 0.9), (40, 0.02)])
    assert "final" not in kinds(ev) and "cancel" in kinds(ev)
    assert clean_transcript("Thank you.") == "" and clean_transcript("open spotify") == "open spotify"


def test_async_transcription_is_hidden_inside_the_pause():
    ev, emit = collect()
    ep = Endpointer(lambda a: (time.sleep(0.15), "What time is it?")[1], emit, end_ms=640)   # slow model
    run(ep, [(30, 0.9)])
    t0 = time.time()
    for _ in range(80):
        ep.feed(F, 0.02)
        time.sleep(FRAME_MS / 1000)                           # real-time pacing
        if "final" in kinds(ev):
            break
    assert ("final", "What time is it?") in ev
    assert time.time() - t0 < 0.9                              # ~0.64 s pause + a frame or two, not pause + 0.15 s


def test_looks_complete():
    assert looks_complete("Open YouTube.") and looks_complete("what's the time?") and looks_complete("open youtube please")
    assert not looks_complete("and") and not looks_complete("I was thinking that") and not looks_complete("so,")


# ── wake name ─────────────────────────────────────────────────────────────
NAMES = ["alice", "alis"]

@pytest.mark.parametrize("text,out,addr", [
    ("Alice, open YouTube.", "open YouTube.", True),
    ("Hey Alice what's the time?", "what's the time?", True),
    ("Okay, Alice: set a timer for ten minutes", "set a timer for ten minutes", True),
    ("What's the time, Alice?", "What's the time", True),
    ("so alice what do you think", "so alice what do you think", True),
    ("open youtube", "open youtube", False),
    ("Alice.", "", True),
    ("Alicia is coming over", "Alicia is coming over", False),
])
def test_strip_wake(text, out, addr):
    assert strip_wake(text, NAMES) == (out, addr)


# ── barge-in ──────────────────────────────────────────────────────────────
def noise(level, n, rng):
    return list(np.abs(rng.normal(level, level * 0.35, n)).clip(0, 1))


def test_her_own_echo_does_not_interrupt_her_but_a_louder_voice_does():
    rng = np.random.default_rng(1)
    d = BargeInDetector("auto", ratio=1.8)
    echo = noise(0.04, 250, rng)                              # 8 s of her own voice coming back through the mic, VAD says "speech"
    assert not any(d.update(r, 0.95) for r in echo)
    user = noise(0.15, 20, rng)                               # you talk over her: ~4x louder
    hits = [d.update(r, 0.95) for r in user]
    assert any(hits) and hits.index(True) * FRAME_MS >= 280   # needs ~0.3 s of sustained speech, not a blip


def test_headphones_mode_and_off_mode():
    d = BargeInDetector("headphones")
    assert any([d.update(0.05, 0.9) for _ in range(20)])
    d = BargeInDetector("off")
    assert not any([d.update(0.5, 0.99) for _ in range(50)])
    d = BargeInDetector("auto")
    assert not any([d.update(0.5, 0.2) for _ in range(50)])                      # loud but not speech (door slam)


# ── speech text ───────────────────────────────────────────────────────────
def test_speech_normalize():
    assert speech_normalize("Battery is at 80% (charging).") == "Battery is at 80 percent, charging."
    assert speech_normalize("Opening https://www.youtube.com/watch?v=1 now") == "Opening youtube dot com now"
    assert speech_normalize("Rock & roll — e.g. Queen") == "Rock and roll, for example Queen"
    assert speech_normalize("**Done!!**") == "Done!"


def test_pauses_and_voice_spec():
    assert pause_after("Fine, then") == 0.15 and pause_after("Sure.") == 0.20 and pause_after("Really?") == 0.24
    assert pause_after("Hmm…") == 0.35 and pause_after("Well,") == 0.10
    assert parse_voice_spec("bm_george:0.6, bm_lewis:0.4") == [("bm_george", 0.6), ("bm_lewis", 0.4)]
    assert parse_voice_spec("af_heart") == [("af_heart", 1.0)]

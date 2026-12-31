"""VoiceController: microphone -> VAD -> Whisper -> signals, and a sentence queue -> Kokoro -> speakers.

Contract used by the rest of the app (unchanged):
  signals : partial_transcript(str) final_transcript(str) tts_started() tts_finished() level(float 0..1)
            listening_changed(bool) status(str)        NEW: user_interrupted()
  methods : start() stop() speak_sentence(str) speak(str) interrupt_tts() set_listening(bool) feed_audio(bytes)

How it behaves like a person
  * Turn-taking: you are not cut off mid-thought (see voice/stt.py Endpointer).
  * Name + follow-up: say "Alice, what's the time?"; for the next `follow_up_s` seconds (and whenever she has just
    asked you something) you can simply keep talking, no name needed. wake_mode = "always" turns this off.
  * Barge-in: speak over her and she stops, mid-word, and listens. "auto" works on laptop speakers by requiring your
    voice to be clearly louder than her own echo in the mic; headphones are even better.
  * Thinking sounds: if the answer takes more than ~1 s she says a short "One moment." instead of dead air.
  * Speech is synthesised one sentence ahead of playback, so there are no gaps between sentences.
Audio hardware paths can't be exercised in a headless test; everything else is covered by tests/test_voice_*.py.
"""
from __future__ import annotations

import logging
import math
import queue
import re
import threading
import time
from collections import deque
from typing import List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from voice.latency import TRACKER
from voice.stt import FRAME_MS, looks_complete, make_stt
from voice.tts import make_tts
from voice.vad import FRAME, SAMPLE_RATE

_LOG = logging.getLogger(__name__)
_NOISE_WORDS = {"the", "uh", "um", "huh", "a", "hmm", "mm", "oh", "ah", "and"}
_STOP_PHRASES = re.compile(
    r"^(?:okay |ok |alright |all right )?(?:stop|stop it|stop talking|be quiet|quiet|shut up|enough|never ?mind|"
    r"that'?s enough|cancel|hold on|wait|hang on)[\s.!]*$", re.I)
TAIL_S = 0.35               # ignore the mic briefly after she stops, while her last echo dies away


# ── wake-name handling ────────────────────────────────────────────────────
def strip_wake(text: str, names: List[str]) -> Tuple[str, bool]:
    """('Hey Alice, open YouTube', ['alice']) -> ('open YouTube', True). Name anywhere counts as addressed."""
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True) if n)
    if not alt:
        return text.strip(), True
    t = text.strip()
    m = re.match(rf"^\W*(?:(?:hey|hi|hello|ok|okay|yo)\W+)?(?:{alt})\b[\s,.:;!?\-]*", t, re.I)
    if m:
        return t[m.end():].strip(), True
    m = re.search(rf"[\s,]+(?:{alt})\W*$", t, re.I)
    if m:
        return t[:m.start()].strip(), True
    return t, bool(re.search(rf"\b(?:{alt})\b", t, re.I))


# ── barge-in ──────────────────────────────────────────────────────────────
class BargeInDetector:
    """Decides, frame by frame, that the USER started talking over Alice (and it isn't just her echo)."""

    def __init__(self, mode: str = "auto", ratio: float = 1.8, need_ms: int = 320, floor: float = 0.012,
                 window_ms: int = 1600, warmup_ms: int = 350, prob_min: float = 0.6):
        self.mode, self.ratio, self.floor, self.prob_min = mode, ratio, floor, prob_min
        self.need_f = max(1, int(need_ms / FRAME_MS))
        self.warm_f = int(warmup_ms / FRAME_MS)
        self._hist: deque = deque(maxlen=max(4, int(window_ms / FRAME_MS)))
        self.reset()

    def reset(self) -> None:
        self._hist.clear()
        self._run = 0
        self._n = 0

    def update(self, rms: float, prob: float) -> bool:
        if self.mode == "off":
            return False
        self._n += 1
        if self.mode == "auto":
            if self._n <= self.warm_f:                              # learn how loud her echo is first
                self._hist.append(rms)
                return False
            base = float(np.percentile(self._hist, 80)) if self._hist else 0.0
            hit = prob >= self.prob_min and rms >= max(self.floor, self.ratio * base)
        else:                                                       # "headphones": no echo to worry about
            hit = prob >= self.prob_min and rms >= self.floor
        if hit:
            self._run += 1
        else:
            self._run = 0
            self._hist.append(rms)                                  # only echo-like frames shape the baseline
        return self._run >= self.need_f


class VoiceController(QObject):
    partial_transcript = pyqtSignal(str)
    final_transcript = pyqtSignal(str)
    tts_started = pyqtSignal()
    tts_finished = pyqtSignal()
    level = pyqtSignal(float)
    listening_changed = pyqtSignal(bool)
    status = pyqtSignal(str)
    user_interrupted = pyqtSignal()

    def __init__(self, config, stt=None, tts=None, vad=None):
        super().__init__()
        self.cfg = config
        self._vad, self._stt, self._tts = vad, stt, tts
        self._stt_status = "" if stt is None else getattr(stt, "name", "custom")
        self._tts_status = "" if tts is None else getattr(tts, "name", "custom")
        self._preset = stt is not None or tts is not None
        self._listening = True
        self._running = threading.Event()
        self._speaking = threading.Event()
        self._speak_until = 0.0
        self._no_tail_until = 0.0
        self._gen = 0
        self._turn = 0
        self._reply_started = False
        self._filler_timer: Optional[threading.Timer] = None
        self.filler_delay = 2.5                                       # reserve acknowledgements for slower replies
        self._engaged_until = 0.0
        self._barged = False
        self._tts_q: "queue.Queue" = queue.Queue()
        self._play_q: "queue.Queue" = queue.Queue(maxsize=3)
        self._pending = 0
        self._plock = threading.Lock()
        self._mic_q: "queue.Queue" = queue.Queue(maxsize=64)        # ~2 s cap prevents stale audio backlog
        self._ring: deque = deque(maxlen=14)                       # last ~450 ms of (frame, prob)
        self._barge = BargeInDetector(getattr(config, "barge_in", "auto"), getattr(config, "barge_in_ratio", 1.8))
        self._threads: list = []
        self._stream = None
        self._last_level = 0.0
        self.mic_available = False

    # ── lifecycle ─────────────────────────────────────────────────────────
    def start(self):
        if self._running.is_set():
            return
        self._running.set()
        t = threading.Thread(target=self._boot, name="voice-boot", daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self):
        self._running.clear()
        if self._filler_timer:
            self._filler_timer.cancel()
        self.interrupt_tts()
        try:
            if self._stream is not None:
                self._stream.stop(); self._stream.close()
        except Exception:
            pass
        if self._tts is not None:
            self._tts.close()

    def _boot(self):
        if not self._preset:
            self.status.emit("Loading voice…")
            self._tts, self._tts_status = make_tts(self.cfg)
            if self._tts is not None:
                self._tts.warm(getattr(self.cfg, "persona", "jarvis"))
            self._vad, self._stt, self._stt_status = make_stt(self.cfg, self._on_stt_event, self._completeness)
        parts = [f"Listening: {self._stt_status or 'off'}", f"Voice: {self._tts_status or 'off'}"]
        if self._stt is not None and self.cfg.wake_mode == "name":
            parts.append("say “Alice…” to talk")
        self.status.emit(" · ".join(parts))
        _LOG.info("Voice ready — %s", " | ".join(parts))
        if self._tts is not None:
            for fn, nm in ((self._synth_loop, "voice-synth"), (self._play_loop, "voice-play")):
                t = threading.Thread(target=fn, name=nm, daemon=True)
                t.start(); self._threads.append(t)
        if self._stt is not None and self._vad is not None:
            self._open_mic()

    def _open_mic(self):
        try:
            import sounddevice as sd

            def callback(indata, frames, time_info, status):
                try:
                    self._mic_q.put_nowait(bytes(indata))
                except queue.Full:
                    pass                                              # drop audio rather than block the audio thread

            self._stream = sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=FRAME, dtype="int16", channels=1,
                                             device=self.cfg.mic_device, callback=callback)
            self._stream.start()
            self.mic_available = True
        except Exception as exc:
            msg = f"Microphone unavailable: {exc}"
            _LOG.warning(msg)
            self.status.emit(msg)
            return
        t = threading.Thread(target=self._mic_loop, name="voice-mic", daemon=True)
        t.start(); self._threads.append(t)

    # ── microphone loop ───────────────────────────────────────────────────
    def feed_audio(self, pcm: bytes):
        """Public so tests / other capture sources can inject 16 kHz mono int16 audio."""
        self._mic_q.put_nowait(pcm)

    def _mic_loop(self):
        buf = bytearray()
        step = FRAME * 2
        while self._running.is_set():
            try:
                buf += self._mic_q.get(timeout=0.2)
            except queue.Empty:
                continue
            while len(buf) >= step:
                chunk = bytes(buf[:step])
                del buf[:step]
                try:
                    self._process_frame(np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0)
                except Exception:
                    _LOG.exception("audio frame failed")

    def _process_frame(self, frame: np.ndarray):
        if self._vad is None or self._stt is None:
            return
        rms = float(math.sqrt(float(np.mean(frame * frame))))
        now = time.time()
        if now - self._last_level > 0.06:
            self._last_level = now
            self.level.emit(min(1.0, rms / 0.18))
        if not self._listening:
            return
        prob = self._vad.prob(frame)

        if self._barged:                                              # an interrupting utterance is in progress
            self._stt.feed(frame, prob)
            return
        if self._speaking.is_set() or now < self._speak_until:
            self._ring.append((frame, prob))
            if self._speaking.is_set() and self._barge.update(rms, prob):
                self._on_barge_in()
            return
        self._barge.reset()
        self._ring.clear()
        self._stt.feed(frame, prob)

    def _on_barge_in(self):
        _LOG.info("barge-in")
        self._barged = True
        self._engaged_until = time.time() + float(self.cfg.follow_up_s)
        self._turn += 1                                               # any pending "one moment" belongs to the old turn
        self._no_tail_until = time.time() + 1.5
        self._speak_until = 0.0
        self._stt.reset()
        replay = list(self._ring)
        self._ring.clear()
        self._barge.reset()
        self.user_interrupted.emit()
        self.interrupt_tts()
        for f, p in replay:
            self._stt.feed(f, p)

    # ── STT events ────────────────────────────────────────────────────────
    def _completeness(self, text: str) -> bool:
        stripped, addressed = strip_wake(text, self.cfg.wake_names)
        if addressed and not stripped.strip(" .,!?"):
            return False                                              # just her name: they're about to say the rest
        return looks_complete(text)

    def _on_stt_event(self, kind: str, text: str):
        if kind == "start":
            self.partial_transcript.emit("…")
        elif kind == "partial":
            self.partial_transcript.emit(text)
        elif kind == "cancel":
            self._barged = False
            self.partial_transcript.emit("")
        elif kind == "final":
            self._barged = False
            self._handle_final(text)

    def _handle_final(self, text: str):
        words = text.lower().split()
        if not words or (len(words) == 1 and words[0].strip(".,!?") in _NOISE_WORDS):
            self.partial_transcript.emit("")
            return
        now = time.time()
        stripped, addressed = strip_wake(text, self.cfg.wake_names)
        if self.cfg.wake_mode == "name" and not addressed and now >= self._engaged_until:
            _LOG.info("ignored (not addressed to Alice): %s", text)
            self.partial_transcript.emit("")
            self.status.emit(f"Heard “{text}” — start with “Alice” to talk to me")
            return
        self._engaged_until = now + float(self.cfg.follow_up_s)
        if not stripped.strip(" .,!?"):                               # only her name: "Alice."
            self.partial_transcript.emit("")
            self._play_filler("ack")
            return
        if _STOP_PHRASES.match(stripped):                             # "stop" / "quiet": obey, don't chat about it
            self.partial_transcript.emit("")
            self.user_interrupted.emit()
            self.interrupt_tts()
            return
        self.final_transcript.emit(stripped)

    # ── thinking sounds ───────────────────────────────────────────────────
    def turn_started(self):
        """Called by the app when a request goes to the model; arms the 'One moment.' sound."""
        self._turn += 1
        self._reply_started = False
        self._schedule_filler()

    def _schedule_filler(self):
        if not getattr(self.cfg, "thinking_fillers", True) or self._tts is None:
            return
        if self._filler_timer:
            self._filler_timer.cancel()
        turn = self._turn
        self._filler_timer = threading.Timer(self.filler_delay, self._maybe_filler, args=(turn,))
        self._filler_timer.daemon = True
        self._filler_timer.start()

    def _maybe_filler(self, turn: int):
        if turn == self._turn and not self._reply_started and not self._speaking.is_set():
            self._play_filler("think")

    def _play_filler(self, kind: str):
        if self._tts is None:
            return
        clip = self._tts.filler(kind)
        if clip is None:
            return
        with self._plock:
            self._pending += 1
            first = self._pending == 1
        if first:
            self._speaking.set()
            self.tts_started.emit()
        try:
            self._play_q.put_nowait((self._gen, clip, None))
        except queue.Full:
            self._item_done()

    # ── speech output ─────────────────────────────────────────────────────
    # speak_sentence -> _tts_q -> [synth thread] -> _play_q -> [play thread]
    # While sentence N plays, sentence N+1 is already being synthesised, so there are no gaps.
    def speak_sentence(self, text: str):
        text = text.strip()
        if not text or self._tts is None:
            return
        self._reply_started = True
        if self._filler_timer:
            self._filler_timer.cancel()
        with self._plock:
            self._pending += 1
            first = self._pending == 1
        if first:
            self._speaking.set()
            self.tts_started.emit()
        trace = TRACKER.current
        TRACKER.mark_once("tts_enqueued")
        self._tts_q.put((self._gen, text, trace))

    speak = speak_sentence                                            # old name

    def _item_done(self):
        with self._plock:
            self._pending = max(0, self._pending - 1)
            idle = self._pending == 0
        if idle:
            now = time.time()
            if now >= self._no_tail_until:
                self._speak_until = now + TAIL_S
            self._engaged_until = now + float(getattr(self.cfg, "follow_up_s", 25.0))
            self._speaking.clear()
            self.tts_finished.emit()

    def interrupt_tts(self):
        """Stop talking now and drop anything queued."""
        self._gen += 1
        TRACKER.cancel_current()
        if self._filler_timer:
            self._filler_timer.cancel()
        for q in (self._tts_q, self._play_q):
            try:
                while True:
                    q.get_nowait()
                    self._item_done()
            except queue.Empty:
                pass
        if self._tts is not None:
            self._tts.stop()

    def _synth_loop(self):
        while self._running.is_set():
            try:
                gen, text, trace = self._tts_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if gen != self._gen:
                self._item_done()
                continue
            try:
                if trace is not None:
                    trace.mark_once("tts_synth_start")
                audio = self._tts.prepare(text, lambda g=gen: g != self._gen or not self._running.is_set())
                if trace is not None:
                    trace.mark_once("tts_synth_done")
            except Exception:
                _LOG.exception("TTS synthesis failed")
                self._item_done()
                continue
            while self._running.is_set():
                try:
                    self._play_q.put((gen, audio, trace), timeout=0.2)
                    break
                except queue.Full:
                    if gen != self._gen:
                        self._item_done()
                        break

    def _play_loop(self):
        while self._running.is_set():
            try:
                item = self._play_q.get(timeout=0.2)
            except queue.Empty:
                continue
            gen, audio = item[0], item[1]
            trace = item[2] if len(item) > 2 else None
            if gen == self._gen:
                try:
                    on_start = (lambda tr=trace: TRACKER.finish_playback_start(tr)) if trace is not None else None
                    try:
                        self._tts.play(audio, lambda g=gen: g != self._gen or not self._running.is_set(), on_start=on_start)
                    except TypeError:
                        if on_start is not None:
                            on_start()
                        self._tts.play(audio, lambda g=gen: g != self._gen or not self._running.is_set())
                except Exception:
                    _LOG.exception("TTS playback failed")
            self._item_done()

    # ── misc ──────────────────────────────────────────────────────────────
    def set_listening(self, on: bool):
        self._listening = bool(on)
        self._barged = False
        if self._stt is not None:
            self._stt.reset()
        if self._vad is not None:
            self._vad.reset()
        self.listening_changed.emit(self._listening)

    @property
    def is_listening(self) -> bool:
        return self._listening

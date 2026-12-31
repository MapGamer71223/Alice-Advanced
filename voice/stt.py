"""Speech input: Silero VAD frames -> utterances -> faster-whisper (int8, CPU).

Human-like turn-taking lives in `Endpointer`:
  * It does NOT cut you off on a fixed timer. When you pause, it transcribes what you said so far
    *during* the pause (so the work is hidden) and looks at the text:
      - sounds finished ("Open YouTube.")  -> answers after ~0.65 s of silence
      - sounds unfinished ("and then…")    -> waits ~1.15 s, and if you carry on it simply continues
  * Blips, coughs and keyboard clicks (< 0.3 s of speech) are dropped before they ever reach Whisper.
The class is pure logic (VAD probability + a `transcribe` callable), so it is unit-tested without any model.
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from typing import Callable, List, Optional, Tuple

import numpy as np

from voice.vad import FRAME, SAMPLE_RATE

_LOG = logging.getLogger(__name__)
FRAME_MS = FRAME * 1000 / SAMPLE_RATE          # 32 ms

# Whisper invents these on near-silence.
_HALLUCINATIONS = {
    "you", "thank you.", "thank you", "thanks for watching!", "thanks for watching.", "bye.", "bye", ".", "uh", "um",
    "so", "the", "i'm", "okay.", "oh", "hmm.", "mm.", "mm-hmm.", "subtitles by the amara.org community",
}
_OPEN_ENDERS = {"and", "but", "so", "or", "because", "then", "to", "the", "a", "an", "of", "with", "if", "uh", "um",
                "like", "that", "my", "your", "for", "in", "on", "at", "is", "are", "was"}


def clean_transcript(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if text.lower() in _HALLUCINATIONS:
        return ""
    return text


def looks_complete(text: str) -> bool:
    """Heuristic: does this read like a finished thought? (Whisper adds punctuation, which helps a lot.)"""
    t = text.strip()
    if not t:
        return False
    words = re.findall(r"[\w']+", t.lower())
    if not words:
        return False
    if words[-1] in _OPEN_ENDERS:
        return False
    if t[-1] in ",;:-—":
        return False
    if t[-1] in ".?!…":
        return True
    return len(words) >= 3                                     # no punctuation: 3+ words is probably a full command


Event = Tuple[str, str]       # ("start" | "partial" | "final", text)


class Endpointer:
    def __init__(self, transcribe: Callable[[np.ndarray], str], emit: Callable[[str, str], None], *,
                 threshold: float = 0.5, end_ms: int = 650, end_incomplete_ms: int = 1150,
                 tentative_ms: int = 400, preroll_ms: int = 320, min_speech_ms: int = 300,
                 start_ms: int = 96, max_utterance_s: float = 20.0,
                 completeness: Callable[[str], bool] = looks_complete, sync: bool = False):
        self.transcribe, self.emit, self.complete = transcribe, emit, completeness
        self.thr, self.neg = threshold, max(0.05, threshold - 0.15)
        f = lambda ms: max(1, int(round(ms / FRAME_MS)))
        self.end_f, self.inc_f = f(end_ms), f(max(end_incomplete_ms, end_ms))
        self.tent_f = min(f(tentative_ms), self.end_f)
        self.pre_f, self.min_f, self.start_f = f(preroll_ms), f(min_speech_ms), f(start_ms)
        self.max_f = int(max_utterance_s * 1000 / FRAME_MS)
        self._sync = sync
        self._lock = threading.Lock()
        self._jobs: "queue.Queue" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._seg = 0
        self.reset()

    # ── state ─────────────────────────────────────────────────────────────
    def reset(self) -> None:
        with self._lock:
            self._seg += 1                              # invalidates any transcription still in flight
            self._pre: deque = deque(maxlen=self.pre_f)
            self._run = 0
            self._in = False
            self._frames: List[np.ndarray] = []
            self._speech = 0
            self._sil = 0
            self._tent_id: Optional[int] = None
            self._result: Optional[str] = None

    @property
    def in_utterance(self) -> bool:
        return self._in

    # ── per-frame input ───────────────────────────────────────────────────
    def feed(self, frame: np.ndarray, prob: float) -> None:
        voiced = prob >= self.thr
        if not self._in:
            self._pre.append(frame)
            self._run = self._run + 1 if voiced else 0
            if self._run >= self.start_f:
                self._in = True
                self._frames = list(self._pre)
                self._speech, self._sil = self._run, 0
                self._tent_id, self._result = None, None
                self.emit("start", "")
            return

        self._frames.append(frame)
        if voiced:
            self._speech += 1
            self._last_speech_ts = time.perf_counter()
            if self._tent_id is not None:               # they carried on talking: forget the tentative text
                with self._lock:
                    self._seg += 1
                    self._tent_id, self._result = None, None
            self._sil = 0
        elif prob < self.neg:
            self._sil += 1

        forced = len(self._frames) >= self.max_f
        if self._tent_id is None and (self._sil >= self.tent_f or forced):
            if self._speech < self.min_f and not forced:
                self._drop()                            # a click or a cough, not speech
                return
            self._start_tentative()

        if self._tent_id is not None:
            with self._lock:
                text = self._result
            if text is not None:
                need = self.end_f if self.complete(text) else self.inc_f
                if self._sil >= need or forced:
                    self._commit(text)

    # ── internals ─────────────────────────────────────────────────────────
    def _drop(self) -> None:
        self._in, self._frames, self._speech, self._sil, self._run = False, [], 0, 0, 0
        self._pre.clear()
        self.emit("cancel", "")

    def _start_tentative(self) -> None:
        keep = len(self._frames) - self._sil if self._sil < len(self._frames) else len(self._frames)
        audio = np.concatenate(self._frames[:max(1, keep)]).astype(np.float32)
        with self._lock:
            self._seg += 1
            seg = self._tent_id = self._seg
            self._result = None
        from voice.latency import TRACKER
        TRACKER.new_turn(getattr(self, "_last_speech_ts", None))
        TRACKER.mark("stt_queued")
        if self._sync:
            self._run_job(seg, audio)
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._work, name="stt-whisper", daemon=True)
            self._worker.start()
        self._jobs.put((seg, audio))

    def _work(self) -> None:
        while True:
            try:
                seg, audio = self._jobs.get(timeout=30)
            except queue.Empty:
                return
            if seg != self._seg:                        # superseded while queued
                continue
            self._run_job(seg, audio)

    def _run_job(self, seg: int, audio: np.ndarray) -> None:
        from voice.latency import TRACKER
        TRACKER.mark("stt_start")
        try:
            text = clean_transcript(self.transcribe(audio))
        except Exception:
            _LOG.exception("transcription failed")
            text = ""
        TRACKER.mark("stt_done")
        with self._lock:
            if seg != self._seg:
                return
            self._result = text
        if text:
            self.emit("partial", text)

    def _commit(self, text: str) -> None:
        self._in, self._frames, self._speech, self._sil, self._run = False, [], 0, 0, 0
        self._pre.clear()
        with self._lock:
            self._seg += 1
            self._tent_id, self._result = None, None
        if text:
            from voice.latency import TRACKER
            TRACKER.mark("stt_final")
        self.emit("final" if text else "cancel", text)


# ── Whisper ───────────────────────────────────────────────────────────────
class WhisperTranscriber:
    def __init__(self, model: str, device: str = "cpu", threads: int = 6, language: Optional[str] = "en"):
        from faster_whisper import WhisperModel
        compute = "int8" if device == "cpu" else "int8_float16"
        self._m = WhisperModel(model, device=device, compute_type=compute, cpu_threads=threads)
        self.language = None if language in (None, "auto") else language
        self._prompt = "Alice, open YouTube. What's the weather? Set a timer for ten minutes."

    def __call__(self, audio: np.ndarray) -> str:
        segs, _info = self._m.transcribe(
            audio, language=self.language, beam_size=1, temperature=0.0, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True, initial_prompt=self._prompt)
        parts = []
        for s in segs:
            if s.no_speech_prob > 0.6 and s.avg_logprob < -0.8:
                continue
            parts.append(s.text)
        return " ".join(parts)

    def warm(self) -> None:
        self(np.zeros(SAMPLE_RATE, dtype=np.float32))


def make_stt(cfg, emit: Callable[[str, str], None], completeness: Callable[[str], bool] = looks_complete):
    """Returns (vad, endpointer, status). Any part that can't load becomes (None, None, 'why')."""
    from config import ROOT
    from voice.vad import SileroVad, find_vad_model
    choice = (cfg.stt_backend or "auto").lower()
    if choice == "none":
        return None, None, "off"
    path = find_vad_model(ROOT)
    if path is None:
        return None, None, "speech input off: models/silero_vad.onnx not found"
    try:
        vad = SileroVad(path)
    except Exception as exc:
        return None, None, f"speech input off: VAD failed ({exc})"
    try:
        tr = WhisperTranscriber(cfg.whisper_model, cfg.whisper_device, cfg.whisper_threads, cfg.stt_language)
        tr.warm()
    except Exception as exc:
        return None, None, f"speech input off: whisper '{cfg.whisper_model}' failed ({exc})"
    ep = Endpointer(tr, emit, threshold=cfg.vad_threshold, end_ms=cfg.end_silence_ms,
                    end_incomplete_ms=cfg.end_silence_incomplete_ms, completeness=completeness)
    return vad, ep, f"Whisper {cfg.whisper_model}"

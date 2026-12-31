from __future__ import annotations
import io
import re
import threading
import queue
import wave
import time
import numpy as np
import sounddevice as sd
from piper import PiperVoice


class StreamingTTS:
    """
    Sentence-level streaming TTS with:
      - Sub-sentence queuing (no full-response buffering)
      - Barge-in via interrupt() — stops mid-word within 20ms
      - Direct sounddevice playback (no pygame, no temp files)
      - LRU in-memory audio cache (no disk I/O)

    Usage:
        tts = StreamingTTS(model_path, config_path)
        tts.on_done = lambda: ...  # called when queue drains
        tts.speak("Hello there.")
        tts.speak("How can I help?")   # queued immediately
        tts.interrupt()                 # stops all pending + current
    """

    SAMPLE_RATE   = 22050
    CHANNELS      = 1
    CACHE_MAX     = 64          # entries

    def __init__(self, model_path: str, config_path: str):
        self._voice = PiperVoice.load(model_path, config_path)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._interrupt = threading.Event()
        self._playing = threading.Event()
        self._shutdown = threading.Event()
        self._cache: dict[str, np.ndarray] = {}
        self._cache_keys: list[str] = []

        self._stream: sd.OutputStream | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True, name="StreamingTTS")
        self._thread.start()

        self.on_done: callable | None = None       # fired when queue drains
        self.on_sentence: callable | None = None   # fired per sentence start

    # ------------------------------------------------------------------
    def speak(self, text: str):
        """Queue sentences from text for immediate streaming playback."""
        for sent in self._split_sentences(text):
            if sent:
                self._queue.put(sent)

    def interrupt(self):
        """Stop current playback and flush queue within ~20ms."""
        self._interrupt.set()
        # drain queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(None)   # sentinel to unblock worker if waiting

    def is_speaking(self) -> bool:
        return self._playing.is_set()

    def shutdown(self):
        self._shutdown.set()
        self._interrupt.set()
        self._queue.put(None)
        self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    def _worker(self):
        while not self._shutdown.is_set():
            item = self._queue.get()
            if item is None:
                self._interrupt.clear()
                if not self._playing.is_set():
                    continue
                self._playing.clear()
                if not self._shutdown.is_set() and self.on_done:
                    self.on_done()
                continue

            self._interrupt.clear()
            self._playing.set()
            if self.on_sentence:
                self.on_sentence(item)
            audio = self._synthesize(item)
            if audio is not None and not self._interrupt.is_set():
                self._play(audio)
            # Only signal done when queue is actually empty
            if self._queue.empty() and not self._interrupt.is_set():
                self._playing.clear()
                if self.on_done:
                    self.on_done()

    def _synthesize(self, text: str) -> np.ndarray | None:
        """Returns float32 PCM array. Uses cache."""
        key = text.strip().lower()
        if key in self._cache:
            return self._cache[key]

        buf = io.BytesIO()
        try:
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(self.CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(self.SAMPLE_RATE)
                for chunk in self._voice.synthesize(text):
                    if self._interrupt.is_set():
                        return None
                    wf.writeframes(chunk.audio_int16_bytes)
        except Exception as e:
            print(f"[StreamingTTS] synthesis error: {e}")
            return None

        buf.seek(44)  # skip WAV header
        raw = np.frombuffer(buf.read(), dtype=np.int16).astype(np.float32) / 32768.0

        # cache management
        if len(self._cache_keys) >= self.CACHE_MAX:
            old = self._cache_keys.pop(0)
            self._cache.pop(old, None)
        self._cache[key] = raw
        self._cache_keys.append(key)
        return raw

    def _play(self, audio: np.ndarray):
        """Plays audio with interrupt capability every 20ms."""
        block = int(self.SAMPLE_RATE * 0.02)  # 20ms blocks
        pos = 0
        with sd.OutputStream(
            samplerate=self.SAMPLE_RATE,
            channels=self.CHANNELS,
            dtype="float32",
        ) as stream:
            while pos < len(audio):
                if self._interrupt.is_set():
                    stream.abort()
                    return
                end = min(pos + block, len(audio))
                stream.write(audio[pos:end])
                pos = end

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [p.strip() for p in parts if p.strip()]
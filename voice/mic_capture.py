# voice/mic_capture.py
import queue
import threading
import numpy as np
import sounddevice as sd
from dataclasses import dataclass


@dataclass
class AudioChunk:
    pcm: np.ndarray          # float32, shape (N,), sr=16000
    timestamp: float


class MicCapture:
    """
    Thread-safe mic capture. Produces AudioChunk objects at ~10ms intervals.
    Completely decoupled from VAD and ASR — pure hardware abstraction.
    """

    SAMPLE_RATE = 16000
    BLOCK_MS = 10            # 160 samples per block

    def __init__(self, device_index: int = 1, maxsize: int = 500):
        self._q: queue.Queue[AudioChunk] = queue.Queue(maxsize=maxsize)
        self._device = device_index
        self._stream: sd.RawInputStream | None = None
        self._running = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            block = int(self.SAMPLE_RATE * self.BLOCK_MS / 1000)
            self._stream = sd.RawInputStream(
                samplerate=self.SAMPLE_RATE,
                blocksize=block,
                device=self._device,
                dtype="int16",
                channels=1,
                latency="low",
                callback=self._cb,
            )
            self._stream.start()

    def stop(self):
        with self._lock:
            self._running = False
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None

    def get(self, timeout: float = 0.05) -> AudioChunk | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    # ------------------------------------------------------------------
    def _cb(self, indata, frames, time_info, status):
        import time
        if not self._running:
            return
        pcm = np.frombuffer(bytes(indata), dtype=np.int16).astype(np.float32) / 32768.0
        chunk = AudioChunk(pcm=pcm, timestamp=time.monotonic())
        try:
            self._q.put_nowait(chunk)
        except queue.Full:
            self._q.get_nowait()     # drop oldest, never block mic ISR
            self._q.put_nowait(chunk)
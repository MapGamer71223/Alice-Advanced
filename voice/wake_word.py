# voice/wake_word.py
import pvporcupine
import numpy as np
import threading
import queue
from PyQt5.QtCore import QObject, pyqtSignal


class WakeWordDetector(QObject):
    """
    Runs on shared MicCapture stream (not a separate stream).
    Connects to VoiceController to gate ASR activation.
    """
    detected = pyqtSignal()

    PORCUPINE_FRAME = 512   # samples per porcupine frame

    def __init__(self, keyword_path: str, access_key: str):
        super().__init__()
        self._porcupine = pvporcupine.create(
            access_key=access_key,
            keyword_paths=[keyword_path],
        )
        self._buf = np.array([], dtype=np.int16)
        self._enabled = True

    def process_chunk(self, pcm_float32: np.ndarray):
        """Called per MicCapture chunk (float32 → int16 for porcupine)."""
        if not self._enabled:
            return
        int16 = (pcm_float32 * 32767).astype(np.int16)
        self._buf = np.concatenate([self._buf, int16])

        while len(self._buf) >= self.PORCUPINE_FRAME:
            frame = self._buf[:self.PORCUPINE_FRAME]
            self._buf = self._buf[self.PORCUPINE_FRAME:]
            result = self._porcupine.process(frame.tolist())
            if result >= 0:
                self.detected.emit()

    def set_enabled(self, state: bool):
        self._enabled = state

    def cleanup(self):
        self._porcupine.delete()
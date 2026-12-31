# voice/voice_controller.py
from __future__ import annotations
import threading
import numpy as np
import torch
from PyQt5.QtCore import QObject, pyqtSignal

from voice.mic_capture import MicCapture
from voice.vad_engine import VADEngine, SpeechState
from voice.whisper_asr import WhisperASR, ASRResult
from voice.streaming_tts import StreamingTTS


class VoiceController(QObject):
    """
    Full-duplex voice controller.

    Signals:
      partial_transcript(str)   — interim text while speaking
      final_transcript(str)     — committed utterance
      tts_started()
      tts_finished()
      barge_in_detected()       — user spoke while Alice was speaking
    """

    partial_transcript = pyqtSignal(str)
    final_transcript   = pyqtSignal(str)
    tts_started        = pyqtSignal()
    tts_finished       = pyqtSignal()
    barge_in_detected  = pyqtSignal()

    # barge-in threshold: speech prob while TTS playing must exceed this
    BARGE_IN_THRESHOLD = 0.65
    BARGE_IN_FRAMES    = 4      # consecutive VAD frames above threshold

    def __init__(
        self,
        mic_device: int = 1,
        model_size: str = "small",
        tts_model: str  = "model.onnx",
        tts_config: str = "model.onnx.json",
    ):
        super().__init__()

        self._mic    = MicCapture(device_index=mic_device)
        self._vad    = VADEngine()
        self._asr    = WhisperASR(
            model_size=model_size,
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type="float16" if torch.cuda.is_available() else "int8",
            on_result=self._on_asr_result,
        )
        self._tts    = StreamingTTS(tts_model, tts_config)
        self._tts.on_done     = self._on_tts_done
        self._tts.on_sentence = lambda s: self.tts_started.emit()

        self._speech_buf: list[np.ndarray] = []
        self._is_tts_playing = False
        self._barge_frames   = 0
        self._enabled        = True
        self._started        = False   # internal started-guard (not a signal)

        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="VoiceCapture"
        )

    # ------------------------------------------------------------------
    def start(self):
        if self._started:
            return
        self._started = True
        self._mic.start()
        self._capture_thread.start()

    def stop(self):
        self._enabled = False
        self._mic.stop()
        self._asr.stop()
        self._tts.shutdown()
        if self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.0)

    # ------------------------------------------------------------------
    def speak(self, text: str):
        """Queue text for TTS. Starts immediately sentence-by-sentence."""
        if not text.strip():
            return
        self._is_tts_playing = True
        self._tts.speak(text)

    def interrupt_tts(self):
        """Externally interrupt TTS (e.g. Stop button)."""
        self._tts.interrupt()
        self._is_tts_playing = False
        self._vad.reset()
        self._barge_frames = 0

    # ------------------------------------------------------------------
    def _capture_loop(self):
        while self._enabled:
            chunk = self._mic.get(timeout=0.05)
            if chunk is None:
                continue

            frame = self._vad.process(chunk)
            if frame is None:
                continue

            # ── Barge-in detection ─────────────────────────────────────
            if self._is_tts_playing:
                if frame.prob >= self.BARGE_IN_THRESHOLD:
                    self._barge_frames += 1
                    if self._barge_frames >= self.BARGE_IN_FRAMES:
                        # Confirmed barge-in
                        self._tts.interrupt()
                        self._is_tts_playing = False
                        self._barge_frames = 0
                        self.barge_in_detected.emit()
                        self._vad.reset()
                else:
                    self._barge_frames = max(0, self._barge_frames - 1)
                # still collect audio for ASR during barge-in
                if frame.state == SpeechState.SPEAKING:
                    self._speech_buf.append(frame.pcm)
                    self._asr.feed_partial(frame.pcm)
                continue  # don't process further while TTS plays

            # ── Normal ASR routing ─────────────────────────────────────
            if frame.state in (SpeechState.ONSET, SpeechState.SPEAKING):
                self._speech_buf.append(frame.pcm)
                self._asr.feed_partial(frame.pcm)

            elif frame.state == SpeechState.SILENCE and self._speech_buf:
                # segment ended
                full = np.concatenate(self._speech_buf)
                self._speech_buf.clear()
                self._asr.feed_final(full)

    def _on_asr_result(self, result: ASRResult):
        if result.is_final:
            if result.text:
                self.final_transcript.emit(result.text)
        else:
            if result.text:
                self.partial_transcript.emit(result.text)

    def _on_tts_done(self):
        self._is_tts_playing = False
        self._vad.reset()
        self.tts_finished.emit()
# voice/whisper_asr.py
from __future__ import annotations
import threading
import queue
import time
import numpy as np
import torch
from dataclasses import dataclass
from typing import Callable
from faster_whisper import WhisperModel


@dataclass
class ASRResult:
    text: str
    is_final: bool
    latency_ms: float


class WhisperASR:
    """
    Dual-mode transcription:
      - PARTIAL: beam_size=1, greedy, every 600ms of new audio
      - FINAL:   beam_size=5, VAD-conditioned, triggered on speech end

    Runs in its own daemon thread. Results delivered via callback.
    Never blocks the voice capture loop.
    """

    PARTIAL_INTERVAL_S = 0.6
    MIN_FINAL_SAMPLES  = 8000   # 0.5s at 16kHz

    def __init__(
        self,
        model_size: str = "small",
        device: str | None = None,
        compute_type: str | None = None,
        language: str = "en",
        on_result: Callable[[ASRResult], None] | None = None,
    ):
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved_compute = compute_type or ("float16" if resolved_device == "cuda" else "int8")
        self._model = WhisperModel(model_size, device=resolved_device, compute_type=resolved_compute)

        self._language = language
        self._on_result = on_result

        self._segment_q: queue.Queue[tuple[np.ndarray, bool]] = queue.Queue()
        # (audio_array, is_final)

        self._partial_buf: list[np.ndarray] = []
        self._last_partial_t = 0.0
        self._running = True

        self._thread = threading.Thread(target=self._worker, daemon=True, name="WhisperASR")
        self._thread.start()

    # ------------------------------------------------------------------
    def feed_partial(self, pcm: np.ndarray):
        """Called for every SPEAKING VAD frame."""
        self._segment_q.put((pcm, False))

    def feed_final(self, pcm: np.ndarray):
        """Called once per speech segment end."""
        self._segment_q.put((pcm, True))

    def stop(self):
        self._running = False
        self._segment_q.put((np.zeros(1, dtype=np.float32), True))  # unblock

    # ------------------------------------------------------------------
    def _worker(self):
        partial_buf: list[np.ndarray] = []
        last_partial_t = 0.0

        while self._running:
            try:
                pcm, is_final = self._segment_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if is_final:
                # Flush partial buffer + new audio into final transcription
                if partial_buf or len(pcm) > self.MIN_FINAL_SAMPLES:
                    all_audio = np.concatenate(partial_buf + [pcm]) if partial_buf else pcm
                    partial_buf.clear()
                    last_partial_t = 0.0
                    self._transcribe(all_audio, is_final=True)
            else:
                partial_buf.append(pcm)
                now = time.monotonic()
                if now - last_partial_t >= self.PARTIAL_INTERVAL_S and len(partial_buf) > 3:
                    chunk = np.concatenate(partial_buf)
                    last_partial_t = now
                    self._transcribe(chunk, is_final=False)

    def _transcribe(self, audio: np.ndarray, is_final: bool):
        t0 = time.monotonic()
        beam = 5 if is_final else 1
        try:
            segs, _ = self._model.transcribe(
                audio,
                beam_size=beam,
                language=self._language,
                vad_filter=False,
                without_timestamps=True,
            )
            text = " ".join(s.text for s in segs).strip()
            text = self._clean(text)
        except Exception as e:
            print(f"[WhisperASR] transcribe error: {e}")
            return

        if not text:
            return

        latency = (time.monotonic() - t0) * 1000
        result = ASRResult(text=text, is_final=is_final, latency_ms=latency)

        if self._on_result:
            self._on_result(result)

    @staticmethod
    def _clean(text: str) -> str:
        import re
        text = re.sub(r'\b(uh+|um+|hmm+)\b', '', text, flags=re.I)
        text = re.sub(r'\b(\w+)( \1)+\b', r'\1', text)
        text = re.sub(r'\bhey\s+alice\b|\balice\b', '', text, flags=re.I)
        return re.sub(r'\s+', ' ', text).strip()
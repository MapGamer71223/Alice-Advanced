# voice/vad_engine.py
from __future__ import annotations
import threading
import numpy as np
import torch
from dataclasses import dataclass, field
from enum import Enum, auto


class SpeechState(Enum):
    SILENCE   = auto()
    ONSET     = auto()   # first 2 frames of speech (pre-roll)
    SPEAKING  = auto()
    TRAILING  = auto()   # speech ended, collecting tail


@dataclass
class VADFrame:
    pcm: np.ndarray
    prob: float
    state: SpeechState
    timestamp: float

class VADEngine:
    """
    Wraps Silero VAD with hysteresis state machine.
    Input: raw AudioChunk stream.
    Output: VADFrame with speech state classification.

    Key parameters (all tunable):
      onset_threshold   — prob above which speech STARTS    (default 0.5)
      offset_threshold  — prob below which silence starts   (default 0.35)
      onset_frames      — consecutive frames before SPEAKING declared (default 2)
      trailing_ms       — silence duration before segment closed      (default 600)
    """

    def __init__(
        self,
        onset_threshold: float  = 0.50,
        offset_threshold: float = 0.35,
        onset_frames: int       = 2,
        trailing_ms: int        = 600,
        sample_rate: int        = 16000,
    ):
        self._model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        self._model.eval()

        self._onset_thr  = onset_threshold
        self._offset_thr = offset_threshold
        self._onset_req  = onset_frames
        self._trailing_s = trailing_ms / 1000.0
        self._sr         = sample_rate

        self._state = SpeechState.SILENCE
        self._onset_count = 0
        self._silence_since: float | None = None
        self._lock = threading.Lock()
        self._pcm_buffer = np.array([], dtype=np.float32)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def process(self, chunk):

        self._pcm_buffer = np.concatenate(
            [self._pcm_buffer, chunk.pcm]
        )

        if len(self._pcm_buffer) < 512:
            return None

        pcm = self._pcm_buffer[:512]
        self._pcm_buffer = self._pcm_buffer[512:]

        t = torch.from_numpy(pcm).float()
        prob = float(self._model(t, self._sr).item())

        with self._lock:
            state = self._step(prob, chunk.timestamp)

        return VADFrame(
            pcm=pcm,
            prob=prob,
            state=state,
            timestamp=chunk.timestamp
        )

    def reset(self):
        with self._lock:
            self._state = SpeechState.SILENCE
            self._onset_count = 0
            self._silence_since = None
            self._model.reset_states()

    # ------------------------------------------------------------------
    def _step(self, prob: float, ts: float) -> SpeechState:
        if self._state == SpeechState.SILENCE:
            if prob >= self._onset_thr:
                self._onset_count += 1
                self._state = SpeechState.ONSET if self._onset_count < self._onset_req else SpeechState.SPEAKING
            else:
                self._onset_count = 0

        elif self._state in (SpeechState.ONSET, SpeechState.SPEAKING):
            if prob >= self._offset_thr:
                self._state = SpeechState.SPEAKING
                self._silence_since = None
            else:
                self._silence_since = ts
                self._state = SpeechState.TRAILING

        elif self._state == SpeechState.TRAILING:
            if prob >= self._onset_thr:
                self._state = SpeechState.SPEAKING
                self._silence_since = None
            elif self._silence_since and (ts - self._silence_since) > self._trailing_s:
                self._state = SpeechState.SILENCE
                self._onset_count = 0

        return self._state
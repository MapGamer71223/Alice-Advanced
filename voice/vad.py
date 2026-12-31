"""Silero voice-activity detection via onnxruntime (no torch). ~2 MB model, ~0.1 ms per 32 ms frame on CPU.

It answers one question per 32 ms of audio: "is a person talking right now?" That is what lets Alice
(a) wait for you to actually finish a sentence instead of cutting you off on a fixed timer, and
(b) notice you speaking while she is talking, so you can interrupt her like you would a person.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512                  # samples per VAD frame at 16 kHz (32 ms)
_CONTEXT = 64


class SileroVad:
    def __init__(self, model_path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, _CONTEXT), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        """frame: float32, exactly FRAME samples in [-1, 1]. Returns speech probability 0..1."""
        x = np.concatenate([self._ctx, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._ctx = x[:, -_CONTEXT:]
        return float(out[0][0])


def find_vad_model(root: Path) -> Optional[str]:
    for folder in (root / "models", root, root / "data"):
        p = folder / "silero_vad.onnx"
        if p.exists():
            return str(p)
    return None

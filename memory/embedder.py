"""Embedding backends. All return L2-normalised float32 matrices, so dot product == cosine."""
from __future__ import annotations

import hashlib
import logging
import re
import threading
from abc import ABC, abstractmethod
from typing import List

import numpy as np

_LOG = logging.getLogger(__name__)


class Embedder(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray: ...


class HashEmbedder(Embedder):
    """Dependency-free fallback: signed feature hashing of words + character trigrams."""
    name = "hash-v1"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _feats(self, text: str):
        words = re.findall(r"[a-z0-9']+", text.lower())
        for w in words:
            yield w, 1.0
        padded = f" {' '.join(words)} "
        for i in range(len(padded) - 2):
            yield padded[i:i + 3], 0.35

    def encode(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, t in enumerate(texts):
            for feat, w in self._feats(t):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += w if (h >> 63) & 1 else -w
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name, device=device)
        self.name = f"st:{model_name}@{device}"
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self._lock = threading.Lock()

    def encode(self, texts: List[str]) -> np.ndarray:
        with self._lock:
            vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                      show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


def make_embedder(model_name: str, device: str = "cpu") -> Embedder:
    try:
        return SentenceTransformerEmbedder(model_name, device)
    except Exception as exc:
        _LOG.warning("sentence-transformers unavailable (%s). Using hash embeddings (keyword-ish recall). "
                     "Install with: pip install sentence-transformers", exc)
        return HashEmbedder()

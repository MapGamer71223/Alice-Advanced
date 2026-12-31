"""In-memory brute-force cosine index (numpy). Thousands of memories => a few ms per query."""
from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._lock = threading.RLock()
        self._mat = np.zeros((256, dim), dtype="float32")
        self._ids: List[int] = []
        self._pos: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, vid: int) -> bool:
        return vid in self._pos

    def add(self, vid: int, vec: np.ndarray) -> None:
        vec = np.asarray(vec, dtype="float32").reshape(-1)
        if vec.shape[0] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vec.shape[0]}")
        with self._lock:
            if vid in self._pos:
                self._mat[self._pos[vid]] = vec
                return
            n = len(self._ids)
            if n == self._mat.shape[0]:
                self._mat = np.vstack([self._mat, np.zeros_like(self._mat)])
            self._mat[n] = vec
            self._ids.append(vid)
            self._pos[vid] = n

    def remove(self, vid: int) -> bool:
        with self._lock:
            pos = self._pos.pop(vid, None)
            if pos is None:
                return False
            last = len(self._ids) - 1
            if pos != last:
                moved = self._ids[last]
                self._mat[pos] = self._mat[last]
                self._ids[pos] = moved
                self._pos[moved] = pos
            self._ids.pop()
            return True

    def get(self, vid: int) -> Optional[np.ndarray]:
        with self._lock:
            pos = self._pos.get(vid)
            return None if pos is None else self._mat[pos].copy()

    def search(self, query: np.ndarray, k: int = 5, allowed: Optional[Iterable[int]] = None,
               excluded: Optional[Iterable[int]] = None) -> List[Tuple[int, float]]:
        q = np.asarray(query, dtype="float32").reshape(-1)
        with self._lock:
            n = len(self._ids)
            if n == 0:
                return []
            sims = self._mat[:n] @ q
            ids = np.asarray(self._ids)
            if allowed is not None:
                mask = np.isin(ids, np.fromiter(allowed, dtype=np.int64))
                sims = np.where(mask, sims, -2.0)
            if excluded is not None:
                sims[np.isin(ids, np.fromiter(excluded, dtype=np.int64))] = -2.0
            k = min(k, n)
            top = np.argpartition(-sims, k - 1)[:k]
            top = top[np.argsort(-sims[top])]
            return [(int(ids[i]), float(sims[i])) for i in top if sims[i] > -1.5]

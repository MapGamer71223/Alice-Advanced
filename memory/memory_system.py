"""Alice's memory: working / short-term / episodic / semantic (facts) / procedural + vector recall.

Public API is a superset of the old MemorySystem so existing UI code keeps working.

What changed (see docs/AUDIT.md for the full list):
  * one SQLite connection behind one lock (old code referenced a never-created thread-local => crash on init)
  * vectors live in SQLite and are searched with numpy; no FAISS file that can drift out of sync
  * only USER turns / episode summaries / notes are embedded (never Alice's own replies)
  * recall can exclude the turns already present in the prompt (no echoing the current message back)
  * conversation resumes after restart; old sessions are summarised into episodic memory on next start
  * facts: confidence is meaningful, value changes are logged, list-valued facts merge, delete works
  * embedding model loads in a background thread, so the window opens immediately
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from memory import db as dbmod
from memory.embedder import Embedder, make_embedder
from memory.fact_extractor import MULTI_VALUED, ExtractedFact
from memory.vector_index import VectorIndex

_LOG = logging.getLogger(__name__)

SHORT_TERM_MAX_TURNS = 40


@dataclass
class Turn:
    role: str
    content: str
    ts: float = field(default_factory=time.time)
    id: Optional[int] = None


@dataclass
class Fact:
    predicate: str
    object: str
    subject: str = "user"
    confidence: float = 1.0
    source: str = "conversation"
    source_turn: Optional[int] = None


@dataclass
class RetrievedMemory:
    text: str
    memory_type: str
    score: float                 # final ranking score
    importance: float
    ts: float
    similarity: float = 0.0
    id: int = 0                  # vector_store id
    foreign_id: int = 0


def _importance_for(text: str) -> float:
    words = len(text.split())
    return round(min(0.8, 0.35 + words / 60.0), 3)


class MemorySystem(QObject):
    memory_added = pyqtSignal(dict)
    facts_changed = pyqtSignal()

    def __init__(self, config, embedder: Optional[Embedder] = None, fact_extractor=None,
                 start_background: bool = True):
        super().__init__()
        self.cfg = config
        self.db_path = str(config.db_path)
        self._lock = threading.RLock()
        self._conn = dbmod.connect(self.db_path)
        dbmod.migrate(self._conn)

        self._short_term: List[Turn] = []
        self._working: Dict[str, str] = {}
        self.session_id = self._resume_or_start_session()

        self._embedder: Optional[Embedder] = embedder
        self._embedder_name_hint = embedder.name if embedder else f"st:{config.embed_model}"
        self._index: Optional[VectorIndex] = None
        self.embedder_ready = threading.Event()
        self._fact_extractor = fact_extractor

        self._tasks: "queue.Queue" = queue.Queue()        # embedding work
        self._fact_q: "queue.Queue" = queue.Queue()       # fact extraction (may wait on the LLM)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._background, name="memory-embed", daemon=True)
        self._fact_worker = threading.Thread(target=self._fact_loop, name="memory-facts", daemon=True)
        if start_background:
            self._worker.start()
            self._fact_worker.start()

    # ── session ───────────────────────────────────────────────────────────
    def _resume_or_start_session(self) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, MAX(ts) FROM short_term").fetchone()
        if row and row[0] and (time.time() - row[1]) < self.cfg.resume_session_minutes * 60:
            sid = row[0]
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id, role, content, ts FROM short_term WHERE session_id=? ORDER BY id DESC LIMIT ?",
                    (sid, SHORT_TERM_MAX_TURNS)).fetchall()
            self._short_term = [Turn(r[1], r[2], r[3], r[0]) for r in reversed(rows)]
            _LOG.info("Resumed session with %d turns", len(self._short_term))
            return sid
        return str(uuid.uuid4())

    # ── background worker (embedding + facts) ─────────────────────────────
    def _background(self):
        try:
            if self._embedder is None:
                self._embedder = make_embedder(self.cfg.embed_model, getattr(self.cfg, "embed_device", "cpu"))
            self._index = VectorIndex(self._embedder.dim)
            self._load_index()
            self.embedder_ready.set()
            _LOG.info("Memory ready: %d vectors (%s)", len(self._index), self._embedder.name)
        except Exception:
            _LOG.exception("Memory embedder failed to start; recall disabled")
            return
        while not self._stop.is_set():
            try:
                kind, payload = self._tasks.get(timeout=0.5)
            except queue.Empty:
                continue
            taken = 1
            try:
                batch = [payload]
                while len(batch) < 32:
                    try:
                        _k, p2 = self._tasks.get_nowait()
                    except queue.Empty:
                        break
                    batch.append(p2)
                    taken += 1
                self._embed_rows(batch)
            except Exception:
                _LOG.exception("memory embedding batch failed")
            finally:
                for _ in range(taken):
                    self._tasks.task_done()

    def _fact_loop(self):
        while not self._stop.is_set():
            try:
                text, turn_id = self._fact_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if self._fact_extractor:
                    self._extract_facts(text, turn_id)
            except Exception:
                _LOG.exception("fact extraction failed")
            finally:
                self._fact_q.task_done()

    def _load_index(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, embedding, emb_model FROM vector_store").fetchall()
        stale = []
        for vid, blob, model in rows:
            if blob is None or model != self._embedder.name or len(blob) != self._embedder.dim * 4:
                stale.append(vid)
            else:
                self._index.add(vid, np.frombuffer(blob, dtype="float32"))
        for vid in stale:                                   # backfill / re-embed after model change
            self._tasks.put(("embed", vid))
        if stale:
            _LOG.info("Re-embedding %d memories", len(stale))

    def _embed_rows(self, vids: List[int]):
        with self._lock:
            q = ",".join("?" * len(vids))
            rows = self._conn.execute(f"SELECT id, text FROM vector_store WHERE id IN ({q})", vids).fetchall()
        if not rows:
            return
        vecs = self._embedder.encode([r[1] for r in rows])
        with self._lock:
            for (vid, _), v in zip(rows, vecs):
                self._conn.execute("UPDATE vector_store SET embedding=?, emb_model=? WHERE id=?",
                                   (v.astype("float32").tobytes(), self._embedder.name, vid))
            self._conn.commit()
        for (vid, _), v in zip(rows, vecs):
            self._index.add(vid, v)

    def _queue_vector(self, memory_type: str, foreign_id: int, text: str, ts: float, importance: float) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO vector_store (memory_type, foreign_id, text, ts, importance) VALUES (?,?,?,?,?)",
                (memory_type, foreign_id, text, ts, importance))
            self._conn.commit()
            vid = cur.lastrowid
        self._tasks.put(("embed", vid))
        return vid

    def wait_until_idle(self, timeout: float = 5.0) -> bool:
        """Test helper: block until queued embedding work is done."""
        end = time.time() + timeout
        while time.time() < end:
            if self._tasks.unfinished_tasks == 0 and self._fact_q.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return False

    # ── working memory ────────────────────────────────────────────────────
    def set_working(self, key: str, value: str):
        self._working[key] = value

    def get_working(self, key: str, default: str = "") -> str:
        return self._working.get(key, default)

    # ── short-term (conversation) ─────────────────────────────────────────
    def add_turn(self, role: str, content: str) -> Turn:
        turn = Turn(role=role, content=content, ts=time.time())
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO short_term (role, content, ts, session_id) VALUES (?,?,?,?)",
                (role, content, turn.ts, self.session_id))
            self._conn.commit()
            turn.id = cur.lastrowid
        self._short_term.append(turn)
        if len(self._short_term) > SHORT_TERM_MAX_TURNS:
            self._short_term = self._short_term[-SHORT_TERM_MAX_TURNS:]

        if role == "user":
            if len(content.split()) >= 4:                   # skip "hi", "ok", "thanks"
                self._queue_vector("short_term", turn.id, content, turn.ts, _importance_for(content))
            if self._fact_extractor:
                self._fact_q.put((content, turn.id))
        self.memory_added.emit({"id": turn.id, "speaker": role, "text": content, "ts": turn.ts})
        return turn

    def add_reminder(self, label, due, daily=False):
        with self._lock, self._conn:
            return self._conn.execute("INSERT INTO reminders(label,due,daily) VALUES(?,?,?)",
                                      (label, due, daily)).lastrowid

    def pending_reminders(self):
        with self._lock:
            return self._conn.execute("SELECT id,label,due,daily FROM reminders ORDER BY due,id").fetchall()

    def cancel_reminder(self, reminder_id):
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM reminders WHERE id=?", (reminder_id,)).rowcount

    def take_due_reminders(self, now):
        with self._lock, self._conn:
            rows = self._conn.execute("SELECT id,label,due,daily FROM reminders WHERE due<=? ORDER BY due,id",
                                      (now,)).fetchall()
            labels = []
            for reminder_id, label, due, daily in rows:
                if daily:
                    today = datetime.fromtimestamp(now)
                    next_due = datetime.combine(today.date(), datetime.fromtimestamp(due).time())
                    if next_due <= today:
                        next_due += timedelta(days=1)
                    cur = self._conn.execute("UPDATE reminders SET due=? WHERE id=? AND due=?",
                                             (next_due.timestamp(), reminder_id, due))
                else:
                    cur = self._conn.execute("DELETE FROM reminders WHERE id=? AND due=?", (reminder_id, due))
                if cur.rowcount:
                    labels.append(label)
            return labels

    def get_recent_turns(self, n: int = 10) -> List[Turn]:
        return list(self._short_term[-n:])

    def get_recent(self, n: int = 30) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, ts FROM short_term ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [{"id": r[0], "speaker": r[1], "text": r[2], "ts": r[3]} for r in rows]

    def delete_memory(self, memory_id: int):
        """Delete one conversation turn everywhere (DB, vector index, in-RAM buffer)."""
        with self._lock:
            vids = [r[0] for r in self._conn.execute(
                "SELECT id FROM vector_store WHERE memory_type='short_term' AND foreign_id=?", (memory_id,))]
            self._conn.execute("DELETE FROM vector_store WHERE memory_type='short_term' AND foreign_id=?", (memory_id,))
            self._conn.execute("DELETE FROM short_term WHERE id=?", (memory_id,))
            self._conn.commit()
        for v in vids:
            if self._index:
                self._index.remove(v)
        self._short_term = [t for t in self._short_term if t.id != memory_id]

    def delete_vector(self, vector_id: int):
        with self._lock:
            row = self._conn.execute("SELECT memory_type, foreign_id FROM vector_store WHERE id=?", (vector_id,)).fetchone()
            self._conn.execute("DELETE FROM vector_store WHERE id=?", (vector_id,))
            if row and row[0] == "episodic":
                self._conn.execute("DELETE FROM episodic WHERE id=?", (row[1],))
            self._conn.commit()
        if self._index:
            self._index.remove(vector_id)
        if row and row[0] == "short_term":
            self.delete_memory(row[1])

    def counts(self) -> dict:
        with self._lock:
            c = self._conn
            return {
                "turns": c.execute("SELECT COUNT(*) FROM short_term").fetchone()[0],
                "facts": c.execute("SELECT COUNT(*) FROM semantic").fetchone()[0],
                "episodes": c.execute("SELECT COUNT(*) FROM episodic").fetchone()[0],
                "notes": c.execute("SELECT COUNT(*) FROM vector_store WHERE memory_type='note'").fetchone()[0],
                "vectors": len(self._index) if self._index else 0,
            }

    def count_memories(self) -> int:
        c = self.counts()
        return c["turns"] + c["facts"] + c["episodes"] + c["notes"]

    # ── semantic memory (facts) ───────────────────────────────────────────
    def store_fact(self, fact) -> None:
        now = time.time()
        pred, obj = fact.predicate, fact.object
        changed = False
        with self._lock:
            row = self._conn.execute(
                "SELECT id, object, confidence FROM semantic WHERE subject=? AND predicate=?",
                (fact.subject, pred)).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO semantic (subject,predicate,object,confidence,source,source_turn,created_at,updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (fact.subject, pred, obj, fact.confidence, fact.source,
                     getattr(fact, "source_turn", None), now, now))
                self._conn.execute("INSERT INTO fact_history (predicate, old_object, new_object, ts) VALUES (?,?,?,?)",
                                   (pred, None, obj, now))
                changed = True
            else:
                fid, old_obj, old_conf = row
                if pred in MULTI_VALUED:
                    vals = [v.strip() for v in old_obj.split(",") if v.strip()]
                    if obj.lower() not in [v.lower() for v in vals]:
                        vals.append(obj)
                        vals = vals[-8:]
                        new_obj, new_conf, changed = ", ".join(vals), max(old_conf, fact.confidence), True
                    else:
                        new_obj, new_conf = old_obj, min(1.0, old_conf + 0.05)
                elif obj.strip().lower() == old_obj.strip().lower():
                    new_obj, new_conf = old_obj, min(1.0, old_conf + 0.1)        # repeated => more certain
                elif fact.confidence >= old_conf - 0.15 or fact.source in ("explicit", "rule"):
                    new_obj, new_conf, changed = obj, fact.confidence, True       # newer statement wins
                    self._conn.execute("INSERT INTO fact_history (predicate, old_object, new_object, ts) VALUES (?,?,?,?)",
                                       (pred, old_obj, obj, now))
                else:
                    return                                                         # weak guess can't overwrite
                self._conn.execute(
                    "UPDATE semantic SET object=?, confidence=?, updated_at=?, source=?, source_turn=? WHERE id=?",
                    (new_obj, new_conf, now, fact.source, getattr(fact, "source_turn", None), fid))
            self._conn.commit()
        if changed:
            self.facts_changed.emit()

    def get_facts(self, subject: str = "user", min_confidence: Optional[float] = None) -> Dict[str, str]:
        mc = self.cfg.facts_min_confidence if min_confidence is None else min_confidence
        with self._lock:
            rows = self._conn.execute(
                "SELECT predicate, object FROM semantic WHERE subject=? AND confidence>=? ORDER BY updated_at DESC",
                (subject, mc)).fetchall()
        return {r[0]: r[1] for r in rows}

    def list_facts(self) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, predicate, object, confidence, source, updated_at FROM semantic ORDER BY updated_at DESC").fetchall()
        return [{"id": r[0], "predicate": r[1], "object": r[2], "confidence": r[3], "source": r[4], "ts": r[5]} for r in rows]

    def delete_fact(self, fact_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM semantic WHERE id=?", (fact_id,))
            self._conn.commit()
        self.facts_changed.emit()

    def forget_fact(self, key: str) -> int:
        key = key.strip().lower().replace(" ", "_")
        with self._lock:
            cur = self._conn.execute("DELETE FROM semantic WHERE predicate=? OR predicate LIKE ?", (key, f"%{key}%"))
            self._conn.commit()
        if cur.rowcount:
            self.facts_changed.emit()
        return cur.rowcount

    def format_facts_for_prompt(self, limit: int = 30) -> str:
        facts = list(self.get_facts().items())[:limit]
        if not facts:
            return ""
        return "Known facts about the user:\n" + "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in facts)

    # ── notes ("remember that ...") ───────────────────────────────────────
    def remember_note(self, text: str, importance: float = 0.9) -> int:
        vid = self._queue_vector("note", 0, text.strip(), time.time(), importance)
        with self._lock:
            self._conn.execute("UPDATE vector_store SET foreign_id=id WHERE id=?", (vid,))
            self._conn.commit()
        self.memory_added.emit({"id": 0, "speaker": "note", "text": text, "ts": time.time()})
        return vid

    def forget_note_like(self, text: str, min_score: float = 0.5) -> Optional[str]:
        hits = self.recall(text, top_k=1, min_score=min_score, types=("note",))
        if not hits:
            return None
        self.delete_vector(hits[0].id)
        return hits[0].text

    def list_notes(self) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, ts FROM vector_store WHERE memory_type='note' ORDER BY ts DESC").fetchall()
        return [{"id": r[0], "text": r[1], "ts": r[2]} for r in rows]

    # ── episodic ──────────────────────────────────────────────────────────
    def save_episode(self, summary: str, importance: float = 0.6, mood: Optional[str] = None,
                     session_id: Optional[str] = None, ts_start: Optional[float] = None,
                     ts_end: Optional[float] = None) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO episodic (session_id, summary, mood, importance, ts_start, ts_end) VALUES (?,?,?,?,?,?)",
                (session_id or self.session_id, summary, mood, importance, ts_start or now, ts_end or now))
            self._conn.commit()
            ep_id = cur.lastrowid
        self._queue_vector("episodic", ep_id, summary, ts_end or now, importance)
        return ep_id

    def list_episodes(self, n: int = 30) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, summary, mood, importance, ts_end FROM episodic ORDER BY ts_end DESC LIMIT ?", (n,)).fetchall()
        return [{"id": r[0], "summary": r[1], "mood": r[2], "importance": r[3], "ts": r[4]} for r in rows]

    def sessions_needing_summary(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute("""
                SELECT session_id FROM short_term
                 WHERE session_id != ? AND session_id NOT IN (SELECT session_id FROM episodic)
                 GROUP BY session_id
                HAVING SUM(role='user') >= ?
                 ORDER BY MIN(ts)""", (self.session_id, self.cfg.summarize_min_user_turns)).fetchall()
        return [r[0] for r in rows]

    def session_turns(self, session_id: str) -> List[Turn]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, ts FROM short_term WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        return [Turn(r[1], r[2], r[3], r[0]) for r in rows]

    # ── procedural ────────────────────────────────────────────────────────
    def get_active_rules(self, limit: int = 5) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT behavior FROM procedural WHERE enabled=1 ORDER BY priority ASC LIMIT ?", (limit,)).fetchall()
        return [r[0] for r in rows]

    def add_rule(self, trigger: str, behavior: str, priority: int = 5) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO procedural (trigger, behavior, priority, enabled) VALUES (?,?,?,1)",
                (trigger, behavior, priority))
            self._conn.commit()

    # ── recall ────────────────────────────────────────────────────────────
    def recall(self, query: str, top_k: int = 5, min_score: float = 0.3,
               exclude_turn_ids: Optional[set] = None, types: Optional[tuple] = None) -> List[RetrievedMemory]:
        """Semantic search. Non-blocking: returns [] until the embedding model has finished loading."""
        if top_k <= 0 or not self.embedder_ready.is_set() or not self._index or not query.strip():
            return []
        qv = self._embedder.encode([query])[0]
        allowed = excluded = None
        with self._lock:
            if types:
                marks = ",".join("?" for _ in types)
                allowed = [r[0] for r in self._conn.execute(
                    f"SELECT id FROM vector_store WHERE memory_type IN ({marks})", types)]
            if exclude_turn_ids:
                marks = ",".join("?" for _ in exclude_turn_ids)
                excluded = [r[0] for r in self._conn.execute(
                    f"SELECT id FROM vector_store WHERE memory_type='short_term' AND foreign_id IN ({marks})",
                    tuple(exclude_turn_ids))]
        hits = self._index.search(qv, k=top_k * 6, allowed=allowed, excluded=excluded)
        if not hits:
            return []
        ids = [h[0] for h in hits if h[1] >= min_score]
        if not ids:
            return []
        with self._lock:
            ph = ",".join("?" * len(ids))
            rows = {r[0]: r for r in self._conn.execute(
                f"SELECT id, memory_type, foreign_id, text, ts, importance FROM vector_store WHERE id IN ({ph})", ids)}
        now = time.time()
        scored: List[RetrievedMemory] = []
        for vid, sim in hits:
            r = rows.get(vid)
            if sim < min_score or r is None:
                continue
            mtype, fid = r[1], r[2]
            if types and mtype not in types:
                continue
            if mtype == "short_term" and exclude_turn_ids and fid in exclude_turn_ids:
                continue
            age_days = max(0.0, (now - r[4]) / 86400)
            recency = 0.5 ** (age_days / 30.0)                       # 30-day half-life
            final = 0.75 * sim + 0.15 * r[5] + 0.10 * recency
            scored.append(RetrievedMemory(text=r[3], memory_type=mtype, score=final, importance=r[5],
                                          ts=r[4], similarity=sim, id=vid, foreign_id=fid))
        scored.sort(key=lambda m: -m.score)
        chosen: List[RetrievedMemory] = []
        chosen_vectors = []
        for m in scored:                                             # drop near-duplicates
            mv = self._index.get(m.id)
            if mv is None:
                continue
            if any(float(mv @ other) > 0.93 for other in chosen_vectors):
                continue
            chosen.append(m)
            chosen_vectors.append(mv)
            if len(chosen) >= top_k:
                break
        return chosen

    # ── facts worker ──────────────────────────────────────────────────────
    def _extract_facts(self, text: str, turn_id: int):
        for f in self._fact_extractor.extract(text):
            f.source_turn = turn_id
            self.store_fact(f)

    def set_fact_extractor(self, extractor):
        self._fact_extractor = extractor

    # ── shutdown ──────────────────────────────────────────────────────────
    def close(self):
        self._stop.set()
        for t in (self._worker, self._fact_worker):
            if t.is_alive():
                t.join(timeout=3)
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass

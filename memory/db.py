"""SQLite schema and migrations.

The schema is embedded here (the old code referenced an undefined INLINE_SCHEMA fallback).
`PRAGMA user_version` tracks the version, so old databases upgrade in place and keep their data.

Version history
  0  -> original Alice schema (tables short_term / semantic / episodic / procedural / vector_store)
  2  -> vectors stored in SQLite (vector_store.embedding), fact history table, assistant turns
        no longer embedded (they caused the echo-chamber effect in recall)
"""
from __future__ import annotations

import logging
import sqlite3

_LOG = logging.getLogger(__name__)
SCHEMA_VERSION = 2

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    due REAL NOT NULL,
    daily INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_reminder_due ON reminders(due);

CREATE TABLE IF NOT EXISTS working_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS short_term (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    ts REAL NOT NULL,
    session_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_st_session ON short_term(session_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_st_ts ON short_term(ts DESC);

CREATE TABLE IF NOT EXISTS episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    mood TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    ts_start REAL NOT NULL,
    ts_end REAL NOT NULL,
    embedding_id INTEGER
);

CREATE TABLE IF NOT EXISTS semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL DEFAULT 'user',
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT,
    source_turn INTEGER,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(subject, predicate)
);
CREATE INDEX IF NOT EXISTS idx_sem_predicate ON semantic(predicate);

CREATE TABLE IF NOT EXISTS procedural (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger TEXT NOT NULL UNIQUE,
    behavior TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 5,
    enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS vector_store (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_type TEXT NOT NULL,          -- 'short_term' (user turns) | 'episodic' | 'note'
    foreign_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    ts REAL NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    embedding BLOB,
    emb_model TEXT
);
CREATE INDEX IF NOT EXISTS idx_vs_type ON vector_store(memory_type, importance DESC);
CREATE INDEX IF NOT EXISTS idx_vs_foreign ON vector_store(memory_type, foreign_id);

CREATE TABLE IF NOT EXISTS fact_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    predicate TEXT NOT NULL,
    old_object TEXT,
    new_object TEXT NOT NULL,
    ts REAL NOT NULL
);
"""


def _columns(conn: sqlite3.Connection, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    conn.executescript(BASE_SCHEMA)                      # idempotent; creates anything missing

    if version < 2:
        cols = _columns(conn, "vector_store")
        if "embedding" not in cols:
            conn.execute("ALTER TABLE vector_store ADD COLUMN embedding BLOB")
        if "emb_model" not in cols:
            conn.execute("ALTER TABLE vector_store ADD COLUMN emb_model TEXT")
        # Assistant turns were embedded in v0; recalling Alice's own (often wrong) replies as
        # "memories" reinforces hallucinations. Drop those vectors.
        cur = conn.execute(
            "DELETE FROM vector_store WHERE memory_type='short_term' AND foreign_id IN "
            "(SELECT id FROM short_term WHERE role='assistant')")
        if cur.rowcount:
            _LOG.info("Migration: removed %d assistant-turn vectors", cur.rowcount)
        # Same utterance saved twice by the old double-submit bug: keep the first.
        conn.execute("""
            DELETE FROM short_term WHERE id IN (
                SELECT b.id FROM short_term a JOIN short_term b
                  ON a.session_id=b.session_id AND a.role='user' AND b.role='user'
                 AND a.content=b.content AND b.id>a.id AND b.ts-a.ts < 1.0)""")
        conn.execute("DELETE FROM vector_store WHERE memory_type='short_term' AND foreign_id NOT IN (SELECT id FROM short_term)")
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.commit()
        _LOG.info("Database migrated to schema v%d", SCHEMA_VERSION)

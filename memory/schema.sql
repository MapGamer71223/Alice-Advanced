
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

-- ── WORKING MEMORY (current session context) ──────────────────────────────
CREATE TABLE IF NOT EXISTS working_memory (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    key         TEXT NOT NULL UNIQUE,       -- "current_topic", "user_goal", etc.
    value       TEXT NOT NULL,
    updated_at  REAL NOT NULL
);

-- ── SHORT-TERM MEMORY (recent conversation buffer, auto-expires) ───────────
CREATE TABLE IF NOT EXISTS short_term (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    role        TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
    content     TEXT NOT NULL,
    ts          REAL NOT NULL,
    session_id  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_st_session ON short_term(session_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_st_ts ON short_term(ts DESC);

-- ── EPISODIC MEMORY (summarized conversation episodes) ────────────────────
CREATE TABLE IF NOT EXISTS episodic (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    summary     TEXT NOT NULL,
    mood        TEXT,
    importance  REAL NOT NULL DEFAULT 0.5,  -- 0.0 to 1.0
    ts_start    REAL NOT NULL,
    ts_end      REAL NOT NULL,
    embedding_id INTEGER                    -- FK to vector store
);

-- ── SEMANTIC MEMORY (user facts) ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS semantic (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject     TEXT NOT NULL DEFAULT 'user',
    predicate   TEXT NOT NULL,              -- "favorite_game", "studies_at", etc.
    object      TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 1.0,
    source      TEXT,                       -- "conversation", "explicit", "inferred"
    source_turn INTEGER,                    -- short_term.id that produced this
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    UNIQUE(subject, predicate)              -- one fact per predicate, ON CONFLICT REPLACE
);
CREATE INDEX IF NOT EXISTS idx_sem_predicate ON semantic(predicate);
CREATE INDEX IF NOT EXISTS idx_sem_subject ON semantic(subject);

-- ── PROCEDURAL MEMORY (how Alice behaves) ─────────────────────────────────
CREATE TABLE IF NOT EXISTS procedural (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger     TEXT NOT NULL UNIQUE,       -- "user_asks_time", "user_sad", etc.
    behavior    TEXT NOT NULL,              -- "respond with empathy first"
    priority    INTEGER NOT NULL DEFAULT 5, -- 1 = highest
    enabled     INTEGER NOT NULL DEFAULT 1
);

-- ── LONG-TERM VECTOR INDEX (all embeddable memories) ─────────────────────
-- Used as the source-of-truth ID for FAISS/HNSW
CREATE TABLE IF NOT EXISTS vector_store (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_type TEXT NOT NULL,              -- "short_term","episodic","semantic"
    foreign_id  INTEGER NOT NULL,           -- id in the respective table
    text        TEXT NOT NULL,              -- text that was embedded
    ts          REAL NOT NULL,
    importance  REAL NOT NULL DEFAULT 0.5
);
CREATE INDEX IF NOT EXISTS idx_vs_type ON vector_store(memory_type, importance DESC);

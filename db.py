"""SQLite persistence for users, submissions, photos, triage results and conversations.

Ownership: every submission and conversation has an owner_id. Functions that read or change them
take an optional owner_id; when it is given, rows owned by someone else behave exactly like rows
that do not exist (None / no-op), so the API answers 404 rather than revealing that the id exists.
owner_id=None means unrestricted and is only used for admins (submissions) and background jobs.

Single instance + one gunicorn worker, so SQLite on an EBS-backed Docker volume is enough
(see DEPLOY.md). WAL mode lets the background triage thread write while pages read.
"""
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "data", "triage.db"))

# AI outcome of a submission.
STATUS_PROCESSING = "processing"
STATUS_READY = "ready"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_FAILED = "failed"
STATUSES = (STATUS_PROCESSING, STATUS_READY, STATUS_NEEDS_REVIEW, STATUS_FAILED)

# Human decision, independent of the AI outcome.
DECISIONS = ("pending", "approved", "rejected")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    with connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id              TEXT PRIMARY KEY,
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                address         TEXT NOT NULL,
                postcode        TEXT,
                description     TEXT NOT NULL,
                status          TEXT NOT NULL,
                result_json     TEXT,
                review_reasons  TEXT NOT NULL DEFAULT '[]',
                error           TEXT,
                model_id        TEXT,
                prompt_version  TEXT,
                input_tokens    INTEGER,
                output_tokens   INTEGER,
                latency_ms      INTEGER,
                decision        TEXT NOT NULL DEFAULT 'pending',
                reviewer_note   TEXT,
                decided_at      TEXT
            );
            CREATE TABLE IF NOT EXISTS photos (
                submission_id   TEXT NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
                idx             INTEGER NOT NULL,          -- 1-based, as shown to the model
                storage_key     TEXT NOT NULL,
                content_type    TEXT NOT NULL,
                width           INTEGER,
                height          INTEGER,
                bytes           INTEGER,
                original_name   TEXT,
                PRIMARY KEY (submission_id, idx)
            );
            CREATE INDEX IF NOT EXISTS idx_sub_created ON submissions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_sub_status ON submissions(status);
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                username        TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash   TEXT NOT NULL,
                role            TEXT NOT NULL DEFAULT 'user',   -- 'user' | 'admin' (reviewer: sees every submission)
                created_at      TEXT NOT NULL,
                last_login_at   TEXT
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id              TEXT PRIMARY KEY,
                owner_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                submission_id   TEXT REFERENCES submissions(id) ON DELETE CASCADE,  -- NULL = general question
                title           TEXT NOT NULL,
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_conv_owner ON conversations(owner_id, updated_at DESC);
            CREATE TABLE IF NOT EXISTS messages (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role            TEXT NOT NULL,                  -- 'user' | 'assistant'
                content         TEXT NOT NULL,
                citations_json  TEXT NOT NULL DEFAULT '[]',
                notes_json      TEXT NOT NULL DEFAULT '[]',     -- grounding notes (e.g. a citation dropped)
                trace_json      TEXT,
                status          TEXT NOT NULL DEFAULT 'ok',     -- 'ok' | 'failed'
                model_id        TEXT,
                input_tokens    INTEGER,
                output_tokens   INTEGER,
                latency_ms      INTEGER,
                created_at      TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
            -- Per-user memory (chat.py, final project phase 5): lasting preferences and facts the user
            -- asked the assistant to remember. Private to the user, admins included.
            CREATE TABLE IF NOT EXISTS memories (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                text            TEXT NOT NULL,
                source          TEXT NOT NULL,                  -- 'assistant' (remember_preference) | 'user'
                conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
                created_at      TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_mem_owner ON memories(owner_id, id);
            -- Observability (observability.py, phase 6): one trace per request or background job.
            CREATE TABLE IF NOT EXISTS traces (
                request_id        TEXT PRIMARY KEY,
                kind              TEXT NOT NULL,                -- 'http' | 'chat' | 'triage' | 'ingest'
                owner_id          INTEGER,                      -- who it belongs to (NULL: system)
                subject           TEXT,                         -- conversation / submission / document id
                parent_request_id TEXT,                         -- the request that started a background job
                status            TEXT NOT NULL,
                started_at        REAL NOT NULL,                -- unix seconds
                duration_ms       INTEGER,
                input_tokens      INTEGER,
                output_tokens     INTEGER,
                cost_usd          REAL,
                errors            INTEGER,
                fallbacks         INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at DESC);
            CREATE TABLE IF NOT EXISTS spans (
                id                TEXT NOT NULL,
                request_id        TEXT NOT NULL REFERENCES traces(request_id) ON DELETE CASCADE,
                parent_id         TEXT,
                kind              TEXT NOT NULL,
                name              TEXT NOT NULL,
                start             REAL NOT NULL,
                duration_ms       INTEGER NOT NULL,
                status            TEXT NOT NULL,
                attrs_json        TEXT NOT NULL,
                PRIMARY KEY (request_id, id)
            );

            -- Knowledge base (docstore.py / ingest.py). A document has versions; exactly one ready
            -- version is current. Retrieval uses the current version of documents that are not archived.
            CREATE TABLE IF NOT EXISTS documents (
                id               TEXT PRIMARY KEY,               -- slug, also the prefix of chunk ids
                title            TEXT NOT NULL,
                publisher        TEXT,
                source_url       TEXT,
                category         TEXT NOT NULL DEFAULT 'other',
                tags_json        TEXT NOT NULL DEFAULT '[]',
                language         TEXT,
                label_source     TEXT,                           -- ai | rules | file | manual | failed
                label_confidence REAL,
                current_version  INTEGER,
                archived         INTEGER NOT NULL DEFAULT 0,
                created_by       INTEGER REFERENCES users(id) ON DELETE SET NULL,
                created_at       TEXT NOT NULL,
                updated_at       TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS document_versions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id           TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                version          INTEGER NOT NULL,
                status           TEXT NOT NULL,   -- queued extracting labeling chunking embedding ready failed superseded
                error            TEXT,
                filename         TEXT NOT NULL,
                format           TEXT,
                size_bytes       INTEGER,
                file_hash        TEXT NOT NULL,                  -- sha256 of the uploaded bytes
                content_hash     TEXT,                           -- sha256 of the extracted Markdown
                page_count       INTEGER,
                original_key     TEXT,
                md_key           TEXT,
                json_key         TEXT,
                uploaded_by      INTEGER REFERENCES users(id) ON DELETE SET NULL,
                uploaded_at      TEXT NOT NULL,
                finished_at      TEXT,
                stats_json       TEXT NOT NULL DEFAULT '{}',
                trace_json       TEXT NOT NULL DEFAULT '[]',
                UNIQUE (doc_id, version)
            );
            CREATE INDEX IF NOT EXISTS idx_docver_hash ON document_versions(file_hash);
            CREATE TABLE IF NOT EXISTS doc_chunks (
                version_id       INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
                n                INTEGER NOT NULL,
                chunk_id         TEXT NOT NULL,                  -- "<doc_id>#<n>", what the model cites
                heading          TEXT,
                text             TEXT NOT NULL,
                embed_hash       TEXT NOT NULL,                  -- sha256 of the embedding input
                PRIMARY KEY (version_id, n)
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                embed_hash       TEXT NOT NULL,
                model            TEXT NOT NULL,
                vector           BLOB NOT NULL,
                created_at       TEXT NOT NULL,
                PRIMARY KEY (embed_hash, model)
            );
            DROP TABLE IF EXISTS kb_chunks;                      -- the second project's hand-built index
            DROP TABLE IF EXISTS kb_meta;
            """
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(submissions)")}
        if "owner_id" not in cols:  # migration: per-user ownership (final project, phase 1)
            conn.execute("ALTER TABLE submissions ADD COLUMN owner_id INTEGER REFERENCES users(id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sub_owner ON submissions(owner_id, created_at DESC)")
        if "trace_json" not in cols:  # migration: agent trace (phase 2)
            conn.execute("ALTER TABLE submissions ADD COLUMN trace_json TEXT")
        for col in ("cache_read_tokens", "cache_write_tokens"):  # migration: prompt caching
            if col not in cols:
                conn.execute(f"ALTER TABLE submissions ADD COLUMN {col} INTEGER")
        for table, col in (("messages", "request_id"), ("submissions", "trace_request_id"),
                           ("document_versions", "request_id")):   # migration: trace links (phase 6)
            if col not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")
        conv_cols = {r["name"] for r in conn.execute("PRAGMA table_info(conversations)")}
        for col, kind in (("summary", "TEXT"), ("summary_upto", "INTEGER"), ("summary_tokens", "INTEGER")):
            if col not in conv_cols:  # migration: summaries of older turns (phase 5)
                conn.execute(f"ALTER TABLE conversations ADD COLUMN {col} {kind}")
        conn.execute(
            "UPDATE document_versions SET status = 'failed', error = ?, finished_at = ? "
            "WHERE status IN ('queued', 'extracting', 'labeling', 'chunking', 'embedding')",
            ("Ingestion was interrupted by a server restart. Retry it.", now()))
        # A restart kills in-flight background jobs: don't leave them spinning forever.
        conn.execute(
            "UPDATE submissions SET status = ?, error = ?, updated_at = ? WHERE status = ?",
            (STATUS_FAILED, "Processing was interrupted by a server restart. Retry it.", now(), STATUS_PROCESSING),
        )


def new_id():
    return uuid.uuid4().hex


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------
ROLES = ("user", "admin")


def get_user(user_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def get_user_by_name(username):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def upsert_user(username, password_hash, role="user"):
    """Create the user, or update their password hash and role. Returns the user id."""
    if role not in ROLES:
        raise ValueError(f"Unknown role {role}")
    with connect() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(username) DO UPDATE SET password_hash = excluded.password_hash, role = excluded.role",
            (username, password_hash, role, now()),
        )
        return conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()[0]


def touch_login(user_id):
    with connect() as conn:
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now(), user_id))


def claim_unowned_submissions(owner_id):
    """Give submissions created before users existed to one owner. Returns how many moved."""
    with connect() as conn:
        return conn.execute("UPDATE submissions SET owner_id = ? WHERE owner_id IS NULL", (owner_id,)).rowcount


# --------------------------------------------------------------------------
# Submissions
# --------------------------------------------------------------------------
def create_submission(sid, data, photos, owner_id=None):
    ts = now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO submissions (id, created_at, updated_at, address, postcode, description, status, owner_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, ts, ts, data.address, data.postcode, data.description, STATUS_PROCESSING, owner_id),
        )
        conn.executemany(
            "INSERT INTO photos (submission_id, idx, storage_key, content_type, width, height, bytes, original_name) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(sid, p["idx"], p["key"], p["content_type"], p["width"], p["height"],
              p["bytes"], p["original_name"]) for p in photos],
        )
    return sid


def _owner_clause(owner_id, column="owner_id"):
    return ("", []) if owner_id is None else (f" AND {column} = ?", [owner_id])


def get_submission(sid, owner_id=None):
    where, args = _owner_clause(owner_id)
    with connect() as conn:
        row = conn.execute(f"SELECT * FROM submissions WHERE id = ?{where}", [sid, *args]).fetchone()
        if not row:
            return None
        photos = conn.execute(
            "SELECT idx, storage_key, content_type, width, height, bytes, original_name "
            "FROM photos WHERE submission_id = ? ORDER BY idx", (sid,)
        ).fetchall()
    sub = dict(row)
    sub["result"] = json.loads(sub.pop("result_json")) if sub.get("result_json") else None
    sub["review_reasons"] = json.loads(sub["review_reasons"] or "[]")
    sub["trace"] = json.loads(sub.pop("trace_json") or "[]")
    sub["photos"] = [dict(p) for p in photos]
    return sub


def list_submissions(status=None, limit=200, owner_id=None):
    sql = ("SELECT s.id, s.created_at, s.address, s.postcode, s.status, s.decision, s.review_reasons, s.owner_id, "
           "(SELECT username FROM users u WHERE u.id = s.owner_id) AS owner, "
           "json_extract(s.result_json, '$.overall_condition') AS overall_condition, "
           "json_extract(s.result_json, '$.confidence') AS confidence, "
           "(SELECT COUNT(*) FROM photos p WHERE p.submission_id = s.id) AS photo_count "
           "FROM submissions s WHERE 1 = 1")
    args = []
    if status:
        sql += " AND s.status = ?"
        args.append(status)
    if owner_id is not None:
        sql += " AND s.owner_id = ?"
        args.append(owner_id)
    sql += " ORDER BY s.created_at DESC LIMIT ?"
    args.append(limit)
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["review_reasons"] = json.loads(d["review_reasons"] or "[]")
        out.append(d)
    return out


def counts(owner_id=None):
    where, args = _owner_clause(owner_id)
    with connect() as conn:
        rows = conn.execute(f"SELECT status, COUNT(*) AS n FROM submissions WHERE 1 = 1{where} GROUP BY status",
                            args).fetchall()
        awaiting = conn.execute(
            f"SELECT COUNT(*) FROM submissions WHERE status = ? AND decision = 'pending'{where}",
            [STATUS_NEEDS_REVIEW, *args]).fetchone()[0]
    out = {r["status"]: r["n"] for r in rows}
    out["awaiting_review"] = awaiting  # needs review and nobody has decided yet
    return out


def save_result(sid, *, status, result, review_reasons, model_id, prompt_version,
                input_tokens, output_tokens, latency_ms, trace, cache_read_tokens=0, cache_write_tokens=0):
    with connect() as conn:
        conn.execute(
            "UPDATE submissions SET status = ?, result_json = ?, review_reasons = ?, error = NULL, "
            "model_id = ?, prompt_version = ?, input_tokens = ?, output_tokens = ?, latency_ms = ?, "
            "trace_json = ?, cache_read_tokens = ?, cache_write_tokens = ?, updated_at = ? WHERE id = ?",
            (status, json.dumps(result), json.dumps(review_reasons), model_id, prompt_version,
             input_tokens, output_tokens, latency_ms, json.dumps(trace), cache_read_tokens, cache_write_tokens,
             now(), sid),
        )


def save_failure(sid, error, latency_ms=None, trace=None, input_tokens=None, output_tokens=None):
    with connect() as conn:
        conn.execute(
            "UPDATE submissions SET status = ?, error = ?, latency_ms = ?, trace_json = ?, result_json = NULL, "
            "review_reasons = '[]', input_tokens = ?, output_tokens = ?, updated_at = ? WHERE id = ?",
            (STATUS_FAILED, error, latency_ms, json.dumps(trace or []), input_tokens, output_tokens, now(), sid),
        )


def mark_processing(sid):
    with connect() as conn:
        cur = conn.execute(
            "UPDATE submissions SET status = ?, error = NULL, updated_at = ? WHERE id = ? AND status != ?",
            (STATUS_PROCESSING, now(), sid, STATUS_PROCESSING),
        )
        return cur.rowcount == 1


def save_decision(sid, decision, note):
    with connect() as conn:
        cur = conn.execute(
            "UPDATE submissions SET decision = ?, reviewer_note = ?, decided_at = ?, updated_at = ? WHERE id = ?",
            (decision, note, now(), now(), sid),
        )
        return cur.rowcount == 1


def delete_submission(sid, owner_id=None):
    """Delete a submission (photos and conversations cascade). Returns its photo storage keys, or None."""
    where, args = _owner_clause(owner_id)
    with connect() as conn:
        if not conn.execute(f"SELECT 1 FROM submissions WHERE id = ?{where}", [sid, *args]).fetchone():
            return None
        keys = [r["storage_key"] for r in
                conn.execute("SELECT storage_key FROM photos WHERE submission_id = ?", (sid,))]
        conn.execute("DELETE FROM submissions WHERE id = ?", (sid,))
        return keys


# --------------------------------------------------------------------------
# Conversations (chat). Strictly private: always filtered by owner, admins included.
# --------------------------------------------------------------------------
def create_conversation(owner_id, title, submission_id=None):
    cid, ts = new_id(), now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, owner_id, submission_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", (cid, owner_id, submission_id, title, ts, ts))
    return get_conversation(cid, owner_id)


def _conversation_row(conn, cid, owner_id):
    row = conn.execute("SELECT * FROM conversations WHERE id = ? AND owner_id = ?", (cid, owner_id)).fetchone()
    return dict(row) if row else None


def get_conversation(cid, owner_id, with_messages=True):
    with connect() as conn:
        conv = _conversation_row(conn, cid, owner_id)
        if not conv:
            return None
        if with_messages:
            conv["messages"] = [_message(r) for r in conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (cid,))]
    return conv


def list_conversations(owner_id, submission_id=None, limit=100):
    sql = ("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
           "FROM conversations c WHERE c.owner_id = ?")
    args = [owner_id]
    if submission_id is not None:
        sql += " AND c.submission_id = ?"
        args.append(submission_id)
    sql += " ORDER BY c.updated_at DESC LIMIT ?"
    args.append(limit)
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def add_message(cid, role, content, *, citations=None, notes=None, trace=None, status="ok", model_id=None,
                input_tokens=None, output_tokens=None, latency_ms=None, request_id=None):
    ts = now()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, citations_json, notes_json, trace_json, status, "
            "model_id, input_tokens, output_tokens, latency_ms, created_at, request_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, role, content, json.dumps(citations or []), json.dumps(notes or []),
             json.dumps(trace) if trace is not None else None, status, model_id, input_tokens, output_tokens,
             latency_ms, ts, request_id))
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (ts, cid))
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _message(row)


def rename_conversation(cid, owner_id, title):
    with connect() as conn:
        return conn.execute("UPDATE conversations SET title = ? WHERE id = ? AND owner_id = ?",
                            (title, cid, owner_id)).rowcount == 1


def delete_conversation(cid, owner_id):
    with connect() as conn:
        return conn.execute("DELETE FROM conversations WHERE id = ? AND owner_id = ?", (cid, owner_id)).rowcount == 1


def set_submission_trace(sid, request_id):
    with connect() as conn:
        conn.execute("UPDATE submissions SET trace_request_id = ? WHERE id = ?", (request_id, sid))


# --------------------------------------------------------------------------
# Traces (observability.py)
# --------------------------------------------------------------------------
def save_trace(request_id, *, kind, owner_id, subject, parent_request_id, status, started, duration_ms,
               input_tokens, output_tokens, cost_usd, errors, fallbacks, spans):
    with connect() as conn:
        conn.execute("DELETE FROM spans WHERE request_id = ?", (request_id,))
        conn.execute(
            "INSERT OR REPLACE INTO traces (request_id, kind, owner_id, subject, parent_request_id, status, started_at, "
            "duration_ms, input_tokens, output_tokens, cost_usd, errors, fallbacks) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (request_id, kind, owner_id, subject, parent_request_id, status, started, duration_ms, input_tokens,
             output_tokens, cost_usd, errors, fallbacks))
        conn.executemany(
            "INSERT INTO spans (id, request_id, parent_id, kind, name, start, duration_ms, status, attrs_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(s["id"], request_id, s["parent_id"], s["kind"], s["name"], s["start"], s["duration_ms"], s["status"],
              json.dumps(s["attrs"], default=str)) for s in spans])


def get_trace(request_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM traces WHERE request_id = ?", (request_id,)).fetchone()
        if not row:
            return None
        trace = dict(row)
        trace["spans"] = [{**dict(r), "attrs": json.loads(r["attrs_json"])} for r in conn.execute(
            "SELECT id, parent_id, kind, name, start, duration_ms, status, attrs_json FROM spans "
            "WHERE request_id = ? ORDER BY start, rowid", (request_id,))]
        for sp in trace["spans"]:
            sp.pop("attrs_json", None)
        trace["children"] = [dict(r) for r in conn.execute(
            "SELECT request_id, kind, subject, status FROM traces WHERE parent_request_id = ? ORDER BY started_at",
            (request_id,))]
    return trace


def list_traces(owner_id=None, limit=50, kinds=None):
    sql, args = "SELECT * FROM traces WHERE kind != 'http'", []
    if owner_id is not None:
        sql += " AND owner_id = ?"
        args.append(owner_id)
    if kinds:
        sql += f" AND kind IN ({','.join('?' * len(kinds))})"
        args += list(kinds)
    sql += " ORDER BY started_at DESC LIMIT ?"
    args.append(limit)
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def set_conversation_summary(cid, owner_id, summary, upto_message_id, tokens):
    """Store the summary of every message up to and including upto_message_id."""
    with connect() as conn:
        return conn.execute(
            "UPDATE conversations SET summary = ?, summary_upto = ?, summary_tokens = ? WHERE id = ? AND owner_id = ?",
            (summary, upto_message_id, tokens, cid, owner_id)).rowcount == 1


# --------------------------------------------------------------------------
# Memory (per user)
# --------------------------------------------------------------------------
MAX_MEMORIES = 30


def list_memories(owner_id):
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, text, source, conversation_id, created_at FROM memories WHERE owner_id = ? ORDER BY id",
            (owner_id,))]


def add_memory(owner_id, text, source, conversation_id=None):
    """Returns (memory, created). An identical memory (ignoring case) is not stored twice."""
    with connect() as conn:
        row = conn.execute("SELECT id, text, source, conversation_id, created_at FROM memories "
                           "WHERE owner_id = ? AND lower(text) = lower(?)", (owner_id, text)).fetchone()
        if row:
            return dict(row), False
        if conn.execute("SELECT COUNT(*) FROM memories WHERE owner_id = ?", (owner_id,)).fetchone()[0] >= MAX_MEMORIES:
            raise ValueError(f"Memory is full ({MAX_MEMORIES} items). Delete some on the My memory page first.")
        cur = conn.execute("INSERT INTO memories (owner_id, text, source, conversation_id, created_at) "
                           "VALUES (?, ?, ?, ?, ?)", (owner_id, text, source, conversation_id, now()))
        row = conn.execute("SELECT id, text, source, conversation_id, created_at FROM memories WHERE id = ?",
                           (cur.lastrowid,)).fetchone()
    return dict(row), True


def delete_memory(owner_id, memory_id):
    with connect() as conn:
        return conn.execute("DELETE FROM memories WHERE id = ? AND owner_id = ?", (memory_id, owner_id)).rowcount == 1


def clear_memories(owner_id):
    with connect() as conn:
        return conn.execute("DELETE FROM memories WHERE owner_id = ?", (owner_id,)).rowcount


def _message(row):
    m = dict(row)
    m["citations"] = json.loads(m.pop("citations_json") or "[]")
    m["notes"] = json.loads(m.pop("notes_json") or "[]")
    m["trace"] = json.loads(m.pop("trace_json") or "null")
    return m

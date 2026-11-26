"""SQLite persistence for submissions, photos and triage results.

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
            """
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(submissions)")}
        if "trace_json" not in cols:  # migration: agent trace (phase 2)
            conn.execute("ALTER TABLE submissions ADD COLUMN trace_json TEXT")
        for col in ("cache_read_tokens", "cache_write_tokens"):  # migration: prompt caching
            if col not in cols:
                conn.execute(f"ALTER TABLE submissions ADD COLUMN {col} INTEGER")
        # A restart kills in-flight background jobs: don't leave them spinning forever.
        conn.execute(
            "UPDATE submissions SET status = ?, error = ?, updated_at = ? WHERE status = ?",
            (STATUS_FAILED, "Processing was interrupted by a server restart. Retry it.", now(), STATUS_PROCESSING),
        )


def new_id():
    return uuid.uuid4().hex


def create_submission(sid, data, photos):
    ts = now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO submissions (id, created_at, updated_at, address, postcode, description, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sid, ts, ts, data.address, data.postcode, data.description, STATUS_PROCESSING),
        )
        conn.executemany(
            "INSERT INTO photos (submission_id, idx, storage_key, content_type, width, height, bytes, original_name) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(sid, p["idx"], p["key"], p["content_type"], p["width"], p["height"],
              p["bytes"], p["original_name"]) for p in photos],
        )
    return sid


def get_submission(sid):
    with connect() as conn:
        row = conn.execute("SELECT * FROM submissions WHERE id = ?", (sid,)).fetchone()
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


def list_submissions(status=None, limit=200):
    sql = ("SELECT s.id, s.created_at, s.address, s.postcode, s.status, s.decision, s.review_reasons, "
           "json_extract(s.result_json, '$.overall_condition') AS overall_condition, "
           "json_extract(s.result_json, '$.confidence') AS confidence, "
           "(SELECT COUNT(*) FROM photos p WHERE p.submission_id = s.id) AS photo_count "
           "FROM submissions s")
    args = []
    if status:
        sql += " WHERE s.status = ?"
        args.append(status)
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


def counts():
    with connect() as conn:
        rows = conn.execute("SELECT status, COUNT(*) AS n FROM submissions GROUP BY status").fetchall()
        awaiting = conn.execute(
            "SELECT COUNT(*) FROM submissions WHERE status = ? AND decision = 'pending'", (STATUS_NEEDS_REVIEW,)
        ).fetchone()[0]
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


def delete_submission(sid):
    with connect() as conn:
        keys = [r["storage_key"] for r in
                conn.execute("SELECT storage_key FROM photos WHERE submission_id = ?", (sid,))]
        cur = conn.execute("DELETE FROM submissions WHERE id = ?", (sid,))
        return keys if cur.rowcount else None

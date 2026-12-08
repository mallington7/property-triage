"""SQL for the knowledge-base document store (tables are created in db.init_db).

documents  1-* document_versions  1-* doc_chunks  *-1 embeddings (by embed_hash + model)
"""
import json
import re

import db
from db import connect, now

IN_PROGRESS = ("queued", "extracting", "labeling", "chunking", "embedding")


def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:60].strip("-")
    return slug or "document"


def unique_doc_id(base):
    base = slugify(base)
    with connect() as conn:
        taken = {r[0] for r in conn.execute("SELECT id FROM documents WHERE id = ? OR id LIKE ?", (base, f"{base}-%"))}
    if base not in taken:
        return base
    n = 2
    while f"{base}-{n}" in taken:
        n += 1
    return f"{base}-{n}"


# --------------------------------------------------------------------------
# Documents and versions
# --------------------------------------------------------------------------
def create_document(doc_id, title, created_by, publisher=None, source_url=None):
    ts = now()
    with connect() as conn:
        conn.execute("INSERT INTO documents (id, title, publisher, source_url, created_by, created_at, updated_at) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?)", (doc_id, title, publisher, source_url, created_by, ts, ts))


def create_version(doc_id, *, filename, fmt, size_bytes, file_hash, uploaded_by):
    with connect() as conn:
        n = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM document_versions WHERE doc_id = ?",
                         (doc_id,)).fetchone()[0]
        cur = conn.execute(
            "INSERT INTO document_versions (doc_id, version, status, filename, format, size_bytes, file_hash, "
            "uploaded_by, uploaded_at) VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
            (doc_id, n, filename, fmt, size_bytes, file_hash, uploaded_by, now()))
        return cur.lastrowid, n


def update_version(version_id, **fields):
    for key in ("stats", "trace"):
        if key in fields:
            fields[f"{key}_json"] = json.dumps(fields.pop(key))
    cols = ", ".join(f"{k} = ?" for k in fields)
    with connect() as conn:
        conn.execute(f"UPDATE document_versions SET {cols} WHERE id = ?", [*fields.values(), version_id])


def update_document(doc_id, **fields):
    if "tags" in fields:
        fields["tags_json"] = json.dumps(fields.pop("tags"))
    fields["updated_at"] = now()
    cols = ", ".join(f"{k} = ?" for k in fields)
    with connect() as conn:
        return conn.execute(f"UPDATE documents SET {cols} WHERE id = ?", [*fields.values(), doc_id]).rowcount == 1


def make_current(doc_id, version_id):
    """Mark this version ready + current and any previously ready version superseded."""
    with connect() as conn:
        version = conn.execute("SELECT version FROM document_versions WHERE id = ?", (version_id,)).fetchone()[0]
        conn.execute("UPDATE document_versions SET status = 'superseded' WHERE doc_id = ? AND id != ? AND status = 'ready'",
                     (doc_id, version_id))
        conn.execute("UPDATE document_versions SET status = 'ready', finished_at = ? WHERE id = ?", (now(), version_id))
        conn.execute("UPDATE documents SET current_version = ?, updated_at = ? WHERE id = ?", (version, now(), doc_id))


def find_by_file_hash(file_hash):
    """A version with exactly these bytes that did not fail (duplicate upload), or None."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM document_versions WHERE file_hash = ? AND status != 'failed' "
                           "ORDER BY id DESC LIMIT 1", (file_hash,)).fetchone()
    return dict(row) if row else None


def _doc(row):
    d = dict(row)
    d["tags"] = json.loads(d.pop("tags_json") or "[]")
    d["archived"] = bool(d["archived"])
    return d


def _version(row):
    v = dict(row)
    v["stats"] = json.loads(v.pop("stats_json") or "{}")
    v["trace"] = json.loads(v.pop("trace_json") or "[]")
    return v


def get_document(doc_id, with_versions=False):
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return None
        doc = _doc(row)
        if with_versions:
            doc["versions"] = [_version(r) for r in conn.execute(
                "SELECT * FROM document_versions WHERE doc_id = ? ORDER BY version DESC", (doc_id,))]
    return doc


def get_version(doc_id, version):
    with connect() as conn:
        row = conn.execute("SELECT * FROM document_versions WHERE doc_id = ? AND version = ?", (doc_id, version)).fetchone()
    return _version(row) if row else None


def list_documents():
    """Every document with its latest version (which may still be processing) and its chunk count."""
    sql = """
        SELECT d.*, (SELECT username FROM users u WHERE u.id = d.created_by) AS created_by_name,
               lv.version AS latest_version, lv.status AS latest_status, lv.error AS latest_error,
               lv.filename AS latest_filename, lv.format AS latest_format, lv.stats_json AS latest_stats,
               lv.page_count AS latest_pages, lv.uploaded_at AS latest_uploaded_at,
               (SELECT COUNT(*) FROM doc_chunks c JOIN document_versions cv ON cv.id = c.version_id
                 WHERE cv.doc_id = d.id AND cv.version = d.current_version) AS chunk_count
        FROM documents d
        LEFT JOIN document_versions lv ON lv.doc_id = d.id
             AND lv.version = (SELECT MAX(version) FROM document_versions WHERE doc_id = d.id)
        ORDER BY d.title COLLATE NOCASE"""
    out = []
    with connect() as conn:
        for r in conn.execute(sql):
            d = _doc(r)
            d["latest_stats"] = json.loads(d["latest_stats"] or "{}")
            d["status"] = "archived" if d["archived"] else (
                d["latest_status"] if d["latest_status"] in IN_PROGRESS + ("failed",) else
                "ready" if d["current_version"] else d["latest_status"])
            out.append(d)
    return out


def count_documents():
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


# --------------------------------------------------------------------------
# Chunks and embeddings
# --------------------------------------------------------------------------
def save_chunks(version_id, chunks):
    with connect() as conn:
        conn.execute("DELETE FROM doc_chunks WHERE version_id = ?", (version_id,))
        conn.executemany(
            "INSERT INTO doc_chunks (version_id, n, chunk_id, heading, text, embed_hash) VALUES (?, ?, ?, ?, ?, ?)",
            [(version_id, c["n"], c["id"], c["heading"], c["text"], c["embed_hash"]) for c in chunks])


def get_chunks(version_id):
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT n, chunk_id, heading, text, embed_hash FROM doc_chunks WHERE version_id = ? ORDER BY n", (version_id,))]


def known_embeddings(hashes, model):
    hashes = list(hashes)
    out = set()
    with connect() as conn:
        for i in range(0, len(hashes), 500):
            part = hashes[i:i + 500]
            out |= {r[0] for r in conn.execute(
                f"SELECT embed_hash FROM embeddings WHERE model = ? AND embed_hash IN ({','.join('?' * len(part))})",
                [model, *part])}
    return out


def save_embeddings(rows, model):
    """rows: [(embed_hash, vector_bytes)]"""
    ts = now()
    with connect() as conn:
        conn.executemany("INSERT OR IGNORE INTO embeddings (embed_hash, model, vector, created_at) VALUES (?, ?, ?, ?)",
                         [(h, model, v, ts) for h, v in rows])


def retrievable_chunks(model):
    """Chunks of the current version of every non-archived document, with their vector for this model (or None)."""
    sql = """
        SELECT c.chunk_id AS id, d.id AS doc, d.title, d.publisher, d.source_url, d.category, d.tags_json,
               c.heading, c.text, c.embed_hash, e.vector, v.version
        FROM documents d
        JOIN document_versions v ON v.doc_id = d.id AND v.version = d.current_version AND v.status = 'ready'
        JOIN doc_chunks c ON c.version_id = v.id
        LEFT JOIN embeddings e ON e.embed_hash = c.embed_hash AND e.model = ?
        WHERE d.archived = 0
        ORDER BY d.id, c.n"""
    with connect() as conn:
        rows = conn.execute(sql, (model,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["tags"] = json.loads(d.pop("tags_json") or "[]")
        d["publisher"] = d["publisher"] or ""
        d["source_url"] = d["source_url"] or ""
        out.append(d)
    return out


def delete_document(doc_id):
    """Delete the document (versions and chunks cascade) and every embedding no chunk refers to any more."""
    with connect() as conn:
        chunks = conn.execute("SELECT COUNT(*) FROM doc_chunks c JOIN document_versions v ON v.id = c.version_id "
                              "WHERE v.doc_id = ?", (doc_id,)).fetchone()[0]
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return {"chunks": chunks, "embeddings": delete_orphan_embeddings()}


def delete_orphan_embeddings():
    """Embeddings are shared by input hash; drop the ones no chunk (of any version) refers to any more."""
    with connect() as conn:
        return conn.execute("DELETE FROM embeddings WHERE embed_hash NOT IN (SELECT embed_hash FROM doc_chunks)").rowcount


def in_progress(doc_id):
    with connect() as conn:
        return conn.execute(f"SELECT 1 FROM document_versions WHERE doc_id = ? AND status IN "
                            f"({','.join('?' * len(IN_PROGRESS))})", (doc_id, *IN_PROGRESS)).fetchone() is not None


def users_name(user_id):
    u = db.get_user(user_id) if user_id else None
    return u["username"] if u else None

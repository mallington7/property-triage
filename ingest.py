"""Knowledge-base ingestion pipeline (one background job per uploaded file version).

    upload ─► queued ─► extracting ─► labeling ─► chunking ─► embedding ─► ready (current)
                 │           │            │            │            │
                 └───────────┴────────────┴────────────┴────────────┴──► failed (error shown in the UI)

1. extracting  PDF / DOCX / Markdown -> normalised Markdown (extract.py). The original file, the
               Markdown and a JSON metadata file are written to storage (local disk or S3):
               knowledge/<doc_id>/v<n>/original.<ext> | document.md | metadata.json
2. labeling    category + tags from a fixed taxonomy (labeler.py). Labels set by a person are kept.
3. chunking    one chunk per "## " section, long sections split on sentence boundaries (about
               MAX_CHUNK_CHARS, one sentence of overlap). Chunk ids are "<doc_id>#<n>".
4. embedding   embedding input = "<title> - <heading>\\n<text>"; its sha256 is the cache key, so an
               unchanged chunk (same title, heading and text) is never embedded twice - across
               versions and across documents. Stats record new vs reused embeddings.
5. ready       the version becomes current, the previous ready version is superseded, and the
               in-memory search index reloads.

Each step's duration is stored with the version (trace) and logged as one JSON line.
"""
import hashlib
import json
import logging
import os
import re
import time

import numpy as np

import docstore
from extract import CONTENT_TYPES, ExtractError, detect_format, extract
from labeler import label

log = logging.getLogger("ingest")

MAX_CHUNK_CHARS = 1200
HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.environ.get("KB_SEED_DIR", os.path.join(HERE, "knowledge", "seed"))


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def embed_input(title, heading, text):
    return f"{title} - {heading}\n{text}"


def chunk_sections(doc_id, title, sections, max_chars=MAX_CHUNK_CHARS):
    """[(heading, text)] -> [{n, id, heading, text, embed_hash}]."""
    chunks, n = [], 0
    for heading, text in sections:
        sentences = [s for s in re.split(r"(?<=[.;])\s+", text) if s]
        parts, cur = [], []
        for sentence in sentences:
            if cur and len(" ".join(cur)) + len(sentence) > max_chars:
                parts.append(" ".join(cur))
                cur = [cur[-1]] if len(cur) > 1 else []     # one sentence of overlap keeps context
            cur.append(sentence)
        if cur:
            parts.append(" ".join(cur))
        for part in parts:
            n += 1
            chunks.append({"n": n, "id": f"{doc_id}#{n}", "heading": heading, "text": part,
                           "embed_hash": sha256(embed_input(title, heading, part))})
    return chunks


def storage_prefix(doc_id, version):
    return f"knowledge/{doc_id}/v{version}"


def metadata(doc, version_row, extracted=None):
    from schemas import DocumentMetadata
    return DocumentMetadata(
        doc_id=doc["id"], title=doc["title"], source=version_row["filename"],
        source_url=doc.get("source_url") or None, publisher=doc.get("publisher") or None,
        category=doc["category"], tags=doc["tags"], version=version_row["version"],
        status=("archived" if doc.get("archived") else "current" if version_row["status"] == "ready"
                else "superseded" if version_row["status"] == "superseded" else "processing"),
        content_hash=version_row.get("content_hash"), file_hash=version_row["file_hash"],
        uploaded_by=docstore.users_name(version_row.get("uploaded_by")), uploaded_at=version_row["uploaded_at"],
        page_count=version_row.get("page_count") if extracted is None else extracted.page_count,
        language=doc.get("language"), label_source=doc.get("label_source"),
        label_confidence=doc.get("label_confidence"), format=version_row.get("format"),
    ).model_dump(mode="json")


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------
def create_upload(filename, data, uploaded_by, storage, title=None, publisher=None, source_url=None, doc_id=None):
    """Validate the type, store the original and create the queued version. Returns (doc_id, version_id, n, duplicate).

    duplicate is the existing version row when these exact bytes were ingested before (no new version).
    Raises ExtractError for unsupported files.
    """
    fmt = detect_format(filename, data)
    file_hash = sha256(data)
    dup = docstore.find_by_file_hash(file_hash)
    if dup:
        return dup["doc_id"], dup["id"], dup["version"], dup
    if doc_id is None:
        doc_id = docstore.unique_doc_id(title or os.path.splitext(filename)[0])
        docstore.create_document(doc_id, (title or "").strip()[:200], uploaded_by, publisher, source_url)
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", os.path.basename(filename.replace("\\", "/")))[:200]
    version_id, n = docstore.create_version(doc_id, filename=safe_name, fmt=fmt,
                                            size_bytes=len(data), file_hash=file_hash, uploaded_by=uploaded_by)
    ext = filename.rsplit(".", 1)[-1].lower()
    key = f"{storage_prefix(doc_id, n)}/original.{ext}"
    storage.put(key, data, CONTENT_TYPES[fmt])
    docstore.update_version(version_id, original_key=key)
    return doc_id, version_id, n, None


def run(version_id, data, *, bedrock, model_id, embedder, storage, kb=None, mock=False, parent_request_id=None,
        owner_id=None):
    """Process one queued version. Never raises; the outcome is stored on the version row. Traced as a job:
    one ingest_step span per step, built from the steps' own timings."""
    import observability as obs
    with obs.job("ingest", subject=f"version {version_id}", parent_request_id=parent_request_id,
                 owner_id=owner_id) as tracer:
        docstore.update_version(version_id, request_id=tracer.request_id)
        trace = _run(version_id, data, bedrock=bedrock, model_id=model_id, embedder=embedder, storage=storage,
                     kb=kb, mock=mock)
        start = tracer.root.start
        for item in trace or []:
            attrs = {k: v for k, v in item.items() if k not in ("step", "t_ms", "ms")}
            if isinstance(item.get("usage"), dict):
                attrs["cost_usd"] = obs.model_cost(model_id, item["usage"])
            obs.record("ingest_step", item["step"], start=start + item["t_ms"] / 1000, duration_ms=item.get("ms", 0),
                       status="error" if item["step"] == "failed" else "ok", **attrs)
            if item["step"] == "failed":
                tracer.root.error(item.get("error"))


def _run(version_id, data, *, bedrock, model_id, embedder, storage, kb=None, mock=False):
    trace, started = [], time.monotonic()
    with docstore.connect() as conn:
        row = conn.execute("SELECT * FROM document_versions WHERE id = ?", (version_id,)).fetchone()
    if not row:
        return
    v = dict(row)
    doc_id, n = v["doc_id"], v["version"]
    prefix = storage_prefix(doc_id, n)

    def step(name):
        docstore.update_version(version_id, status=name, trace=trace)
        trace.append({"step": name, "t_ms": int((time.monotonic() - started) * 1000)})
        return time.monotonic()

    def done(t0, **info):
        trace[-1].update(ms=int((time.monotonic() - t0) * 1000), **info)

    try:
        t0 = step("extracting")
        extracted = extract(v["filename"], data)
        markdown = extracted.markdown()
        content_hash = sha256(markdown)
        storage.put(f"{prefix}/document.md", markdown.encode("utf-8"), "text/markdown")
        docstore.update_version(version_id, content_hash=content_hash, page_count=extracted.page_count,
                                md_key=f"{prefix}/document.md")
        doc = docstore.get_document(doc_id)
        updates = {}
        if not doc["title"]:
            updates["title"] = extracted.title or os.path.splitext(v["filename"])[0].replace("-", " ").replace("_", " ")
        if not doc["publisher"] and extracted.publisher:
            updates["publisher"] = extracted.publisher
        if not doc["source_url"] and extracted.source_url:
            updates["source_url"] = extracted.source_url
        if updates:
            docstore.update_document(doc_id, **updates)
            doc.update(updates)
        done(t0, format=extracted.format, pages=extracted.page_count, sections=len(extracted.sections),
             chars=extracted.text_chars)

        t0 = step("labeling")
        if doc["label_source"] == "manual":
            done(t0, source="manual (kept)")
        else:
            text = "\n".join(f"{h}\n{t}" for h, t in extracted.sections)
            labels, info = label(bedrock, model_id, doc["title"], text, mock=mock)
            docstore.update_document(doc_id, category=labels.category.value, tags=labels.tags,
                                     language=labels.language, label_source=info["source"],
                                     label_confidence=labels.confidence)
            done(t0, source=info["source"], category=labels.category.value, tags=labels.tags,
                 error=info.get("error"), usage=info.get("usage") or None)

        t0 = step("chunking")
        doc = docstore.get_document(doc_id)
        chunks = chunk_sections(doc_id, doc["title"], extracted.sections)
        docstore.save_chunks(version_id, chunks)
        done(t0, chunks=len(chunks))

        t0 = step("embedding")
        new, reused = embed_missing([(c["embed_hash"], embed_input(doc["title"], c["heading"], c["text"])) for c in chunks],
                                    embedder)
        done(t0, new=new, reused=reused, model=embedder.name)

        previous = docstore.get_version(doc_id, doc["current_version"]) if doc["current_version"] else None
        stats = {"chunks": len(chunks), "new_embeddings": new, "reused_embeddings": reused,
                 "replaces_version": previous["version"] if previous else None,
                 "unchanged_content": bool(previous and previous["content_hash"] == content_hash),
                 "sections": len(extracted.sections), "chars": extracted.text_chars,
                 "ms": int((time.monotonic() - started) * 1000)}
        docstore.update_version(version_id, stats=stats, trace=trace)   # before "ready": readers see full stats
        docstore.make_current(doc_id, version_id)
        write_metadata(doc_id, n, storage)
        if kb is not None:
            kb.reload()
        log.info(json.dumps({"event": "ingest_done", "doc": doc_id, "version": n, **stats}))
    except ExtractError as exc:
        _fail(version_id, str(exc), trace, started, doc_id, n)
    except Exception as exc:  # noqa: BLE001 - a background job must always leave a final state
        log.exception("Ingestion crashed for %s v%s", doc_id, n)
        _fail(version_id, f"Unexpected error while processing the file ({type(exc).__name__}).", trace, started, doc_id, n)
    return trace


def _fail(version_id, message, trace, started, doc_id, n):
    trace.append({"step": "failed", "t_ms": int((time.monotonic() - started) * 1000), "error": message})
    docstore.update_version(version_id, status="failed", error=message, trace=trace, finished_at=docstore.now())
    log.warning(json.dumps({"event": "ingest_failed", "doc": doc_id, "version": n, "error": message}))


def embed_missing(items, embedder):
    """items: [(embed_hash, input text)]. Embeds only hashes not stored for this model. Returns (new, reused)."""
    unique = dict(items)
    known = docstore.known_embeddings(unique, embedder.name)
    todo = [(h, t) for h, t in unique.items() if h not in known]
    rows = [(h, np.asarray(embedder.embed(t), dtype=np.float32).tobytes()) for h, t in todo]
    if rows:
        docstore.save_embeddings(rows, embedder.name)
    return len(todo), len(items) - len(todo)


def write_metadata(doc_id, n, storage):
    doc = docstore.get_document(doc_id)
    v = docstore.get_version(doc_id, n)
    if not doc or not v:
        return
    key = f"{storage_prefix(doc_id, n)}/metadata.json"
    storage.put(key, json.dumps(metadata(doc, v), indent=2).encode("utf-8"), "application/json")
    docstore.update_version(v["id"], json_key=key)


# --------------------------------------------------------------------------
# Updates: title change (re-embed) and delete
# --------------------------------------------------------------------------
def change_title(doc_id, title, embedder):
    """Rename a document. The title is part of every embedding input, so the current version's chunks get
    new embed hashes; vectors already stored for those inputs are reused. Returns {new, reused, chunks}."""
    doc = docstore.get_document(doc_id)
    docstore.update_document(doc_id, title=title)
    if not doc["current_version"]:
        return {"chunks": 0, "new_embeddings": 0, "reused_embeddings": 0}
    v = docstore.get_version(doc_id, doc["current_version"])
    chunks = docstore.get_chunks(v["id"])
    items = []
    for c in chunks:
        c["embed_hash"] = sha256(embed_input(title, c["heading"], c["text"]))
        c["id"], c["n"] = c["chunk_id"], c["n"]
        items.append((c["embed_hash"], embed_input(title, c["heading"], c["text"])))
    new, reused = embed_missing(items, embedder)      # before switching hashes: retrieval never misses a vector
    docstore.save_chunks(v["id"], chunks)
    stats = {"chunks": len(chunks), "new_embeddings": new, "reused_embeddings": reused,
             "removed_embeddings": docstore.delete_orphan_embeddings()}
    trace = v["trace"] + [{"step": "re-embedded after title change", "t_ms": 0, **stats}]
    docstore.update_version(v["id"], trace=trace)
    log.info(json.dumps({"event": "document_retitled", "doc": doc_id, **stats}))
    return stats


def delete_document(doc_id, storage):
    """Remove a document, all its versions and chunks, its stored files, and embeddings nothing else uses."""
    doc = docstore.get_document(doc_id, with_versions=True)
    if not doc:
        return None
    keys = [v[k] for v in doc["versions"] for k in ("original_key", "md_key", "json_key") if v.get(k)]
    removed = docstore.delete_document(doc_id)
    failed = 0
    for key in keys:
        try:
            storage.delete(key)
        except Exception:  # noqa: BLE001 - the rows are gone; an orphaned file is logged, not fatal
            failed += 1
            log.warning("Could not delete %s", key, exc_info=True)
    out = {"versions": len(doc["versions"]), "files": len(keys) - failed, **removed}
    log.info(json.dumps({"event": "document_deleted", "doc": doc_id, **out}))
    return out


# --------------------------------------------------------------------------
# Seed: a fresh install ingests the bundled documents through the same pipeline
# --------------------------------------------------------------------------
def seed_files(seed_dir=None):
    """(filename, bytes) for every supported file in the seed folder (S3 sync is done by kb.seed_dir)."""
    seed_dir = seed_dir or SEED_DIR
    out = []
    for name in sorted(os.listdir(seed_dir)):
        try:
            detect_format(name, b"%PDF" if name.endswith(".pdf") else b"PK" if name.endswith(".docx") else b"x")
        except ExtractError:
            continue
        with open(os.path.join(seed_dir, name), "rb") as fh:
            out.append((name, fh.read()))
    return out


def seed(*, bedrock, model_id, embedder, storage, mock, seed_dir=None):
    """Ingest every seed file synchronously. Used when the document store is empty."""
    files = seed_files(seed_dir)
    for name, data in files:
        doc_id, version_id, _, dup = create_upload(name, data, None, storage, doc_id=None)
        if not dup:
            run(version_id, data, bedrock=bedrock, model_id=model_id, embedder=embedder, storage=storage, mock=mock)
    log.info("Seeded the knowledge base with %d document(s)", len(files))
    return len(files)

"""Knowledge base: documents -> chunks -> embeddings -> cosine search (RAG).

Documents are Markdown files in knowledge/docs with a small front-matter header (title, publisher,
source_url). Each "## " section becomes one chunk with a stable id "<doc-slug>#<n>" that the model
cites. Chunks are embedded with Amazon Titan Text Embeddings v2 and stored in SQLite (table
kb_chunks); the index is rebuilt automatically when the documents or the embedding model change.

Why not a vector database? ~40 chunks fit in memory as one numpy matrix and a dot product is
instant. OpenSearch Serverless (the default Bedrock Knowledge Base store) has a high monthly floor.

In mock mode (TRIAGE_MODE=mock) a local hashing embedder is used so search works without AWS.

CLI:  python kb.py build      (re)build the index
      python kb.py search "black mould in bedroom"
"""
import hashlib
import json
import logging
import os
import re
import sys
import threading

import numpy as np

import db

log = logging.getLogger("kb")

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.environ.get("KB_DOCS_DIR", os.path.join(HERE, "knowledge", "docs"))
EMBED_MODEL_ID = os.environ.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
EMBED_DIM = 512
MAX_CHUNK_CHARS = 1200


# --------------------------------------------------------------------------
# Documents and chunking
# --------------------------------------------------------------------------
def _parse(path):
    raw = open(path, encoding="utf-8").read()
    meta, body = {}, raw
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if m:
        body = m.group(2)
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta, body


def load_chunks(docs_dir=DOCS_DIR):
    chunks = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        slug = name[:-3]
        meta, body = _parse(os.path.join(docs_dir, name))
        sections = re.split(r"^## +", body, flags=re.M)
        n = 0
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            heading, _, text = sec.partition("\n")
            text = " ".join(text.split())
            # Long sections are split on sentence boundaries so each chunk stays focused.
            parts, cur = [], ""
            for sentence in re.split(r"(?<=[.;])\s+", text):
                if cur and len(cur) + len(sentence) > MAX_CHUNK_CHARS:
                    parts.append(cur)
                    cur = ""
                cur = f"{cur} {sentence}".strip()
            if cur:
                parts.append(cur)
            for part in parts:
                n += 1
                chunks.append({
                    "id": f"{slug}#{n}", "doc": slug, "title": meta.get("title", slug),
                    "publisher": meta.get("publisher", ""), "source_url": meta.get("source_url", ""),
                    "heading": heading.strip(), "text": part,
                })
    return chunks


def docs_dir():
    """Where the documents come from: S3 (KB_S3_PREFIX + S3_BUCKET) or the copies bundled in the image.

    On AWS the documents live in s3://<bucket>/knowledge/docs/ so they can be updated without a new
    image; they are synced to a local folder before indexing. If S3 fails, the bundled copies are used.
    """
    prefix, bucket = os.environ.get("KB_S3_PREFIX"), os.environ.get("S3_BUCKET")
    if not (prefix and bucket):
        return DOCS_DIR
    target = os.path.join(os.path.dirname(os.path.abspath(db.DB_PATH)), "kb-docs")
    try:
        import boto3
        s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/")
                for o in page.get("Contents", []) if o["Key"].endswith(".md")]
        if not keys:
            log.warning("No knowledge documents under s3://%s/%s; using bundled copies", bucket, prefix)
            return DOCS_DIR
        os.makedirs(target, exist_ok=True)
        for old in os.listdir(target):
            os.remove(os.path.join(target, old))
        for key in keys:
            s3.download_file(bucket, key, os.path.join(target, os.path.basename(key)))
        log.info("Synced %d knowledge documents from s3://%s/%s", len(keys), bucket, prefix)
        return target
    except Exception:  # noqa: BLE001 - never block the app on this; bundled docs are a safe fallback
        log.exception("Could not sync knowledge documents from S3; using bundled copies")
        return DOCS_DIR


def _embed_input(chunk):
    return f"{chunk['title']} - {chunk['heading']}\n{chunk['text']}"


# --------------------------------------------------------------------------
# Embedders
# --------------------------------------------------------------------------
class TitanEmbedder:
    name = f"{EMBED_MODEL_ID}/{EMBED_DIM}"
    min_score = 0.22  # cosine similarity below this = "nothing relevant" (tuned on sample queries)

    def __init__(self, bedrock):
        self.bedrock = bedrock

    def embed(self, text):
        resp = self.bedrock.invoke_model(
            modelId=EMBED_MODEL_ID,
            body=json.dumps({"inputText": text[:8000], "dimensions": EMBED_DIM, "normalize": True}),
        )
        return np.asarray(json.loads(resp["body"].read())["embedding"], dtype=np.float32)


class HashEmbedder:
    """Offline stand-in: hashed bag of word stems. Crude, but deterministic and dependency-free."""
    name = f"hash/{EMBED_DIM}"
    min_score = 0.12
    _stop = set("the a an and or of to in on for is are be by with as at from that this it its may can not".split())

    def embed(self, text):
        v = np.zeros(EMBED_DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if w in self._stop or len(w) < 3:
                continue
            h = int(hashlib.md5(w[:6].encode()).hexdigest(), 16)
            v[h % EMBED_DIM] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v


def make_embedder(bedrock):
    return HashEmbedder() if os.environ.get("TRIAGE_MODE", "").lower() == "mock" else TitanEmbedder(bedrock)


# --------------------------------------------------------------------------
# Index (SQLite) + search
# --------------------------------------------------------------------------
def _init_tables(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS kb_chunks (
            id TEXT PRIMARY KEY, doc TEXT NOT NULL, title TEXT NOT NULL, publisher TEXT,
            source_url TEXT, heading TEXT, text TEXT NOT NULL, embedding BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS kb_meta (key TEXT PRIMARY KEY, value TEXT);
        """
    )


class KnowledgeBase:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks = []
        self.matrix = None
        self._lock = threading.Lock()

    @property
    def ready(self):
        return self.matrix is not None

    def ensure_index(self, force=False):
        """Load the index, rebuilding it if the documents or embedder changed. Thread-safe."""
        with self._lock:
            chunks = load_chunks(docs_dir())
            fingerprint = hashlib.sha256(
                (self.embedder.name + json.dumps(chunks, sort_keys=True)).encode()).hexdigest()
            with db.connect() as conn:
                _init_tables(conn)
                row = conn.execute("SELECT value FROM kb_meta WHERE key = 'fingerprint'").fetchone()
                if force or not row or row["value"] != fingerprint:
                    log.info("Building knowledge index: %d chunks with %s", len(chunks), self.embedder.name)
                    vectors = [self.embedder.embed(_embed_input(c)) for c in chunks]
                    conn.execute("DELETE FROM kb_chunks")
                    conn.executemany(
                        "INSERT INTO kb_chunks (id, doc, title, publisher, source_url, heading, text, embedding) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [(c["id"], c["doc"], c["title"], c["publisher"], c["source_url"], c["heading"], c["text"],
                          v.astype(np.float32).tobytes()) for c, v in zip(chunks, vectors)])
                    conn.execute("INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('fingerprint', ?)", (fingerprint,))
                    conn.execute("INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('embedder', ?)", (self.embedder.name,))
                rows = conn.execute("SELECT * FROM kb_chunks ORDER BY doc, id").fetchall()
            self.chunks = [{k: r[k] for k in r.keys() if k != "embedding"} for r in rows]
            self.matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) if rows else None
            log.info("Knowledge index ready: %d chunks", len(self.chunks))

    def search(self, query, top_k=4):
        if not self.ready:
            self.ensure_index()
        q = self.embedder.embed(query)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in order]

    def get(self, chunk_id):
        return next((c for c in self.chunks if c["id"] == chunk_id), None)

    def documents(self):
        docs = {}
        for c in self.chunks:
            d = docs.setdefault(c["doc"], {"doc": c["doc"], "title": c["title"], "publisher": c["publisher"],
                                           "source_url": c["source_url"], "chunks": []})
            d["chunks"].append({"id": c["id"], "heading": c["heading"], "text": c["text"]})
        return list(docs.values())


_kb = None
_kb_guard = threading.Lock()


def get_kb(bedrock):
    """Process-wide knowledge base (one per embedder type)."""
    global _kb
    with _kb_guard:
        embedder = make_embedder(bedrock)
        if _kb is None or _kb.embedder.name != embedder.name:
            _kb = KnowledgeBase(embedder)
        return _kb


if __name__ == "__main__":
    import boto3
    logging.basicConfig(level="INFO")
    kb = get_kb(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")))
    if sys.argv[1:2] == ["build"]:
        kb.ensure_index(force=True)
    elif sys.argv[1:2] == ["search"]:
        kb.ensure_index()
        for hit in kb.search(" ".join(sys.argv[2:]), top_k=5):
            print(f"{hit['score']:.3f}  {hit['id']:<28} {hit['heading']}")
    else:
        print(__doc__)

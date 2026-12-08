"""Knowledge base: the search index over ingested documents (RAG retrieval).

Documents are ingested by ingest.py (upload or seed) into the document store (docstore.py): each
document's current version is split into chunks with stable ids "<doc_id>#<n>" that the model
cites, and each chunk's embedding is stored once per embedding input hash. This module loads the
retrievable chunks (current version, not archived) and their vectors into one numpy matrix and
ranks them by cosine similarity, optionally filtered by category and tags.

A fresh install has an empty store: ensure_index() then ingests the seed documents in
knowledge/seed (PDF, DOCX and Markdown, generated from knowledge/docs by tools/make_kb_seed.py)
through the same pipeline as uploads. With KB_S3_PREFIX + S3_BUCKET the seed files come from S3.

Why not a vector database? A few hundred chunks fit in memory as one matrix and a dot product is
instant; OpenSearch Serverless (the default Bedrock Knowledge Base store) has a high monthly floor.

In mock mode (TRIAGE_MODE=mock) a local hashing embedder is used so search works without AWS.

CLI:  python kb.py build      load the index (seeding an empty store)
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
import docstore
import ingest
from extract import FORMATS

log = logging.getLogger("kb")

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.environ.get("KB_DOCS_DIR", os.path.join(HERE, "knowledge", "docs"))
EMBED_MODEL_ID = os.environ.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
EMBED_DIM = 512


def seed_dir():
    """Where seed documents come from: S3 (KB_S3_PREFIX + S3_BUCKET) or the copies bundled in the image."""
    bundled = ingest.SEED_DIR if os.path.isdir(ingest.SEED_DIR) else DOCS_DIR
    prefix, bucket = os.environ.get("KB_S3_PREFIX"), os.environ.get("S3_BUCKET")
    if not (prefix and bucket):
        return bundled
    target = os.path.join(os.path.dirname(os.path.abspath(db.DB_PATH)), "kb-seed")
    try:
        import boto3
        s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/")
                for o in page.get("Contents", []) if os.path.splitext(o["Key"])[1].lower() in FORMATS]
        if not keys:
            log.warning("No seed documents under s3://%s/%s; using bundled copies", bucket, prefix)
            return bundled
        os.makedirs(target, exist_ok=True)
        for old in os.listdir(target):
            os.remove(os.path.join(target, old))
        for key in keys:
            s3.download_file(bucket, key, os.path.join(target, os.path.basename(key)))
        log.info("Synced %d seed documents from s3://%s/%s", len(keys), bucket, prefix)
        return target
    except Exception:  # noqa: BLE001 - never block the app on this; bundled docs are a safe fallback
        log.exception("Could not sync seed documents from S3; using bundled copies")
        return bundled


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
# Index + search
# --------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, embedder, bedrock=None):
        self.embedder = embedder
        self.bedrock = bedrock
        self.storage = None          # set by the app (local disk or S3); defaults to local disk
        self.reranker = None         # set by get_kb (rerank.py); None = make one on first use
        self.chunks = []
        self.matrix = None
        self._lock = threading.RLock()

    @property
    def ready(self):
        return self.matrix is not None

    def _storage(self):
        if self.storage is None:
            from storage import LocalStorage
            self.storage = LocalStorage(os.path.dirname(os.path.abspath(db.DB_PATH)))
        return self.storage

    def ensure_index(self, force=False):
        """Load the index; on an empty store, ingest the seed documents first. Thread-safe."""
        with self._lock:
            if docstore.count_documents() == 0:
                import triage
                log.info("Knowledge store is empty: ingesting seed documents")
                ingest.seed(bedrock=self.bedrock, model_id=triage.MODEL_ID, embedder=self.embedder,
                            storage=self._storage(), mock=triage.MOCK, seed_dir=seed_dir())
            if force or not self.ready:
                self.reload()

    def reload(self):
        """Rebuild the in-memory matrix from the store (after an ingestion, archive or label change)."""
        with self._lock:
            rows = docstore.retrievable_chunks(self.embedder.name)
            missing = [(r["embed_hash"], ingest.embed_input(r["title"], r["heading"], r["text"]))
                       for r in rows if r["vector"] is None]
            if missing:      # e.g. the embedding model changed: embed once, then reuse
                new, _ = ingest.embed_missing(missing, self.embedder)
                log.info("Embedded %d chunk(s) missing for %s", new, self.embedder.name)
                rows = docstore.retrievable_chunks(self.embedder.name)
            self.chunks = [{k: r[k] for k in ("id", "doc", "title", "publisher", "source_url", "heading", "text",
                                              "category", "tags", "version")} for r in rows]
            self.matrix = (np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
                           if rows else np.zeros((0, EMBED_DIM), dtype=np.float32))
            log.info("Knowledge index ready: %d chunks from %d documents", len(self.chunks),
                     len({c["doc"] for c in self.chunks}))

    def search(self, query, top_k=4, categories=None, tags=None):
        """Top-k chunks by cosine similarity. categories: any of; tags: at least one of."""
        if not self.ready:
            self.ensure_index()
        with self._lock:
            chunks, matrix = self.chunks, self.matrix
        if not chunks:
            return []
        keep = np.ones(len(chunks), dtype=bool)
        if categories:
            keep &= np.array([c["category"] in categories for c in chunks])
        if tags:
            keep &= np.array([bool(set(c["tags"]) & set(tags)) for c in chunks])
        idx = np.flatnonzero(keep)
        if not len(idx):
            return []
        scores = matrix[idx] @ self.embedder.embed(query)
        order = np.argsort(-scores)[:top_k]
        return [{**chunks[idx[i]], "score": round(float(scores[i]), 3)} for i in order]

    def get(self, chunk_id):
        return next((c for c in self.chunks if c["id"] == chunk_id), None)

    def documents(self):
        docs = {}
        for c in self.chunks:
            d = docs.setdefault(c["doc"], {"doc": c["doc"], "title": c["title"], "publisher": c["publisher"],
                                           "source_url": c["source_url"], "category": c["category"],
                                           "tags": c["tags"], "version": c["version"], "chunks": []})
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
            previous = _kb
            _kb = KnowledgeBase(embedder, bedrock)
            import rerank
            _kb.reranker = rerank.make_reranker()
            if previous is not None:
                _kb.storage = previous.storage
        elif _kb.bedrock is None:
            _kb.bedrock = bedrock
        return _kb


if __name__ == "__main__":
    import boto3
    logging.basicConfig(level="INFO")
    kb = get_kb(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")))
    if sys.argv[1:2] == ["build"]:
        kb.ensure_index(force=True)
    elif sys.argv[1:2] == ["search"]:
        kb.ensure_index()
        import rerank
        hits, info = rerank.retrieve(kb, " ".join(sys.argv[2:]), top_k=5)
        print(info)
        for hit in hits:
            print(f"{hit['score']:.3f} cos {hit['cosine_score']:.3f}  {hit['id']:<28} {hit['category']:<18} {hit['heading']}")
    else:
        print(__doc__)

"""Reranking: candidate retrieval by cosine, then a cross-encoder reranker, then selection.

    query -> top RERANK_CANDIDATES chunks by cosine (kb.KnowledgeBase.search)
          -> reranker scores each (query, passage) pair
          -> keep passages scoring >= the reranker's threshold, at most MAX_PER_DOC per document,
             best first, up to top_k

Why rerank? Cosine similarity of two separately embedded texts is a rough signal: it ranks
passages that share vocabulary with the query above ones that actually answer it. A reranker
reads the query and the passage together and scores relevance directly, so the best passage
moves to the top and weak ones can be dropped by a threshold.

Models (Phase 0 spike, 8 Dec 2026). Bedrock Rerank is only offered in us-west-2, called through
bedrock-agent-runtime:
  1. cohere.rerank-v3-5:0   default: fastest, and its scores are graded, so a threshold works
  2. amazon.rerank-v1:0     fallback if Cohere errors. In the course account Cohere needs an
                            AWS Marketplace subscription the role may not make, so Amazon is
                            what actually runs there (see FINAL-PROJECT-PLAN.md, Phase 4)
  If both fail (timeout, throttling, access denied), the cosine order is used and the result is
  marked fallback=true. Reranking never fails a request.

Settings:
  RERANK_ENABLED      on (default) / off - off gives the cosine baseline for evaluation
  RERANK_MODEL_IDS    comma list, tried in order (default cohere then amazon)
  RERANK_REGION       us-west-2
  RERANK_CANDIDATES   cosine candidates passed to the reranker (default 20)
  RERANK_TIMEOUT      seconds per rerank call (default 4)
  RERANK_MIN_SCORE    override the per-model floor (see THRESHOLDS)

In mock mode (TRIAGE_MODE=mock) a local word-overlap scorer stands in, so tests and local runs
need no AWS.
"""
import logging
import os
import re
import time

log = logging.getLogger("rerank")

REGION = os.environ.get("RERANK_REGION", "us-west-2")
DEFAULT_MODELS = "cohere.rerank-v3-5:0,amazon.rerank-v1:0"
CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "20"))
TIMEOUT = float(os.environ.get("RERANK_TIMEOUT", "4"))
MAX_PER_DOC = int(os.environ.get("RERANK_MAX_PER_DOC", "2"))

# When a passage counts as relevant, per model: score >= max(floor, relative * best score).
# Amazon Rerank's scores are not calibrated across queries (on the seed set a correct passage
# scored 0.009 for one query while a wrong document scored 0.065 for another; off-topic queries
# score 0.000), so an absolute cut alone cannot work. Its ranking is good (14/14 correct first),
# so the cut is relative to the query's best passage, with a small floor that rejects off-topic
# queries. Tuned on 14 labelled and 5 off-topic queries: see FINAL-PROJECT-PLAN.md, Phase 4.
THRESHOLDS = {
    "amazon.rerank-v1:0": {"floor": 0.003, "relative": 0.25},
    "cohere.rerank-v3-5:0": {"floor": 0.05, "relative": 0.25},  # not tuned: no Marketplace access (see plan)
    "mock-overlap": {"floor": 0.34, "relative": 0.0},
}
SKIP_SECONDS = 900   # after an access error, skip that model for 15 minutes instead of failing every call


def enabled():
    return os.environ.get("RERANK_ENABLED", "on").lower() not in ("0", "off", "false", "no")


def default_top_k():
    """Passages the agent gets per search: 5 after reranking (20 -> 5), 4 for plain cosine (SEARCH_TOP_K overrides)."""
    return int(os.environ.get("SEARCH_TOP_K") or (5 if enabled() else 4))


def passage_text(chunk):
    """What the reranker reads: the same title/heading context the embedding saw, plus the text."""
    return f"{chunk['title']} - {chunk['heading']}\n{chunk['text']}"


class RerankError(Exception):
    pass


class BedrockReranker:
    """Bedrock Rerank API, trying each model in turn."""

    def __init__(self, model_ids=None, client=None):
        self.model_ids = model_ids or [m.strip() for m in
                                       os.environ.get("RERANK_MODEL_IDS", DEFAULT_MODELS).split(",") if m.strip()]
        self._client = client
        self._skip_until = {}    # model_id -> monotonic time; set after an access/validation error

    @property
    def client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config
            self._client = boto3.client(
                "bedrock-agent-runtime", region_name=REGION,
                config=Config(connect_timeout=2, read_timeout=TIMEOUT, retries={"max_attempts": 2, "mode": "standard"}))
        return self._client

    def _call(self, model_id, query, texts):
        resp = self.client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[{"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": t[:4000]}}}
                     for t in texts],
            rerankingConfiguration={"type": "BEDROCK_RERANKING_MODEL", "bedrockRerankingConfiguration": {
                "numberOfResults": len(texts),
                "modelConfiguration": {"modelArn": f"arn:aws:bedrock:{REGION}::foundation-model/{model_id}"}}},
        )
        scores = [0.0] * len(texts)
        for r in resp["results"]:
            scores[r["index"]] = float(r["relevanceScore"])
        return scores

    def score(self, query, texts):
        """Returns (model_id, scores, errors). Raises RerankError if every model failed."""
        errors = []
        for model_id in self.model_ids:
            if time.monotonic() < self._skip_until.get(model_id, 0):
                errors.append(f"{model_id}: skipped after an access error")
                continue
            try:
                return model_id, self._call(model_id, query, texts), errors
            except Exception as exc:  # noqa: BLE001 - any failure moves on to the next model
                errors.append(f"{model_id}: {type(exc).__name__}: {str(exc)[:200]}")
                log.warning("Rerank with %s failed: %s", model_id, exc)
                code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
                if code in ("AccessDeniedException", "ValidationException", "ResourceNotFoundException"):
                    self._skip_until[model_id] = time.monotonic() + SKIP_SECONDS   # won't fix itself soon
        raise RerankError("; ".join(errors) or "no rerank models configured")


class MockReranker:
    """Offline stand-in: share of the query's content words (6-letter stems) found in the passage."""
    model_ids = ["mock-overlap"]
    _stop = set("the a an and or of to in on for is are be by with as at from that this it its may can not "
                "what how when should does do we our you your".split())

    def _stems(self, text):
        return {w[:6] for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in self._stop}

    def score(self, query, texts):
        if "[test:rerank-error]" in query:
            raise RerankError("mock-overlap: simulated failure")
        q = self._stems(query)
        if not q:
            return "mock-overlap", [0.0] * len(texts), []
        return "mock-overlap", [round(len(q & self._stems(t)) / len(q), 3) for t in texts], []


def make_reranker():
    return MockReranker() if os.environ.get("TRIAGE_MODE", "").lower() == "mock" else BedrockReranker()


def threshold(model_id, best):
    """The cut for this query: max(floor, relative * best score). RERANK_MIN_SCORE overrides the floor."""
    cfg = THRESHOLDS.get(model_id, {"floor": 0.05, "relative": 0.25})
    floor = float(os.environ.get("RERANK_MIN_SCORE") or cfg["floor"])
    return round(max(floor, cfg["relative"] * best), 4)


def _cap_per_doc(hits, limit):
    seen, kept, capped = {}, [], 0
    for h in hits:
        if seen.get(h["doc"], 0) >= limit:
            capped += 1
            continue
        seen[h["doc"]] = seen.get(h["doc"], 0) + 1
        kept.append(h)
    return kept, capped


def rank(kb, query, categories=None, tags=None, reranker=None, use_rerank=None):
    """Candidates by cosine, reordered by the reranker when enabled. Returns (ranked, info).

    Every result has "score" (the score selection uses), "cosine_score" and, when reranked,
    "rerank_score". info says what happened, for the trace and the evaluation.
    """
    import observability as obs
    use_rerank = enabled() if use_rerank is None else use_rerank
    with obs.span("retrieval", "cosine search", embedder=kb.embedder.name, query_chars=len(query),
                  categories=categories, tags=tags) as sp:
        candidates = kb.search(query, top_k=CANDIDATES, categories=categories, tags=tags)
        sp.set(candidates=len(candidates), best_cosine=candidates[0]["score"] if candidates else None)
    return _rank(kb, query, candidates, use_rerank, reranker)


def _rank(kb, query, candidates, use_rerank, reranker):
    import observability as obs
    for c in candidates:
        c["cosine_score"] = c["score"]
    info = {"mode": "cosine", "candidates": len(candidates), "fallback": False, "max_per_doc": MAX_PER_DOC,
            "threshold": kb.embedder.min_score}
    if not use_rerank:
        info["disabled"] = True
        return candidates, info
    if not candidates:
        return candidates, info
    reranker = reranker or getattr(kb, "reranker", None) or make_reranker()
    t0 = time.monotonic()
    with obs.span("rerank", "rerank", candidates=len(candidates)) as sp:
        try:
            model_id, scores, errors = reranker.score(query, [passage_text(c) for c in candidates])
        except Exception as exc:  # noqa: BLE001 - reranking must never fail the request
            log.warning("Reranking failed, using cosine order: %s", exc)
            info.update(fallback=True, error=str(exc)[:500], rerank_ms=int((time.monotonic() - t0) * 1000))
            sp.set(fallback=True, used="cosine order")
            sp.error(str(exc)[:500])
            return candidates, info
        sp.set(model=model_id, cost_usd=obs.rerank_cost(model_id), model_errors=errors or None,
               best_score=max(scores, default=None))
    for c, s in zip(candidates, scores):
        c["rerank_score"] = c["score"] = round(s, 4)
    info.update(mode="rerank", model=model_id, threshold=threshold(model_id, max(scores, default=0)),
                rerank_ms=int((time.monotonic() - t0) * 1000))
    if errors:  # the first model failed and a later one worked
        info.update(model_fallback=True, errors=errors)
    return sorted(candidates, key=lambda c: -c["rerank_score"]), info


def select(ranked, info, top_k):
    """Keep passages at or above the threshold, at most MAX_PER_DOC per document, best first."""
    relevant = [c for c in ranked if c["score"] >= info["threshold"]]
    info["below_threshold"] = len(ranked) - len(relevant)
    selected, info["capped_per_doc"] = _cap_per_doc(relevant, MAX_PER_DOC)
    selected = selected[:top_k]
    info["selected"] = [c["id"] for c in selected]
    info["best_score"] = ranked[0]["score"] if ranked else None
    return selected


def retrieve(kb, query, top_k=4, categories=None, tags=None, reranker=None, use_rerank=None):
    """rank + select. Returns (selected, info)."""
    ranked, info = rank(kb, query, categories, tags, reranker, use_rerank)
    return select(ranked, info, top_k), info

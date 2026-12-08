"""Reranking (final project, phase 4): reorder, threshold, per-document cap, fallbacks, on/off."""
import json

import pytest

import rerank
import tools
from test_ingest import kb
from test_users import XHR, login, users  # noqa: F401 - fixture


class FixedReranker:
    """Scores each passage text with a function, so tests control the order."""

    def __init__(self, score_fn, model_id="cohere.rerank-v3-5:0"):
        self.score_fn, self.model_id, self.calls = score_fn, model_id, 0

    def score(self, query, texts):
        self.calls += 1
        return self.model_id, [self.score_fn(t) for t in texts], []


class BrokenReranker:
    def score(self, query, texts):
        raise rerank.RerankError("cohere.rerank-v3-5:0: ReadTimeoutError; amazon.rerank-v1:0: ThrottlingException")


@pytest.fixture
def k(monkeypatch):
    k = kb()
    monkeypatch.setattr(k, "reranker", k.reranker)   # restored after each test
    return k


def ctx_for(k):
    return tools.ToolContext(submission={"photos": [], "address": "x"}, storage=None, bedrock=None, kb=k)


def test_reranker_order_wins_over_cosine(k):
    query = "black mould on bedroom wall"
    cosine = k.search(query, top_k=rerank.CANDIDATES)
    last = cosine[-1]["id"]                                    # the weakest cosine candidate ...
    k.reranker = FixedReranker(lambda t: 0.9 if t.startswith(f"{k.get(last)['title']} - ") else 0.01)
    selected, info = rerank.retrieve(k, query, top_k=4)
    assert info["mode"] == "rerank" and info["model"] == "cohere.rerank-v3-5:0" and not info["fallback"]
    assert selected[0]["doc"] == k.get(last)["doc"]           # ... comes first once reranked
    top = selected[0]
    assert top["score"] == top["rerank_score"] == 0.9 and "cosine_score" in top
    assert k.get(last)["doc"] != cosine[0]["doc"]               # so the reorder is real
    assert all(s["score"] >= info["threshold"] for s in selected)


def test_threshold_drops_weak_passages_and_tool_says_nothing_relevant(k):
    k.reranker = FixedReranker(lambda t: 0.02)
    out = tools.search_knowledge_base(ctx_for(k), "black mould on bedroom wall")
    assert out["results"] == []
    assert out["retrieval"]["mode"] == "rerank" and "Nothing relevant" in out["note"]


def test_at_most_two_passages_per_document(k):
    k.reranker = FixedReranker(lambda t: 0.8 if "damp" in t.lower() or "mould" in t.lower() else 0.05)
    selected, info = rerank.retrieve(k, "damp and mould in a rented home", top_k=6)
    docs = [s["doc"] for s in selected]
    assert selected and all(docs.count(d) <= rerank.MAX_PER_DOC for d in docs)
    assert info["capped_per_doc"] >= 1


def test_reranker_failure_falls_back_to_cosine_and_never_fails(k):
    k.reranker = BrokenReranker()
    query = "black mould on bedroom wall"
    out = tools.search_knowledge_base(ctx_for(k), query)
    assert out["retrieval"]["fallback"] is True and out["retrieval"]["mode"] == "cosine"
    assert out["results"] and out["results"][0]["source_id"] == k.search(query, top_k=1)[0]["id"]
    assert all(r["score"] >= k.embedder.min_score for r in out["results"])


def test_disabled_gives_the_cosine_baseline(k, monkeypatch):
    k.reranker = FixedReranker(lambda t: 0.9)
    monkeypatch.setenv("RERANK_ENABLED", "off")
    selected, info = rerank.retrieve(k, "black mould on bedroom wall")
    assert k.reranker.calls == 0 and info["mode"] == "cosine" and info.get("disabled")
    scores = [s["score"] for s in selected]
    assert scores == sorted(scores, reverse=True) and all(s == x["cosine_score"] for s, x in zip(scores, selected))


class FakeAgentRuntime:
    def __init__(self, fail_models=()):
        self.fail_models, self.requests = set(fail_models), []

    def rerank(self, **kw):
        self.requests.append(kw)
        arn = kw["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"]
        if arn.rsplit("/", 1)[-1] in self.fail_models:
            raise TimeoutError("read timeout")
        n = len(kw["sources"])
        return {"results": [{"index": i, "relevanceScore": (i + 1) / n} for i in reversed(range(n))]}


def test_bedrock_request_shape_and_score_mapping():
    client = FakeAgentRuntime()
    model, scores, errors = rerank.BedrockReranker(client=client).score("q", ["a", "b", "c", "d"])
    assert model == "cohere.rerank-v3-5:0" and errors == [] and scores == [0.25, 0.5, 0.75, 1.0]
    cfg = client.requests[0]["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert cfg["numberOfResults"] == 4
    assert cfg["modelConfiguration"]["modelArn"] == "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    assert client.requests[0]["sources"][1]["inlineDocumentSource"]["textDocument"]["text"] == "b"


def test_bedrock_falls_back_to_amazon_rerank_then_errors():
    client = FakeAgentRuntime(fail_models={"cohere.rerank-v3-5:0"})
    model, scores, errors = rerank.BedrockReranker(client=client).score("q", ["a", "b"])
    assert model == "amazon.rerank-v1:0" and len(errors) == 1 and "TimeoutError" in errors[0]

    client = FakeAgentRuntime(fail_models={"cohere.rerank-v3-5:0", "amazon.rerank-v1:0"})
    with pytest.raises(rerank.RerankError):
        rerank.BedrockReranker(client=client).score("q", ["a"])


def test_search_page_shows_selection_then_near_misses(users):
    alice = login("alice")
    res = alice.get("/api/knowledge/search?q=black+mould+on+bedroom+wall", headers=XHR).get_json()
    assert res["retrieval"]["mode"] == "rerank" and res["min_score"] == res["retrieval"]["threshold"]
    flags = [r["relevant"] for r in res["results"]]
    assert flags[0] and flags == sorted(flags, reverse=True)          # selected first, then misses
    assert {"cosine_score", "rerank_score"} <= set(res["results"][0])


def test_chat_still_answers_when_the_reranker_is_down(users, k):
    k.reranker = BrokenReranker()
    alice = login("alice")
    cid = alice.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    bot = alice.post(f"/api/conversations/{cid}/messages", json={"content": "What should we do about black mould?"},
                     headers=XHR).get_json()["assistant_message"]
    assert bot["citations"]
    search = next(t for t in bot["trace"] if t.get("tool") == "search_knowledge_base")
    output = search["output"] if isinstance(search["output"], dict) else json.loads(search["output"])
    assert output["retrieval"]["fallback"] is True


def test_relative_cut_keeps_passages_near_the_best_one(k):
    # Amazon-style uncalibrated scores: the best is tiny but still far above the rest.
    k.reranker = FixedReranker(lambda t: 0.009 if "Triage guidance" in t.split("\n")[0] else 0.0005,
                               model_id="amazon.rerank-v1:0")
    selected, info = rerank.retrieve(k, "black mould on bedroom wall", top_k=6)
    assert info["threshold"] == 0.003                     # floor wins: 0.25 * 0.009 is lower
    assert selected and all(s["heading"] == "Triage guidance" for s in selected)
    assert rerank.threshold("amazon.rerank-v1:0", 0.9) == 0.225 and rerank.threshold("amazon.rerank-v1:0", 0.0) == 0.003


class AccessDenied(Exception):
    response = {"Error": {"Code": "ValidationException"}}


def test_model_with_an_access_error_is_skipped_for_a_while():
    class Client(FakeAgentRuntime):
        def rerank(self, **kw):
            if "cohere" in kw["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"]:
                self.requests.append("cohere")
                raise AccessDenied("Marketplace subscription required")
            return super().rerank(**kw)
    client = Client()
    rr = rerank.BedrockReranker(client=client)
    assert rr.score("q", ["a"])[0] == "amazon.rerank-v1:0"
    model, _, errors = rr.score("q", ["a"])
    assert model == "amazon.rerank-v1:0" and "skipped" in errors[0]
    assert client.requests.count("cohere") == 1           # Cohere was not called the second time

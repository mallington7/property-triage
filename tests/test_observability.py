"""Observability (final project, phase 6): request ids, spans, cost, trace access, redaction."""
import io
import logging
import time

import pytest

import db
import observability as obs
from test_ingest import PIPES_MD, kb, upload, wait_ingested
from test_rerank import BrokenReranker
from test_users import XHR, login, new_submission, users  # noqa: F401 - fixture


def ask(c, text):
    cid = c.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    r = c.post(f"/api/conversations/{cid}/messages", json={"content": text}, headers=XHR)
    return r, r.get_json()["assistant_message"]


def trace(c, rid):
    return c.get(f"/api/traces/{rid}", headers=XHR)


def wait_trace(c, rid, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        r = trace(c, rid)
        if r.status_code == 200:
            return r.get_json()
        time.sleep(0.1)
    raise AssertionError(f"trace {rid} not stored")


def kinds(t):
    return [s["kind"] for s in t["spans"]]


# --------------------------------------------------------------------------
# Request ids
# --------------------------------------------------------------------------
def test_request_id_header_is_returned_and_a_safe_incoming_id_is_kept(users):
    alice = login("alice")
    r = alice.get("/api/me", headers=XHR)
    assert len(r.headers["X-Request-ID"]) == 32
    r = alice.get("/api/me", headers={**XHR, "X-Request-ID": "eval-run-0001"})
    assert r.headers["X-Request-ID"] == "eval-run-0001"
    r = alice.get("/api/me", headers={**XHR, "X-Request-ID": "bad id <script>"})
    assert r.headers["X-Request-ID"] != "bad id <script>" and len(r.headers["X-Request-ID"]) == 32
    # A request that did no traced work is logged, not stored.
    assert trace(alice, "eval-run-0001").status_code == 404


# --------------------------------------------------------------------------
# Chat trace
# --------------------------------------------------------------------------
def test_chat_answer_links_to_a_trace_with_model_tool_retrieval_and_rerank_spans(users):
    alice = login("alice")
    r, bot = ask(alice, "What should we do about black mould on a bedroom wall?")
    rid = r.headers["X-Request-ID"]
    assert bot["request_id"] == rid
    t = trace(alice, rid).get_json()
    assert t["kind"] == "chat" and t["status"] == "ok" and t["subject"]
    assert {"chat", "context_build", "model_call", "tool", "retrieval", "rerank"} <= set(kinds(t))
    by_id = {s["id"]: s for s in t["spans"]}
    model = next(s for s in t["spans"] if s["kind"] == "model_call")
    assert model["attrs"]["prompt_version"] == "chat-v2" and model["attrs"]["input_tokens"] > 0
    assert model["attrs"]["model"] == "mock" and "cost_usd" not in model["attrs"]       # no cost for the mock
    tool = next(s for s in t["spans"] if s["kind"] == "tool" and s["name"] == "search_knowledge_base")
    assert tool["attrs"]["selected"] and {"source_id", "score", "version"} <= set(tool["attrs"]["selected"][0])
    assert tool["attrs"]["retrieval_mode"] == "rerank"
    retrieval = next(s for s in t["spans"] if s["kind"] == "retrieval")
    rerank_span = next(s for s in t["spans"] if s["kind"] == "rerank")
    assert by_id[retrieval["parent_id"]]["id"] == tool["id"] and rerank_span["parent_id"] == tool["id"]
    ctx = next(s for s in t["spans"] if s["kind"] == "context_build")
    assert ctx["attrs"]["sections"]["system"] > 0 and ctx["attrs"]["method"] == "estimate"
    assert t["input_tokens"] == sum(s["attrs"].get("input_tokens", 0) for s in t["spans"] if s["kind"] == "model_call")


def test_chat_traces_are_private_even_from_reviewers(users):
    alice, bob, rita = login("alice"), login("bob"), login("rita")
    r, _ = ask(alice, "How often is a gas safety check needed?")
    rid = r.headers["X-Request-ID"]
    assert trace(bob, rid).status_code == 404
    assert trace(rita, rid).status_code == 404
    assert rid not in {t["request_id"] for t in rita.get("/api/traces", headers=XHR).get_json()["items"]}
    assert rid in {t["request_id"] for t in alice.get("/api/traces", headers=XHR).get_json()["items"]}


def test_reranker_fallback_is_visible_in_the_trace(users, monkeypatch):
    k = kb()
    monkeypatch.setattr(k, "reranker", BrokenReranker())
    alice = login("alice")
    r, bot = ask(alice, "What should we do about black mould?")
    assert bot["status"] == "ok"
    t = trace(alice, r.headers["X-Request-ID"]).get_json()
    rr = next(s for s in t["spans"] if s["kind"] == "rerank")
    assert rr["status"] == "error" and rr["attrs"]["fallback"] is True and "ThrottlingException" in rr["attrs"]["error"]
    tool = next(s for s in t["spans"] if s["name"] == "search_knowledge_base")
    assert tool["attrs"]["retrieval_mode"] == "cosine" and tool["attrs"]["fallback"] is True
    assert t["fallbacks"] >= 1


# --------------------------------------------------------------------------
# Background jobs
# --------------------------------------------------------------------------
def test_triage_job_has_its_own_trace_linked_to_the_request_that_started_it(users):
    alice, bob, rita = login("alice"), login("bob"), login("rita")
    sid = new_submission(alice)
    sub = alice.get(f"/api/submissions/{sid}", headers=XHR).get_json()
    rid = sub["trace_request_id"]
    t = wait_trace(alice, rid)
    assert t["kind"] == "triage" and t["subject"] == sid and t["parent_request_id"]
    assert kinds(t).count("model_call") >= 2 and "tool" in kinds(t)
    names = {s["name"] for s in t["spans"] if s["kind"] == "tool"}
    assert {"analyze_photo", "estimate_repair_cost", "search_knowledge_base"} & names
    assert trace(rita, rid).status_code == 200            # reviewers see triage traces
    assert trace(bob, rid).status_code == 404
    parent = trace(alice, t["parent_request_id"]).get_json()
    assert rid in {c["request_id"] for c in parent["children"]}


def test_ingestion_steps_are_spans(users):
    rita = login("rita")
    doc_id = upload(rita, "pipes-obs.md", PIPES_MD.replace(b"Burst pipes", b"Frozen pipes")).get_json()["doc_id"]
    v = wait_ingested(rita, doc_id)["versions"][0]
    t = wait_trace(rita, v["request_id"])
    assert t["kind"] == "ingest"
    steps = [s["name"] for s in t["spans"] if s["kind"] == "ingest_step"]
    assert steps == ["extracting", "labeling", "chunking", "embedding"]
    assert login("alice").get(f"/api/traces/{v['request_id']}", headers=XHR).status_code == 404


# --------------------------------------------------------------------------
# Cost and redaction
# --------------------------------------------------------------------------
def test_cost_estimates():
    usage = {"inputTokens": 10_000, "outputTokens": 1_000, "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0}
    assert obs.model_cost("global.anthropic.claude-haiku-4-5-20251001-v1:0", usage) == pytest.approx(0.015)
    assert obs.model_cost("mock", usage) is None
    assert obs.rerank_cost("amazon.rerank-v1:0") == pytest.approx(0.001)
    assert obs.embed_cost("amazon.titan-embed-text-v2:0/512", 1_000_000) == pytest.approx(0.02)


@pytest.mark.parametrize("text, secret", [
    ("key AKIAIOSFODNN7EXAMPLE in use", "AKIAIOSFODNN7EXAMPLE"),
    ("aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
    ('{"password": "hunter22-secret"}', "hunter22"),
    ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "eyJhbGci"),
    ("contact jo.bloggs@example.co.uk today", "jo.bloggs@example.co.uk"),
    ("call 07700 900123 or +44 20 7946 0958", "900123"),
])
def test_redact_masks_secrets_and_personal_data(text, secret):
    out = obs.redact(text)
    assert secret not in out and "[REDACTED" in out


def test_redact_leaves_ordinary_text_and_ids_alone():
    text = "gas-safety#2 scored 0.82; request 3f2c9a1b0d4e4f5a8b7c6d5e4f3a2b1c took 1200 ms in 2026"
    assert obs.redact(text) == text


def test_log_filter_redacts_formatted_messages_and_adds_the_request_id(caplog):
    logger = logging.getLogger("test-redaction")
    handler = logging.StreamHandler(io.StringIO())
    handler.setFormatter(logging.Formatter("[%(request_id)s] %(message)s"))
    handler.addFilter(obs.RedactingFilter())
    logger.addHandler(handler)
    try:
        tracer = obs.Tracer("http", request_id="req-12345678")
        with obs.use(tracer):
            logger.warning("login failed for %s with password=%s", "jo@example.com", "letmein123")
        out = handler.stream.getvalue()
        assert out.startswith("[req-12345678]") and "jo@example.com" not in out and "letmein123" not in out
    finally:
        logger.removeHandler(handler)


def test_stored_span_attributes_are_redacted(users):
    alice = login("alice")
    r, _ = ask(alice, "Tenant jo.bloggs@example.com reports black mould, what should we do?")
    t = trace(alice, r.headers["X-Request-ID"]).get_json()
    tool = next(s for s in t["spans"] if s["name"] == "search_knowledge_base")
    assert "jo.bloggs@example.com" not in str(t["spans"]) and "[REDACTED_EMAIL]" in tool["attrs"]["input"]


def test_trace_pages_render(users):
    alice = login("alice")
    assert alice.get("/traces").status_code == 200
    assert alice.get("/traces/anything").status_code == 200
    assert db.get_trace("does-not-exist") is None

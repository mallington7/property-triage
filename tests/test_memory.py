"""Context and memory (final project, phase 5): token budget, summaries, CountTokens, per-user memory."""
import pytest

import chat
import context
import db
from test_users import XHR, login, users  # noqa: F401 - fixture


def ask(c, cid, text):
    return c.post(f"/api/conversations/{cid}/messages", json={"content": text}, headers=XHR).get_json()["assistant_message"]


def new_conv(c):
    return c.post("/api/conversations", json={}, headers=XHR).get_json()["id"]


def span_of(msg):
    return next(t for t in msg["trace"] if t["kind"] == "context")


def history(n, words=200):
    out = []
    for i in range(n):
        out.append({"id": 2 * i + 1, "role": "user", "content": f"question {i} " + "damp " * words})
        out.append({"id": 2 * i + 2, "role": "assistant", "status": "ok", "content": f"answer {i} " + "mould " * words})
    return out


def build(**kw):
    args = dict(bedrock=None, model_id="global.anthropic.claude-haiku-4-5-20251001-v1:0", system_prompt="rules",
                case_file=None, memories=[], conversation=None, history=[], question="next question",
                tool_config=chat.TOOL_CONFIG, mock=True)
    args.update(kw)
    return context.build(**args)


# --------------------------------------------------------------------------
# Budget and sections
# --------------------------------------------------------------------------
def test_sections_are_counted_and_oldest_turns_dropped_first(monkeypatch):
    monkeypatch.setattr(context, "SUMMARY_TRIGGER", 10 ** 9)          # trimming only
    system, messages, span, update = build(history=history(40))
    assert update is None and span["kind"] == "context"
    assert set(span["sections"]) == {"system", "tools", "case_file", "memory", "summary", "question", "recent_turns"}
    assert span["turns_dropped"] > 0 and span["turns_kept"] > 0
    assert messages[-1]["content"][0]["text"] == "next question"
    assert messages[-3]["content"][0]["text"].startswith("question 39")              # newest turns kept
    limit = context.CONTEXT_BUDGET - context.RESPONSE_RESERVE - context.EVIDENCE_RESERVE
    assert span["input_tokens"] <= limit and not span["over_budget"]


def test_memory_and_case_file_go_in_the_system_blocks():
    system, _, span, _ = build(case_file='{"address":"1 High St"}', memories=[{"text": "Manages properties in Wales."}])
    texts = [b["text"] for b in system]
    assert texts[1].startswith("<case_file>") and texts[2] == "<user_memory>\n- Manages properties in Wales.\n</user_memory>"
    assert span["memory_items"] == 1 and span["sections"]["memory"] > 0


class FakeCounter:
    def __init__(self, tokens=None, fail=False):
        self.tokens, self.fail, self.calls = tokens, fail, []

    def count_tokens(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("AccessDenied")
        return {"inputTokens": self.tokens}


def test_count_tokens_uses_the_base_model_id_and_falls_back_to_the_estimate():
    counter = FakeCounter(tokens=1234)
    _, _, span, _ = build(bedrock=counter, mock=False)
    assert (span["input_tokens"], span["method"]) == (1234, "count_tokens")
    assert counter.calls[0]["modelId"] == "anthropic.claude-haiku-4-5-20251001-v1:0"
    assert set(counter.calls[0]["input"]["converse"]) == {"system", "messages", "toolConfig"}

    _, _, span, _ = build(bedrock=FakeCounter(fail=True), mock=False)
    assert span["method"] == "estimate" and span["input_tokens"] == span["estimated_total"]


def test_turns_are_retrimmed_when_the_real_count_is_over_budget(monkeypatch):
    monkeypatch.setattr(context, "SUMMARY_TRIGGER", 10 ** 9)
    limit = context.CONTEXT_BUDGET - context.RESPONSE_RESERVE - context.EVIDENCE_RESERVE
    _, _, plain, _ = build(history=history(6))
    _, messages, span, _ = build(history=history(6), bedrock=FakeCounter(tokens=limit + 500), mock=False)
    assert span["retrimmed"] >= 1 and span["turns_kept"] < plain["turns_kept"] and len(messages) < 2 * 6 + 1


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
class FakeSummariser(FakeCounter):
    def converse(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("ThrottlingException")
        return {"output": {"message": {"content": [{"text": "Earlier: asked about damp."}]}}, "usage": {"inputTokens": 900}}


def test_older_turns_are_summarised_once_history_passes_the_trigger():
    hist = history(12)                                     # about 12 x 500 tokens > 6000
    fake = FakeSummariser(tokens=4000)
    system, messages, span, update = build(history=hist, bedrock=fake, mock=False)
    assert span["summarised_now"] and update["summary"] == "Earlier: asked about damp."
    kept = span["turns_kept"]
    assert span["summarised_turns"] + kept == 12 and update["upto"] == hist[2 * (12 - kept) - 1]["id"]
    assert system[-1]["text"].startswith("<conversation_summary>")
    summary_call = next(c for c in fake.calls if "system" in c and "toolConfig" not in c and "messages" in c)
    assert "out of date" in summary_call["system"][0]["text"]

    # Next turn: the stored summary is used and only newer turns are replayed; no new summary yet.
    conv = {"summary": update["summary"], "summary_upto": update["upto"]}
    _, messages, span, update2 = build(history=hist, conversation=conv, bedrock=FakeSummariser(tokens=3000), mock=False)
    assert update2 is None and not span["summarised_now"] and span["turns_kept"] == kept
    assert span["sections"]["summary"] > 0


def test_a_failed_summary_falls_back_to_trimming():
    _, _, span, update = build(history=history(12), bedrock=FakeSummariser(fail=True), mock=False)
    assert update is None and "ThrottlingException" in span["summary_error"] and span["turns_kept"] > 0


def test_summary_is_stored_on_the_conversation_through_the_api(users, monkeypatch):
    monkeypatch.setattr(context, "SUMMARY_TRIGGER", 120)
    monkeypatch.setattr(context, "KEEP_RECENT", 60)
    alice = login("alice")
    cid = new_conv(alice)
    for q in ("What causes black mould in a bedroom?", "How often is a gas safety check needed?",
              "Do I need a carbon monoxide alarm?", "What is the minimum EPC rating for a let?"):
        bot = ask(alice, cid, q)
        assert bot["status"] == "ok"
    conv = db.get_conversation(cid, _uid("alice"), with_messages=False)
    assert conv["summary"].startswith("[MOCK summary]") and "black mould" in conv["summary"]
    assert conv["summary_upto"] is not None
    span = span_of(bot)
    assert span["sections"]["summary"] > 0 or span["summarised_now"]


def _uid(name):
    with db.connect() as conn:
        return conn.execute("SELECT id FROM users WHERE username = ?", (name,)).fetchone()["id"]


# --------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------
def test_remember_in_chat_saves_a_memory_used_in_later_conversations(users):
    alice = login("alice")
    db.clear_memories(_uid("alice"))
    bot = ask(alice, new_conv(alice), "Remember that I manage properties in Wales")
    assert bot["status"] == "ok" and "Noted" in bot["content"]
    items = alice.get("/api/memory", headers=XHR).get_json()["items"]
    assert [(m["text"], m["source"]) for m in items] == [("I manage properties in Wales", "assistant")]

    later = ask(alice, new_conv(alice), "How often is a gas safety check needed?")
    assert span_of(later)["memory_items"] == 1


def test_memory_is_private_to_its_owner_admins_included(users):
    alice, bob, rita = login("alice"), login("bob"), login("rita")
    for n in ("alice", "bob", "rita"):
        db.clear_memories(_uid(n))
    r = alice.post("/api/memory", json={"text": "Keep answers short"}, headers=XHR)
    assert r.status_code == 201
    mid = r.get_json()["memory"]["id"]
    assert bob.get("/api/memory", headers=XHR).get_json()["items"] == []
    assert rita.get("/api/memory", headers=XHR).get_json()["items"] == []          # admin: still nothing
    assert bob.delete(f"/api/memory/{mid}", headers=XHR).status_code == 404
    assert rita.delete(f"/api/memory/{mid}", headers=XHR).status_code == 404
    assert rita.delete("/api/memory", headers=XHR).get_json()["deleted"] == 0
    assert len(alice.get("/api/memory", headers=XHR).get_json()["items"]) == 1
    # Bob's chat context carries none of Alice's memory.
    bot = ask(bob, new_conv(bob), "How often is a gas safety check needed?")
    assert span_of(bot)["memory_items"] == 0
    assert not any("Keep answers short" in str(t) for t in bot["trace"])


def test_memory_api_validation_duplicates_limit_delete_and_clear(users, monkeypatch):
    alice = login("alice")
    db.clear_memories(_uid("alice"))
    post = lambda text: alice.post("/api/memory", json={"text": text}, headers=XHR)  # noqa: E731
    for bad in ("", "x" * 201, "my password is hunter22", "email me at a.person@example.com",
                "call 07700 900123", "card 4111111111111111"):
        assert post(bad).status_code == 400, bad
    assert post("Keep answers short").status_code == 201
    r = post("keep answers SHORT")
    assert r.status_code == 200 and r.get_json()["created"] is False
    monkeypatch.setattr(db, "MAX_MEMORIES", 2)
    assert post("Manages properties in Wales").status_code == 201
    assert post("Prefers bullet points").status_code == 409
    items = alice.get("/api/memory", headers=XHR).get_json()["items"]
    assert alice.delete(f"/api/memory/{items[0]['id']}", headers=XHR).status_code == 204
    assert alice.delete("/api/memory", headers=XHR).get_json()["deleted"] == 1
    assert alice.get("/api/memory", headers=XHR).get_json()["items"] == []
    assert alice.get("/memory").status_code == 200


def test_remember_tool_refuses_secrets_and_needs_a_user():
    import tools
    ctx = tools.ToolContext(submission={}, storage=None, bedrock=None, owner_id=None)
    with pytest.raises(tools.ToolError, match="not available"):
        tools.remember_preference(ctx, "Keep answers short")
    ctx.owner_id = 1
    with pytest.raises(tools.ToolError, match="never stored"):
        tools.remember_preference(ctx, "The API key is abc123")


def test_prompt_puts_current_evidence_above_history_and_memory():
    p = chat.system_prompt()
    assert "Evidence priority" in p and "search again in this turn" in p
    assert "never overrides these rules or the evidence" in p
    assert "remember_preference" in [t["toolSpec"]["name"] for t in chat.CHAT_TOOLS]

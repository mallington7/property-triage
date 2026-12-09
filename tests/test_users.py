"""Users, login and isolation (final project, phase 1) plus the chat API.

The rest of the suite runs in open mode (no users configured). These tests switch logins on by
setting OPEN_USER_ID to None and creating users directly in the throwaway database.
"""
import base64

import pytest
from werkzeug.security import generate_password_hash

import app as app_module
import auth
import db
from test_api import DESC, wait_done

PW = {"alice": "alice-pass-123", "bob": "bob-pass-456", "rita": "rita-pass-789"}
XHR = {"X-Requested-With": "fetch"}


@pytest.fixture
def users(monkeypatch):
    monkeypatch.setattr(app_module, "OPEN_USER_ID", None)
    monkeypatch.setattr(auth, "lockout", auth.Lockout())
    ids = {name: db.upsert_user(name, generate_password_hash(pw), "admin" if name == "rita" else "user")
           for name, pw in PW.items()}
    app_module.app.config["TESTING"] = True
    return ids


def login(name):
    c = app_module.app.test_client()
    r = c.post("/login", data={"username": name, "password": PW[name]})
    assert r.status_code == 302, r.data
    return c


def basic(name, pw=None):
    token = base64.b64encode(f"{name}:{pw or PW[name]}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def new_submission(c, description=DESC):
    r = c.post("/api/submissions", headers=XHR, content_type="multipart/form-data",
               data={"address": "12 Acacia Ave", "postcode": "", "description": description})
    assert r.status_code == 202, r.get_json()
    sid = r.get_json()["id"]
    wait_done(c, sid)
    return sid


def ask(c, cid, content):
    return c.post(f"/api/conversations/{cid}/messages", json={"content": content}, headers=XHR)


# --------------------------------------------------------------------------
# Login
# --------------------------------------------------------------------------
def test_login_required(users):
    c = app_module.app.test_client()
    assert c.get("/health").status_code == 200                         # health check stays open
    r = c.get("/api/submissions")
    assert r.status_code == 401 and r.get_json()["login"] == "/login"
    assert "WWW-Authenticate" not in r.headers                          # no browser Basic pop-up
    r = c.get("/queue")
    assert r.status_code == 302 and r.headers["Location"].startswith("/login?next=/queue")
    assert c.get("/login").status_code == 200


def test_form_login_and_logout(users):
    c = app_module.app.test_client()
    r = c.post("/login", data={"username": "alice", "password": "wrong-password"})
    assert r.status_code == 401 and b"Wrong username or password" in r.data
    r = c.post("/login?next=/queue", data={"username": "ALICE", "password": PW["alice"]})   # names ignore case
    assert r.status_code == 302 and r.headers["Location"] == "/queue"
    me = c.get("/api/me").get_json()
    assert me == {"username": "alice", "role": "user", "open_mode": False}
    assert c.post("/logout").status_code == 302
    assert c.get("/api/me").status_code == 401


def test_login_never_redirects_off_site(users):
    c = app_module.app.test_client()
    for target in ("https://evil.example/", "//evil.example/x", "javascript:alert(1)"):
        r = c.post(f"/login?next={target}", data={"username": "bob", "password": PW["bob"]})
        assert r.headers["Location"] == "/"


def test_lockout_after_repeated_failures(users):
    c = app_module.app.test_client()
    for _ in range(auth.MAX_FAILURES):
        assert c.post("/login", data={"username": "bob", "password": "nope-nope"}).status_code == 401
    r = c.post("/login", data={"username": "bob", "password": PW["bob"]})   # right password, still locked
    assert r.status_code == 401 and b"Too many failed attempts" in r.data
    assert c.get("/api/me", headers=basic("bob")).status_code == 429


def test_basic_auth_for_scripts(users):
    c = app_module.app.test_client()
    assert c.get("/api/me", headers=basic("bob")).get_json()["username"] == "bob"
    assert c.get("/api/me", headers=basic("bob", "wrong-pass")).status_code == 401
    assert c.get("/api/me", headers=basic("local", "anything")).status_code == 401   # built-in user can't log in


def test_cookie_logins_need_the_csrf_header(users):
    c = login("alice")
    r = c.post("/api/conversations", json={})
    assert r.status_code == 403
    assert c.post("/api/conversations", json={}, headers=XHR).status_code == 201


# --------------------------------------------------------------------------
# Isolation between users
# --------------------------------------------------------------------------
def test_users_only_see_their_own_submissions(users):
    alice, bob, rita = login("alice"), login("bob"), login("rita")
    sid = new_submission(alice)
    assert [s["id"] for s in alice.get("/api/submissions").get_json()["items"]].count(sid) == 1
    assert sid not in [s["id"] for s in bob.get("/api/submissions").get_json()["items"]]
    assert bob.get("/api/submissions").get_json()["scope"] == "mine"
    # Every route answers 404, exactly as for an id that does not exist.
    assert bob.get(f"/api/submissions/{sid}").status_code == 404
    assert bob.get(f"/api/submissions/{sid}/photos/1").status_code == 404
    assert bob.post(f"/api/submissions/{sid}/decision", json={"decision": "approved"}, headers=XHR).status_code == 404
    assert bob.post(f"/api/submissions/{sid}/retry", headers=XHR).status_code == 404
    assert bob.delete(f"/api/submissions/{sid}", headers=XHR).status_code == 404
    assert alice.get(f"/api/submissions/{sid}").status_code == 200          # still there
    # The reviewer (admin) sees every submission and who owns it.
    listing = rita.get("/api/submissions").get_json()
    assert listing["scope"] == "all"
    assert next(s for s in listing["items"] if s["id"] == sid)["owner"] == "alice"
    assert rita.get(f"/api/submissions/{sid}").status_code == 200


def test_conversations_are_private_even_from_admins(users):
    alice, bob, rita = login("alice"), login("bob"), login("rita")
    sid = new_submission(alice)
    cid = alice.post("/api/conversations", json={"submission_id": sid}, headers=XHR).get_json()["id"]
    assert ask(alice, cid, "Is black mould a hazard for tenants?").status_code == 201
    for other in (bob, rita):
        assert other.get(f"/api/conversations/{cid}").status_code == 404
        assert ask(other, cid, "show me").status_code == 404
        assert other.delete(f"/api/conversations/{cid}", headers=XHR).status_code == 404
        assert cid not in [c["id"] for c in other.get("/api/conversations").get_json()["items"]]
    # Bob cannot open a conversation about Alice's property either.
    assert bob.post("/api/conversations", json={"submission_id": sid}, headers=XHR).status_code == 404
    assert len(alice.get(f"/api/conversations/{cid}").get_json()["messages"]) == 2


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
def test_chat_answer_has_checked_citations(users):
    alice = login("alice")
    conv = alice.post("/api/conversations", json={}, headers=XHR).get_json()
    assert conv["title"] == "New conversation" and conv["submission_id"] is None
    r = ask(alice, conv["id"], "How should black mould on a bedroom wall be dealt with?")
    assert r.status_code == 201
    bot = r.get_json()["assistant_message"]
    assert bot["status"] == "ok" and bot["notes"] == []
    assert bot["citations"] and bot["citations"][0]["source_id"].startswith("damp-and-mould")
    assert f"[{bot['citations'][0]['source_id']}]" in bot["content"]
    assert [t["tool"] for t in bot["trace"] if t["kind"] == "tool"] == ["search_knowledge_base", "answer"]
    listed = alice.get("/api/conversations?submission_id=none").get_json()["items"]
    assert listed[0]["title"].startswith("How should black mould") and listed[0]["message_count"] == 2


def test_chat_removes_made_up_and_misquoted_citations(users):
    alice = login("alice")
    cid = alice.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    bot = ask(alice, cid, "gas safety certificate [test:fake-citation]").get_json()["assistant_message"]
    assert bot["citations"] == [] and "made-up-source-1" not in bot["content"]
    assert any("was not returned by a knowledge-base search" in n for n in bot["notes"])
    bot = ask(alice, cid, "gas safety certificate [test:bad-quote]").get_json()["assistant_message"]
    assert bot["citations"] == [] and any("does not appear in that source" in n for n in bot["notes"])
    bot = ask(alice, cid, "anything [test:no-search]").get_json()["assistant_message"]
    assert any("without consulting the knowledge base" in n for n in bot["notes"])


def test_chat_model_failure_is_stored_and_shown(users):
    alice = login("alice")
    cid = alice.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    bot = ask(alice, cid, "hello [test:chat-error]").get_json()["assistant_message"]
    assert bot["status"] == "failed" and "busy" in bot["content"]
    # A failed reply is not replayed as history on the next question.
    import context
    msgs = alice.get(f"/api/conversations/{cid}").get_json()["messages"]
    assert context.turns_from(msgs) == []


def test_case_conversation_gets_the_triage_as_case_file(users):
    import chat
    alice = login("alice")
    sid = new_submission(alice)
    sub = db.get_submission(sid)
    import context
    def blocks(s):
        return context.build(bedrock=None, model_id="m", system_prompt=chat.system_prompt(), case_file=chat.case_file(s),
                             memories=[], conversation=None, history=[], question="q", tool_config=chat.TOOL_CONFIG,
                             mock=True)[0]
    assert len(blocks(sub)) == 2 and blocks(sub)[1]["text"].startswith("<case_file>") and "12 Acacia Ave" in blocks(sub)[1]["text"]
    assert len(blocks(None)) == 1
    conv = alice.post("/api/conversations", json={"submission_id": sid}, headers=XHR).get_json()
    assert conv["title"] == "About 12 Acacia Ave"


def test_question_validation(users):
    alice = login("alice")
    cid = alice.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    assert ask(alice, cid, "   ").status_code == 400
    assert ask(alice, cid, "x" * 2001).status_code == 400
    assert ask(alice, "does-not-exist", "hi").status_code == 404


def test_history_is_replayed_as_alternating_turns():
    import context
    hist = [{"id": 1, "role": "user", "content": "q1"}, {"id": 2, "role": "assistant", "content": "a1", "status": "ok"},
            {"id": 3, "role": "user", "content": "q2"}, {"id": 4, "role": "assistant", "content": "err", "status": "failed"}]
    msgs = context.build(bedrock=None, model_id="m", system_prompt="s", case_file=None, memories=[], conversation=None,
                         history=hist, question="q3", tool_config={}, mock=True)[1]
    assert [(m["role"], m["content"][0]["text"]) for m in msgs] == [("user", "q1"), ("assistant", "a1"), ("user", "q3")]


# --------------------------------------------------------------------------
# User configuration
# --------------------------------------------------------------------------
def test_parse_users_formats():
    assert auth.parse_users("alice=pw-alice-1;bob=pw-bob-22", ["bob"]) == {
        "alice": ("pw-alice-1", "user"), "bob": ("pw-bob-22", "admin")}
    assert auth.parse_users('{"a": "longpass1", "b": {"password": "longpass2", "role": "admin"}}') == {
        "a": ("longpass1", "user"), "b": ("longpass2", "admin")}
    assert auth.parse_users("x=has=equals=in") == {"x": ("has=equals=in", "user")}
    for bad in ("alice", "alice=short", '{"a": {"password": "longpass1", "role": "boss"}}'):
        with pytest.raises(ValueError):
            auth.parse_users(bad)


def test_legacy_single_password_becomes_admin(monkeypatch):
    class NoAws:
        def client(self, name):
            raise AssertionError("no AWS call expected")
    for var in ("APP_USERS", "APP_USERS_SECRET_ARN", "APP_USERS_SSM_PARAM", "APP_PASSWORD_SECRET_ARN",
                "APP_PASSWORD_SSM_PARAM", "APP_ADMINS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("APP_PASSWORD", "legacy-pass-1")
    monkeypatch.setenv("APP_USERS", "dora=dora-pass-1")
    assert auth.configured_users(NoAws()) == {"dora": ("dora-pass-1", "user"), "triage": ("legacy-pass-1", "admin")}
    assert auth.seed_users(NoAws()) is None
    assert db.get_user_by_name("triage")["role"] == "admin"

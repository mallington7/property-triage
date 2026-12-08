"""Property triage: Flask API + pages.

Users log in (auth.py); every submission and conversation belongs to one user.

Flow: the submit page posts a description and photos -> the API validates them, stores the photos
(local disk or S3) and a submission row (SQLite), and starts the triage in a background thread ->
the result page polls the API until the triage is Ready / Needs review / Failed -> a reviewer
approves or rejects it from the queue.
"""
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_file, session, url_for
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import auth
import chat
import db
import triage
from kb import get_kb
from photos import PhotoError, process_uploads
from schemas import (MAX_ADDRESS_CHARS, MAX_DESCRIPTION_CHARS, MAX_PHOTO_BYTES, MAX_PHOTOS,
                     MIN_DESCRIPTION_CHARS, SubmissionInput)
from storage import LocalStorage, make_storage

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
DATA_DIR = os.path.dirname(os.path.abspath(db.DB_PATH))

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PHOTOS * MAX_PHOTO_BYTES + 1024 * 1024

_session = boto3.Session(region_name=AWS_REGION)
_bedrock = _session.client("bedrock-runtime", config=Config(
    read_timeout=120, retries={"max_attempts": 4, "mode": "adaptive"}))
storage = make_storage(_session, DATA_DIR)
_jobs = ThreadPoolExecutor(max_workers=int(os.environ.get("TRIAGE_WORKERS", "2")), thread_name_prefix="triage")

db.init_db()

# Build/load the knowledge-base index in the background so startup isn't blocked by embedding calls.
def _warm_kb():
    try:
        get_kb(_bedrock).ensure_index()
    except Exception:  # noqa: BLE001 - search retries lazily; the tool reports failures to the agent
        log.exception("Knowledge index build failed")


threading.Thread(target=_warm_kb, name="kb-index", daemon=True).start()

LIMITS = {
    "max_photos": MAX_PHOTOS,
    "max_photo_mb": MAX_PHOTO_BYTES // (1024 * 1024),
    "min_description": MIN_DESCRIPTION_CHARS,
    "max_description": MAX_DESCRIPTION_CHARS,
    "max_address": MAX_ADDRESS_CHARS,
}


# --------------------------------------------------------------------------
# Login (see auth.py): a session cookie for browsers, HTTP Basic for scripts.
# --------------------------------------------------------------------------
app.secret_key = auth.secret_key(DATA_DIR)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",          # the cookie is not sent on cross-site POSTs (CSRF)
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower() in ("1", "true", "on"),
    PERMANENT_SESSION_LIFETIME=timedelta(hours=int(os.environ.get("SESSION_HOURS", "12"))),
)
OPEN_USER_ID = auth.seed_users(_session)     # set only when no users are configured (local dev)
PUBLIC_PATHS = ("/health", "/login")


def _load_password(session=None):
    """Second-project single password source (kept for the legacy 'triage' admin login)."""
    return auth._read_source(session or _session, "APP_PASSWORD", "APP_PASSWORD_SECRET_ARN", "APP_PASSWORD_SSM_PARAM")


def _client_ip():
    return request.remote_addr


@app.before_request
def _require_login():
    g.user = None
    if request.path in PUBLIC_PATHS or request.path.startswith("/static/"):
        return None
    if OPEN_USER_ID:
        g.user = db.get_user(OPEN_USER_ID)
        return None
    uid = session.get("uid")
    if uid:
        g.user = db.get_user(uid)
        if g.user is None:          # account removed since login
            session.clear()
        elif (request.method not in ("GET", "HEAD", "OPTIONS") and request.path.startswith("/api/")
              and request.headers.get("X-Requested-With") != "fetch"):
            # Second CSRF guard for cookie logins: other sites cannot set custom headers.
            return jsonify(error="Missing X-Requested-With header."), 403
    auth_header = request.authorization
    if g.user is None and auth_header and auth_header.type == "basic":
        try:
            g.user = auth.authenticate(auth_header.username, auth_header.password, _client_ip())
        except PermissionError as exc:
            return jsonify(error=str(exc)), 429
    if g.user:
        return None
    if request.path.startswith("/api/"):
        return jsonify(error="Login required.", login="/login"), 401
    return redirect(url_for("page_login", next=request.full_path.rstrip("?")))


def _is_admin():
    return bool(g.user) and g.user["role"] == "admin"


def _scope():
    """owner_id filter for submissions: admins (reviewers) see everything, users only their own."""
    return None if _is_admin() else g.user["id"]


def _safe_next(target):
    parts = urlsplit(target or "")
    if parts.scheme or parts.netloc or not (target or "").startswith("/") or target.startswith("//"):
        return "/"
    return target


@app.route("/login", methods=["GET", "POST"])
def page_login():
    if OPEN_USER_ID:
        return redirect("/")
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")[:64]
        try:
            user = auth.authenticate(username, request.form.get("password", "")[:256], _client_ip())
            error = None if user else "Wrong username or password."
        except PermissionError as exc:
            user, error = None, str(exc)
        if user:
            session.clear()                 # new session id on login (no fixation)
            session.permanent = True
            session["uid"] = user["id"]
            log.info('{"event": "login", "user": "%s"}', user["username"])
            return redirect(_safe_next(request.args.get("next")))
        return render_template("login.html", page="login", error=error, username=username), 401
    return render_template("login.html", page="login", error=None, username="")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("page_login"))


def _start_triage(sid):
    _jobs.submit(triage.run_triage, sid, _bedrock, storage)


# --------------------------------------------------------------------------
# Errors: the API always answers JSON
# --------------------------------------------------------------------------
@app.errorhandler(RequestEntityTooLarge)
def _too_large(_e):
    return jsonify(error=f"Upload too large: at most {MAX_PHOTOS} photos of "
                         f"{LIMITS['max_photo_mb']} MB each."), 413


@app.errorhandler(HTTPException)
def _http_error(e):
    if request.path.startswith("/api/"):
        return jsonify(error=e.description or e.name), e.code
    return e


@app.errorhandler(Exception)
def _unhandled(e):
    log.exception("Unhandled error")
    if request.path.startswith("/api/"):
        return jsonify(error="Unexpected server error."), 500
    return "Unexpected server error.", 500


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.context_processor
def _globals():
    return {"model_id": "mock" if triage.MOCK else triage.MODEL_ID, "region": AWS_REGION,
            "current_user": g.get("user"), "open_mode": bool(OPEN_USER_ID)}


@app.get("/")
def page_submit():
    return render_template("submit.html", page="submit", limits=LIMITS)


@app.get("/s/<sid>")
def page_result(sid):
    return render_template("result.html", page="result", sid=sid)


@app.get("/queue")
def page_queue():
    return render_template("queue.html", page="queue")


@app.get("/knowledge")
def page_knowledge():
    return render_template("knowledge.html", page="knowledge")


@app.get("/ask")
def page_ask():
    return render_template("ask.html", page="ask")


@app.get("/health")
def health():
    return jsonify(status="ok", model=triage.MODEL_ID, mock=triage.MOCK, region=AWS_REGION,
                   storage="s3" if not isinstance(storage, LocalStorage) else "local")


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def _public(sub):
    """Shape a submission for the frontend (no storage keys)."""
    sub = dict(sub)
    sub["photos"] = [{"idx": p["idx"], "width": p["width"], "height": p["height"],
                      "original_name": p["original_name"],
                      "url": f"/api/submissions/{sub['id']}/photos/{p['idx']}"} for p in sub["photos"]]
    return sub


@app.post("/api/submissions")
def create_submission():
    form = request.form
    try:
        data = SubmissionInput(address=form.get("address", ""), postcode=form.get("postcode"),
                               description=form.get("description", ""))
    except ValidationError as exc:
        fields = {".".join(str(p) for p in err["loc"]): err["msg"].removeprefix("Value error, ")
                  for err in exc.errors()}
        return jsonify(error="Please fix the highlighted fields.", fields=fields), 400
    try:
        photos = process_uploads(request.files.getlist("photos"))
    except PhotoError as exc:
        return jsonify(error=str(exc), fields={"photos": str(exc)}), 400

    sid = db.new_id()
    for p in photos:
        p["key"] = f"{sid}/{p['idx']}.jpg"
        storage.put(p["key"], p["data"], p["content_type"])
    db.create_submission(sid, data, photos, owner_id=g.user["id"])
    log.info("Submission %s created with %d photo(s)", sid, len(photos))
    _start_triage(sid)
    return jsonify(id=sid, status=db.STATUS_PROCESSING, url=f"/s/{sid}"), 202


@app.get("/api/submissions")
def list_submissions():
    status = request.args.get("status") or None
    if status and status not in db.STATUSES:
        return jsonify(error="Unknown status filter."), 400
    scope = _scope()
    return jsonify(items=db.list_submissions(status, owner_id=scope), counts=db.counts(owner_id=scope),
                   scope="all" if scope is None else "mine")


@app.get("/api/submissions/<sid>")
def get_submission(sid):
    sub = db.get_submission(sid, owner_id=_scope())
    if not sub:
        abort(404, "Submission not found.")
    return jsonify(_public(sub))


@app.get("/api/submissions/<sid>/photos/<int:idx>")
def get_photo(sid, idx):
    sub = db.get_submission(sid, owner_id=_scope())
    photo = next((p for p in (sub or {}).get("photos", []) if p["idx"] == idx), None)
    if not photo:
        abort(404, "Photo not found.")
    if isinstance(storage, LocalStorage):
        return send_file(storage.local_path(photo["storage_key"]), mimetype=photo["content_type"], max_age=3600)
    return redirect(storage.url(photo["storage_key"]))


@app.post("/api/submissions/<sid>/retry")
def retry_submission(sid):
    sub = db.get_submission(sid, owner_id=_scope())
    if not sub:
        abort(404, "Submission not found.")
    if sub["status"] != db.STATUS_FAILED:
        return jsonify(error="Only failed submissions can be retried."), 409
    if db.mark_processing(sid):
        _start_triage(sid)
    return jsonify(id=sid, status=db.STATUS_PROCESSING), 202


@app.post("/api/submissions/<sid>/decision")
def decide(sid):
    body = request.get_json(silent=True) or {}
    decision = body.get("decision")
    note = (body.get("note") or "").strip()[:1000] or None
    if decision not in db.DECISIONS:
        return jsonify(error="decision must be approved, rejected or pending."), 400
    sub = db.get_submission(sid, owner_id=_scope())
    if not sub:
        abort(404, "Submission not found.")
    if sub["status"] == db.STATUS_PROCESSING:
        return jsonify(error="Wait for the triage to finish before deciding."), 409
    if decision == "rejected" and not note:
        return jsonify(error="Add a note explaining the rejection.", fields={"note": "Required when rejecting."}), 400
    db.save_decision(sid, decision, note)
    return jsonify(_public(db.get_submission(sid, owner_id=_scope())))


@app.get("/api/knowledge")
def knowledge_documents():
    kb = get_kb(_bedrock)
    if not kb.ready:
        kb.ensure_index()
    return jsonify(documents=kb.documents(), embedder=kb.embedder.name, min_score=kb.embedder.min_score)


@app.get("/api/knowledge/search")
def knowledge_search():
    q = (request.args.get("q") or "").strip()
    if len(q) < 3:
        return jsonify(error="Type at least 3 characters."), 400
    kb = get_kb(_bedrock)
    hits = kb.search(q[:500], top_k=6)
    for h in hits:
        h["relevant"] = h["score"] >= kb.embedder.min_score
    return jsonify(query=q, results=hits, min_score=kb.embedder.min_score)


@app.delete("/api/submissions/<sid>")
def delete_submission(sid):
    keys = db.delete_submission(sid, owner_id=_scope())
    if keys is None:
        abort(404, "Submission not found.")
    for key in keys:
        try:
            storage.delete(key)
        except Exception:  # noqa: BLE001 - row is gone; an orphaned photo is logged, not fatal
            log.warning("Could not delete photo %s", key, exc_info=True)
    return "", 204


# --------------------------------------------------------------------------
# Conversations (chat). Private to their owner, admins included: another user's id is a 404.
# --------------------------------------------------------------------------
_busy = set()                  # conversations with a reply in progress (one at a time each)
_busy_lock = threading.Lock()


def _my_conversation(cid, with_messages=True):
    conv = db.get_conversation(cid, g.user["id"], with_messages=with_messages)
    if not conv:
        abort(404, "Conversation not found.")
    return conv


@app.get("/api/me")
def me():
    u = g.user
    return jsonify(username=u["username"], role=u["role"], open_mode=bool(OPEN_USER_ID))


@app.get("/api/conversations")
def list_conversations():
    sid = request.args.get("submission_id")
    if sid == "none":       # general conversations only
        items = [c for c in db.list_conversations(g.user["id"]) if c["submission_id"] is None]
    else:
        items = db.list_conversations(g.user["id"], submission_id=sid or None)
    return jsonify(items=items)


@app.post("/api/conversations")
def create_conversation():
    body = request.get_json(silent=True) or {}
    sid = body.get("submission_id") or None
    title = (body.get("title") or "").strip()[:120]
    if sid:
        sub = db.get_submission(sid, owner_id=_scope())
        if not sub:
            abort(404, "Submission not found.")
        title = title or f"About {sub['address']}"[:120]
    conv = db.create_conversation(g.user["id"], title or "New conversation", submission_id=sid)
    return jsonify(conv), 201


@app.get("/api/conversations/<cid>")
def get_conversation(cid):
    return jsonify(_my_conversation(cid))


@app.delete("/api/conversations/<cid>")
def delete_conversation(cid):
    if not db.delete_conversation(cid, g.user["id"]):
        abort(404, "Conversation not found.")
    return "", 204


@app.post("/api/conversations/<cid>/messages")
def post_message(cid):
    body = request.get_json(silent=True) or {}
    content = (body.get("content") or "").strip()
    if not content:
        return jsonify(error="Type a question.", fields={"content": "Required."}), 400
    if len(content) > chat.MAX_QUESTION_CHARS:
        return jsonify(error=f"Keep questions under {chat.MAX_QUESTION_CHARS} characters.",
                       fields={"content": "Too long."}), 400
    conv = _my_conversation(cid)
    sub = None
    if conv["submission_id"]:
        sub = db.get_submission(conv["submission_id"], owner_id=_scope())
        if not sub:              # access to the property was lost since the conversation started
            abort(404, "Submission not found.")
    with _busy_lock:
        if cid in _busy:
            return jsonify(error="Still answering the previous question."), 409
        _busy.add(cid)
    try:
        history = conv["messages"]
        user_msg = db.add_message(cid, "user", content)
        if not history and conv["title"] in ("New conversation", ""):
            db.rename_conversation(cid, g.user["id"], content[:80])
        out = chat.reply(content, history, _bedrock, get_kb(_bedrock), storage=storage, submission=sub)
        bot_msg = db.add_message(cid, "assistant", out.pop("content"), **out)
    finally:
        with _busy_lock:
            _busy.discard(cid)
    return jsonify(user_message=user_msg, assistant_message=bot_msg), 201


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True)

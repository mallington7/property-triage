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
from flask import Flask, Response, abort, g, jsonify, redirect, render_template, request, send_file, session, url_for
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import auth
import chat
import db
import docstore
import ingest
import labeler
import observability as obs
import tools
import triage
from extract import ExtractError, MAX_FILE_BYTES
from kb import get_kb
import rerank
from photos import PhotoError, process_uploads
from schemas import (MAX_ADDRESS_CHARS, MAX_DESCRIPTION_CHARS, MAX_PHOTO_BYTES, MAX_PHOTOS,
                     MIN_DESCRIPTION_CHARS, SubmissionInput)
from storage import LocalStorage, make_storage

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
DATA_DIR = os.path.dirname(os.path.abspath(db.DB_PATH))

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
obs.install_log_redaction()     # masks keys, secrets, emails and phone numbers; adds the request id
log = logging.getLogger("app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PHOTOS * MAX_PHOTO_BYTES + 1024 * 1024

_session = boto3.Session(region_name=AWS_REGION)
_bedrock = _session.client("bedrock-runtime", config=Config(
    read_timeout=120, retries={"max_attempts": 4, "mode": "adaptive"}))
storage = make_storage(_session, DATA_DIR)
_jobs = ThreadPoolExecutor(max_workers=int(os.environ.get("TRIAGE_WORKERS", "2")), thread_name_prefix="triage")
# Ingestion runs one file at a time: keeps embedding calls under Bedrock limits and SQLite writes serial.
_ingest_jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")

db.init_db()

# Build/load the knowledge-base index in the background so startup isn't blocked by embedding calls.
def _warm_kb():
    try:
        kb = get_kb(_bedrock)
        kb.storage = storage
        kb.ensure_index()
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
def _start_trace():
    """Request id (X-Request-ID in and out) and the request's tracer. Registered before the login check."""
    g.tracer = None
    if request.path.startswith("/static/"):
        return
    g.tracer = obs.Tracer("http", request_id=obs.request_id_from(request.headers.get("X-Request-ID")),
                          method=request.method, path=request.path)
    obs.activate(g.tracer)


@app.after_request
def _trace_response(resp):
    tracer = getattr(g, "tracer", None)
    if tracer:
        resp.headers["X-Request-ID"] = tracer.request_id
        tracer.root.set(http_status=resp.status_code)
        if resp.status_code >= 500:
            tracer.root.status = "error"
    return resp


@app.teardown_request
def _finish_trace(exc):
    tracer = getattr(g, "tracer", None)
    if not tracer:
        return
    if exc is not None:
        tracer.root.error(f"{type(exc).__name__}: {exc}")
    if tracer.owner_id is None and getattr(g, "user", None):
        tracer.owner_id = g.user["id"]
    # Store traces that did real work (spans below the root, or a background job) or failed; log every request.
    tracer.finish(store=len(tracer.spans) > 1 or tracer.root.status == "error" or "started_job" in tracer.root.attrs)
    obs.deactivate()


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
    tracer = getattr(g, "tracer", None)
    if tracer:
        tracer.root.set(started_job="triage")
    _jobs.submit(triage.run_triage, sid, _bedrock, storage, parent_request_id=tracer.request_id if tracer else None)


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


@app.get("/traces")
def page_traces():
    return render_template("traces.html", page="traces", request_id=None)


@app.get("/traces/<request_id>")
def page_trace(request_id):
    return render_template("traces.html", page="traces", request_id=request_id)


@app.get("/memory")
def page_memory():
    return render_template("memory.html", page="memory")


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
    categories = [c for c in request.args.getlist("category") if c] or None
    tags = [t for t in request.args.getlist("tag") if t] or None
    unknown = [c for c in categories or [] if c not in labeler.CATEGORIES] + [t for t in tags or [] if t not in labeler.TAGS]
    if unknown:
        return jsonify(error=f"Unknown filter value(s): {', '.join(unknown)}."), 400
    kb = get_kb(_bedrock)
    if not kb.ready:
        kb.ensure_index()
    # The agent's selection first, then the near misses, so the threshold and per-document cap are visible.
    ranked, info = rerank.rank(kb, q[:500], categories=categories, tags=tags)
    selected = rerank.select(ranked, info, top_k=6)
    chosen = {h["id"] for h in selected}
    misses = [{**h, "relevant": False} for h in ranked if h["id"] not in chosen]
    results = [{**h, "relevant": True} for h in selected] + misses[:max(0, 6 - len(selected))]
    return jsonify(query=q, results=results, min_score=info["threshold"], retrieval=info,
                   filters={"categories": categories, "tags": tags})


# --------------------------------------------------------------------------
# Knowledge documents: upload -> background ingestion (ingest.py); admins manage, everyone reads.
# --------------------------------------------------------------------------
def _require_admin():
    if not _is_admin():
        abort(403, "Only reviewers (admins) can change the knowledge base.")


def _kb():
    kb = get_kb(_bedrock)
    kb.storage = storage
    return kb


def _start_ingest(version_id, data):
    kb = _kb()
    tracer = getattr(g, "tracer", None)
    if tracer:
        tracer.root.set(started_job="ingest")
    _ingest_jobs.submit(ingest.run, version_id, data, bedrock=_bedrock, model_id=triage.MODEL_ID,
                        embedder=kb.embedder, storage=storage, kb=kb, mock=triage.MOCK,
                        parent_request_id=tracer.request_id if tracer else None,
                        owner_id=g.user["id"] if getattr(g, "user", None) else None)


def _get_doc(doc_id, with_versions=True):
    doc = docstore.get_document(doc_id, with_versions=with_versions)
    if not doc:
        abort(404, "Document not found.")
    return doc


@app.get("/api/documents")
def list_documents():
    return jsonify(documents=docstore.list_documents(), can_edit=_is_admin(),
                   taxonomy={"categories": labeler.CATEGORIES, "tags": labeler.TAGS},
                   max_mb=MAX_FILE_BYTES // (1024 * 1024))


@app.post("/api/documents")
def upload_document():
    _require_admin()
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose a file to upload.", fields={"file": "Required."}), 400
    data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        return jsonify(error=f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.", fields={"file": "Too large."}), 413
    if not data:
        return jsonify(error="The file is empty.", fields={"file": "Empty file."}), 400
    title = (request.form.get("title") or "").strip()[:200] or None
    source_url = (request.form.get("source_url") or "").strip()[:500] or None
    if source_url and not source_url.startswith(("http://", "https://")):
        return jsonify(error="The source URL must start with http:// or https://.", fields={"source_url": "Invalid URL."}), 400
    try:
        doc_id, version_id, n, dup = ingest.create_upload(
            f.filename, data, g.user["id"], storage, title=title,
            publisher=(request.form.get("publisher") or "").strip()[:200] or None, source_url=source_url)
    except ExtractError as exc:
        return jsonify(error=str(exc), fields={"file": str(exc)}), 400
    if dup:
        return jsonify(duplicate=True, doc_id=doc_id, version=n, status=dup["status"],
                       message=f"This exact file is already in the knowledge base as {doc_id} v{n}. Nothing was added."), 200
    log.info('{"event": "document_uploaded", "doc": "%s", "version": %d, "bytes": %d}', doc_id, n, len(data))
    _start_ingest(version_id, data)
    return jsonify(doc_id=doc_id, version=n, status="queued"), 202


@app.get("/api/documents/<doc_id>")
def get_document(doc_id):
    doc = _get_doc(doc_id)
    current = next((v for v in doc["versions"] if v["version"] == doc["current_version"]), None)
    doc["chunks"] = docstore.get_chunks(current["id"]) if current else []
    for v in doc["versions"]:
        for key in ("original_key", "md_key", "json_key"):
            v[key.replace("_key", "_available")] = bool(v.pop(key))
        v["uploaded_by"] = docstore.users_name(v["uploaded_by"])
    return jsonify(doc)


@app.patch("/api/documents/<doc_id>")
def edit_document(doc_id):
    """Correct labels and source details. Labels set here are 'manual' and survive re-ingestion."""
    _require_admin()
    doc = _get_doc(doc_id, with_versions=False)
    body = request.get_json(silent=True) or {}
    updates, fields = {}, {}
    title = None
    if "title" in body:
        title = " ".join(str(body["title"] or "").split())[:200]
        if not title:
            fields["title"] = "Required."
        elif title == doc["title"]:
            title = None
    if "category" in body:
        if body["category"] not in labeler.CATEGORIES:
            fields["category"] = "Not a known category."
        updates["category"] = body["category"]
    if "tags" in body:
        tags = body["tags"] if isinstance(body["tags"], list) else []
        bad = [t for t in tags if t not in labeler.TAGS]
        if bad or len(tags) > labeler.MAX_TAGS:
            fields["tags"] = f"Unknown tag(s): {', '.join(map(str, bad))}." if bad else f"At most {labeler.MAX_TAGS} tags."
        updates["tags"] = list(dict.fromkeys(tags))
    for key, limit in (("publisher", 200), ("source_url", 500)):
        if key in body:
            updates[key] = (str(body[key] or "")).strip()[:limit] or None
    if updates.get("source_url") and not updates["source_url"].startswith(("http://", "https://")):
        fields["source_url"] = "Must start with http:// or https://."
    if fields:
        return jsonify(error="Please fix the highlighted fields.", fields=fields), 400
    if not updates and not title:
        return jsonify(error="Nothing to change."), 400
    if title and docstore.in_progress(doc_id):
        return jsonify(error="Wait for the current upload to finish before renaming."), 409
    if "category" in updates or "tags" in updates:
        updates.update(label_source="manual", label_confidence=None)
    if updates:
        docstore.update_document(doc_id, **updates)
    if title:   # the title is part of each embedding input: re-embed (tags/category/source never are)
        ingest.change_title(doc_id, title, _kb().embedder)
        updates["title"] = title
    if doc["current_version"]:
        ingest.write_metadata(doc_id, doc["current_version"], storage)
    _kb().reload()           # filters and citation details change at once; no re-embedding needed
    log.info('{"event": "document_edited", "doc": "%s", "fields": %s}', doc_id, sorted(updates))
    return get_document(doc_id)


@app.post("/api/documents/<doc_id>/versions")
def replace_document(doc_id):
    """Upload a new version. The current version keeps serving searches until the new one is ready."""
    _require_admin()
    _get_doc(doc_id, with_versions=False)
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose a file to upload.", fields={"file": "Required."}), 400
    data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        return jsonify(error=f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.", fields={"file": "Too large."}), 413
    if not data:
        return jsonify(error="The file is empty.", fields={"file": "Empty file."}), 400
    if docstore.in_progress(doc_id):
        return jsonify(error="A version of this document is still being processed."), 409
    try:
        got_id, version_id, n, dup = ingest.create_upload(f.filename, data, g.user["id"], storage, doc_id=doc_id)
    except ExtractError as exc:
        return jsonify(error=str(exc), fields={"file": str(exc)}), 400
    if dup:
        where = f"v{n} of this document" if got_id == doc_id else f"{got_id} v{n}"
        return jsonify(duplicate=True, doc_id=got_id, version=n, status=dup["status"],
                       message=f"This exact file is already in the knowledge base as {where}. Nothing was added."), 200
    log.info('{"event": "document_replaced", "doc": "%s", "version": %d, "bytes": %d}', doc_id, n, len(data))
    _start_ingest(version_id, data)
    return jsonify(doc_id=doc_id, version=n, status="queued"), 202


@app.delete("/api/documents/<doc_id>")
def delete_document(doc_id):
    _require_admin()
    _get_doc(doc_id, with_versions=False)
    if docstore.in_progress(doc_id):
        return jsonify(error="A version of this document is still being processed."), 409
    out = ingest.delete_document(doc_id, storage)
    _kb().reload()
    return jsonify(deleted=doc_id, **out)


@app.post("/api/documents/<doc_id>/<action>")
def archive_document(doc_id, action):
    if action not in ("archive", "restore"):
        abort(404)
    _require_admin()
    doc = _get_doc(doc_id, with_versions=False)
    docstore.update_document(doc_id, archived=1 if action == "archive" else 0)
    if doc["current_version"]:
        ingest.write_metadata(doc_id, doc["current_version"], storage)
    _kb().reload()
    log.info('{"event": "document_%sd", "doc": "%s"}', action, doc_id)
    return get_document(doc_id)


@app.post("/api/documents/<doc_id>/versions/<int:n>/retry")
def retry_document(doc_id, n):
    _require_admin()
    v = docstore.get_version(doc_id, n)
    if not v:
        abort(404, "Version not found.")
    if v["status"] != "failed":
        return jsonify(error="Only failed versions can be retried."), 409
    try:
        data = storage.get(v["original_key"])
    except Exception:  # noqa: BLE001
        return jsonify(error="The original file is no longer stored. Upload it again."), 410
    docstore.update_version(v["id"], status="queued", error=None, finished_at=None)
    _start_ingest(v["id"], data)
    return jsonify(doc_id=doc_id, version=n, status="queued"), 202


@app.get("/api/documents/<doc_id>/versions/<int:n>/<kind>")
def document_file(doc_id, n, kind):
    """The extracted Markdown, the JSON metadata or the original file of one version."""
    v = docstore.get_version(doc_id, n)
    key = {"markdown": "md_key", "metadata": "json_key", "original": "original_key"}.get(kind)
    if not v or not key or not v.get(key):
        abort(404, "File not found.")
    data = storage.get(v[key])
    if kind == "markdown":
        return Response(data, mimetype="text/markdown; charset=utf-8")
    if kind == "metadata":
        return Response(data, mimetype="application/json")
    from extract import CONTENT_TYPES
    return Response(data, mimetype=CONTENT_TYPES.get(v["format"], "application/octet-stream"),
                    headers={"Content-Disposition": f'attachment; filename="{v["filename"]}"',
                             "X-Content-Type-Options": "nosniff"})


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
        if g.tracer:
            g.tracer.kind, g.tracer.subject = "chat", cid
        out = chat.reply(content, history, _bedrock, get_kb(_bedrock), storage=storage, submission=sub,
                         conversation=conv, memories=db.list_memories(g.user["id"]), owner_id=g.user["id"])
        update = out.pop("summary_update")
        if update:
            db.set_conversation_summary(cid, g.user["id"], update["summary"], update["upto"], update["tokens"])
        bot_msg = db.add_message(cid, "assistant", out.pop("content"), **out,
                                 request_id=g.tracer.request_id if g.tracer else None)
    finally:
        with _busy_lock:
            _busy.discard(cid)
    return jsonify(user_message=user_msg, assistant_message=bot_msg), 201


# --------------------------------------------------------------------------
# Traces (observability.py). A trace is visible to its owner. Reviewers (admins) also see triage,
# ingestion and other non-chat traces; chat traces stay private, like the conversations.
# --------------------------------------------------------------------------
def _can_see_trace(t):
    return t["owner_id"] == g.user["id"] or (_is_admin() and t["kind"] != "chat")


@app.get("/api/traces")
def list_traces_api():
    if _is_admin():
        mine = db.list_traces(owner_id=g.user["id"], limit=100)
        others = db.list_traces(limit=100, kinds=["triage", "ingest", "http"])
        items = sorted({t["request_id"]: t for t in mine + others}.values(), key=lambda t: -t["started_at"])[:100]
    else:
        items = db.list_traces(owner_id=g.user["id"], limit=100)
    return jsonify(items=items)


@app.get("/api/traces/<request_id>")
def get_trace_api(request_id):
    t = db.get_trace(request_id)
    if not t or not _can_see_trace(t):
        abort(404, "Trace not found.")
    t["children"] = [c for c in t["children"] if _can_see_trace(db.get_trace(c["request_id"]) or {"owner_id": None, "kind": "chat"})]
    return jsonify(t)


# --------------------------------------------------------------------------
# Memory: the signed-in user's own remembered preferences and facts. Nobody else's, admins included.
# --------------------------------------------------------------------------
@app.get("/api/memory")
def list_memory():
    return jsonify(items=db.list_memories(g.user["id"]), limit=db.MAX_MEMORIES)


@app.post("/api/memory")
def add_memory():
    """The explicit "Remember this" action."""
    body = request.get_json(silent=True) or {}
    try:
        text = tools.check_memory_text(body.get("text"))
    except tools.ToolError as exc:
        return jsonify(error=str(exc), fields={"text": str(exc)}), 400
    cid = body.get("conversation_id") or None
    if cid and not db.get_conversation(cid, g.user["id"], with_messages=False):
        cid = None
    try:
        memory, created = db.add_memory(g.user["id"], text, "user", cid)
    except ValueError as exc:
        return jsonify(error=str(exc)), 409
    return jsonify(memory=memory, created=created), 201 if created else 200


@app.delete("/api/memory/<int:memory_id>")
def delete_memory(memory_id):
    if not db.delete_memory(g.user["id"], memory_id):
        abort(404, "Memory not found.")
    return "", 204


@app.delete("/api/memory")
def clear_memory():
    return jsonify(deleted=db.clear_memories(g.user["id"]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True)

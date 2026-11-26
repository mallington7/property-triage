"""Property triage: Flask API + pages.

Flow: the submit page posts a description and photos -> the API validates them, stores the photos
(local disk or S3) and a submission row (SQLite), and starts the triage in a background thread ->
the result page polls the API until the triage is Ready / Needs review / Failed -> a reviewer
approves or rejects it from the queue.
"""
import hmac
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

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
# Login: HTTP Basic auth when a password is configured. On AWS it comes from Secrets Manager or
# an SSM Parameter Store SecureString, so it never appears in code, the image or the instance's
# user data. A plain APP_PASSWORD environment variable is for local use.
# --------------------------------------------------------------------------
APP_USER = os.environ.get("APP_USER", "triage")


def _load_password(session=None):
    session = session or _session
    arn = os.environ.get("APP_PASSWORD_SECRET_ARN")
    if arn:
        return session.client("secretsmanager").get_secret_value(SecretId=arn)["SecretString"]
    param = os.environ.get("APP_PASSWORD_SSM_PARAM")
    if param:
        return session.client("ssm").get_parameter(Name=param, WithDecryption=True)["Parameter"]["Value"]
    return os.environ.get("APP_PASSWORD") or None


APP_PASSWORD = _load_password()
if not APP_PASSWORD:
    log.warning("No APP_PASSWORD / APP_PASSWORD_SECRET_ARN set: the app is open to anyone who can reach it.")


@app.before_request
def _require_login():
    if not APP_PASSWORD or request.path == "/health":
        return None
    auth = request.authorization
    if (auth and auth.type == "basic"
            and hmac.compare_digest((auth.username or "").encode(), APP_USER.encode())
            and hmac.compare_digest((auth.password or "").encode(), APP_PASSWORD.encode())):
        return None
    return Response("Login required.", 401, {"WWW-Authenticate": 'Basic realm="Property Triage", charset="UTF-8"'})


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
    return {"model_id": "mock" if triage.MOCK else triage.MODEL_ID, "region": AWS_REGION}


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
    db.create_submission(sid, data, photos)
    log.info("Submission %s created with %d photo(s)", sid, len(photos))
    _start_triage(sid)
    return jsonify(id=sid, status=db.STATUS_PROCESSING, url=f"/s/{sid}"), 202


@app.get("/api/submissions")
def list_submissions():
    status = request.args.get("status") or None
    if status and status not in db.STATUSES:
        return jsonify(error="Unknown status filter."), 400
    return jsonify(items=db.list_submissions(status), counts=db.counts())


@app.get("/api/submissions/<sid>")
def get_submission(sid):
    sub = db.get_submission(sid)
    if not sub:
        abort(404, "Submission not found.")
    return jsonify(_public(sub))


@app.get("/api/submissions/<sid>/photos/<int:idx>")
def get_photo(sid, idx):
    sub = db.get_submission(sid)
    photo = next((p for p in (sub or {}).get("photos", []) if p["idx"] == idx), None)
    if not photo:
        abort(404, "Photo not found.")
    if isinstance(storage, LocalStorage):
        return send_file(storage.local_path(photo["storage_key"]), mimetype=photo["content_type"], max_age=3600)
    return redirect(storage.url(photo["storage_key"]))


@app.post("/api/submissions/<sid>/retry")
def retry_submission(sid):
    sub = db.get_submission(sid)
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
    sub = db.get_submission(sid)
    if not sub:
        abort(404, "Submission not found.")
    if sub["status"] == db.STATUS_PROCESSING:
        return jsonify(error="Wait for the triage to finish before deciding."), 409
    if decision == "rejected" and not note:
        return jsonify(error="Add a note explaining the rejection.", fields={"note": "Required when rejecting."}), 400
    db.save_decision(sid, decision, note)
    return jsonify(_public(db.get_submission(sid)))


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
    keys = db.delete_submission(sid)
    if keys is None:
        abort(404, "Submission not found.")
    for key in keys:
        try:
            storage.delete(key)
        except Exception:  # noqa: BLE001 - row is gone; an orphaned photo is logged, not fatal
            log.warning("Could not delete photo %s", key, exc_info=True)
    return "", 204


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True)

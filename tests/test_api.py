"""HTTP API: request validation, background processing, reviewer decisions, error handling."""
import io
import time

import pytest

import app as app_module
from conftest import make_image

DESC = "Two-bed terraced house, gas combi boiler. Black mould in the back bedroom corner."


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


def submit(client, **fields):
    data = {"address": "12 Acacia Ave", "postcode": "", "description": DESC}
    data.update({k: v for k, v in fields.items() if k != "photos"})
    data["photos"] = [(io.BytesIO(b), n) for n, b in fields.get("photos", [])]
    return client.post("/api/submissions", data=data, content_type="multipart/form-data")


def wait_done(client, sid, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/api/submissions/{sid}").get_json()
        if body["status"] != "processing":
            return body
        time.sleep(0.2)
    raise AssertionError("triage did not finish")


def test_submit_and_poll_to_result(client):
    res = submit(client, photos=[("a.jpg", make_image())])
    assert res.status_code == 202
    body = wait_done(client, res.get_json()["id"])
    assert body["status"] in ("ready", "needs_review")
    assert body["result"]["summary"] and body["trace"]
    assert "storage_key" not in body["photos"][0]          # internal keys never exposed
    photo = client.get(body["photos"][0]["url"])
    assert photo.status_code == 200 and photo.mimetype == "image/jpeg"


def test_field_errors_returned(client):
    res = submit(client, address="x", postcode="NOPE", description="short")
    assert res.status_code == 400
    assert set(res.get_json()["fields"]) == {"address", "postcode", "description"}


def test_bad_photo_rejected(client):
    res = submit(client, photos=[("x.jpg", b"not an image at all" * 10)])
    assert res.status_code == 400 and "photos" in res.get_json()["fields"]


def test_upload_too_large_returns_json_413(client, monkeypatch):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 1000)
    res = submit(client, photos=[("a.jpg", make_image(size=(800, 800)))])
    assert res.status_code == 413 and "too large" in res.get_json()["error"]


def test_unknown_ids_and_filters(client):
    assert client.get("/api/submissions/nope").status_code == 404
    assert client.get("/api/submissions?status=bogus").status_code == 400
    assert client.get("/api/submissions/nope/photos/1").status_code == 404


def test_reviewer_decisions(client):
    sid = submit(client).get_json()["id"]
    wait_done(client, sid)
    post = lambda body: client.post(f"/api/submissions/{sid}/decision", json=body)  # noqa: E731
    assert post({"decision": "maybe"}).status_code == 400
    r = post({"decision": "rejected"})
    assert r.status_code == 400 and "note" in r.get_json()["fields"]
    r = post({"decision": "approved", "note": "fine"})
    assert r.status_code == 200 and r.get_json()["decision"] == "approved"
    assert client.post(f"/api/submissions/{sid}/retry").status_code == 409    # only failed ones


def test_failed_triage_can_be_retried(client):
    sid = submit(client, description=DESC + " [test:model-error]").get_json()["id"]
    assert wait_done(client, sid)["status"] == "failed"
    assert client.post(f"/api/submissions/{sid}/retry").status_code == 202
    assert wait_done(client, sid)["status"] == "failed"   # same trigger fails again, but the retry ran


def test_delete_removes_submission_and_photos(client):
    sid = submit(client, photos=[("a.jpg", make_image())]).get_json()["id"]
    wait_done(client, sid)
    path = app_module.storage.local_path(f"{sid}/1.jpg")
    assert client.delete(f"/api/submissions/{sid}").status_code == 204
    assert client.get(f"/api/submissions/{sid}").status_code == 404
    import os
    assert not os.path.exists(path)


def test_queue_counts_awaiting_review(client):
    body = client.get("/api/submissions").get_json()
    assert "awaiting_review" in body["counts"]


def test_knowledge_search(client):
    res = client.get("/api/knowledge/search?q=black mould on a bedroom wall").get_json()
    assert res["results"][0]["id"].startswith("damp-and-mould")
    assert client.get("/api/knowledge/search?q=a").status_code == 400


def test_password_sources(monkeypatch):
    class FakeSession:
        def client(self, name):
            class C:
                def get_secret_value(self, SecretId):
                    return {"SecretString": f"secret:{SecretId}"}

                def get_parameter(self, Name, WithDecryption):
                    assert WithDecryption
                    return {"Parameter": {"Value": f"param:{Name}"}}
            return C()
    for var in ("APP_PASSWORD_SECRET_ARN", "APP_PASSWORD_SSM_PARAM", "APP_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    assert app_module._load_password(FakeSession()) is None
    monkeypatch.setenv("APP_PASSWORD", "plain")
    assert app_module._load_password(FakeSession()) == "plain"
    monkeypatch.setenv("APP_PASSWORD_SSM_PARAM", "/p")
    assert app_module._load_password(FakeSession()) == "param:/p"
    monkeypatch.setenv("APP_PASSWORD_SECRET_ARN", "arn:s")
    assert app_module._load_password(FakeSession()) == "secret:arn:s"


def test_login_required_when_password_set(client, monkeypatch):
    import base64
    monkeypatch.setattr(app_module, "APP_PASSWORD", "s3cret")
    assert client.get("/health").status_code == 200                       # health check stays open
    r = client.get("/api/submissions")
    assert r.status_code == 401 and "Basic" in r.headers["WWW-Authenticate"]
    bad = base64.b64encode(b"triage:wrong").decode()
    assert client.get("/api/submissions", headers={"Authorization": f"Basic {bad}"}).status_code == 401
    good = base64.b64encode(b"triage:s3cret").decode()
    assert client.get("/api/submissions", headers={"Authorization": f"Basic {good}"}).status_code == 200
    assert client.get("/", headers={"Authorization": f"Basic {good}"}).status_code == 200

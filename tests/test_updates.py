"""Document updates and re-embedding (final project, phase 3): replace, duplicates, rename, delete."""
import io
import os

import docstore
from test_ingest import PIPES_MD, kb, upload, wait_ingested
from test_users import XHR, login, users  # noqa: F401 - fixture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = open(os.path.join(ROOT, "demo", "gas-safety-policy-v1.docx"), "rb").read()
V2 = open(os.path.join(ROOT, "demo", "gas-safety-policy-v2.docx"), "rb").read()
QUESTION = "How far ahead should we book the annual gas safety check engineer?"


def replace(c, doc_id, name, data):
    return c.post(f"/api/documents/{doc_id}/versions", headers=XHR, content_type="multipart/form-data",
                  data={"file": (io.BytesIO(data), name)})


def booking_chunk(doc_id):
    return next(c for c in kb().chunks if c["doc"] == doc_id and c["heading"] == "Booking the annual check")


def test_replace_switches_the_current_version_and_reuses_unchanged_embeddings(users):
    rita = login("rita")
    r = upload(rita, "gas-safety-policy-v1.docx", V1)
    doc_id = r.get_json()["doc_id"]
    v1 = wait_ingested(rita, doc_id)["versions"][0]
    assert v1["status"] == "ready" and v1["stats"]["chunks"] == 4
    assert "4 weeks" in booking_chunk(doc_id)["text"]

    # Chat on v1 cites version 1.
    cid = rita.post("/api/conversations", json={}, headers=XHR).get_json()["id"]
    bot = rita.post(f"/api/conversations/{cid}/messages", json={"content": QUESTION}, headers=XHR).get_json()["assistant_message"]
    assert bot["citations"] and bot["citations"][0]["source_id"].startswith(doc_id) and bot["citations"][0]["version"] == 1

    r = replace(rita, doc_id, "gas-safety-policy-v2.docx", V2)
    assert r.status_code == 202 and r.get_json()["version"] == 2
    d = wait_ingested(rita, doc_id)
    v2, old = d["versions"][0], d["versions"][1]
    assert (v2["version"], v2["status"], old["status"], d["current_version"]) == (2, "ready", "superseded", 2)
    assert (v2["stats"]["new_embeddings"], v2["stats"]["reused_embeddings"]) == (1, 3)   # one section changed
    assert v2["stats"]["replaces_version"] == 1 and v2["stats"]["unchanged_content"] is False
    chunk = booking_chunk(doc_id)
    assert "8 weeks" in chunk["text"] and chunk["version"] == 2
    assert not any("4 weeks before" in c["text"] for c in kb().chunks)                    # v1 no longer retrievable

    bot = rita.post(f"/api/conversations/{cid}/messages", json={"content": QUESTION}, headers=XHR).get_json()["assistant_message"]
    assert bot["citations"][0]["version"] == 2

    # Re-uploading v2 (same bytes): nothing new.
    r = replace(rita, doc_id, "gas-safety-policy-v2.docx", V2)
    assert r.status_code == 200 and r.get_json()["duplicate"] is True
    assert len(rita.get(f"/api/documents/{doc_id}").get_json()["versions"]) == 2
    meta = rita.get(f"/api/documents/{doc_id}/versions/1/metadata").get_json()
    assert meta["version"] == 1


def test_same_text_in_a_new_file_makes_a_version_with_no_new_embeddings(users):
    rita = login("rita")
    doc_id = upload(rita, "pipes.md", PIPES_MD.replace(b"Frozen pipes", b"Lagged pipes")).get_json()["doc_id"]
    wait_ingested(rita, doc_id)
    assert replace(rita, doc_id, "pipes.md", PIPES_MD.replace(b"Frozen pipes", b"Lagged pipes") + b"\n").status_code == 202
    v = wait_ingested(rita, doc_id)["versions"][0]
    assert v["version"] == 2 and v["stats"]["unchanged_content"] is True
    assert (v["stats"]["new_embeddings"], v["stats"]["reused_embeddings"]) == (0, 2)


def test_a_failed_new_version_leaves_the_current_one_in_service(users):
    from test_ingest import blank_pdf
    rita = login("rita")
    doc_id = upload(rita, "pipes.md", PIPES_MD.replace(b"Frozen pipes", b"Leaking pipes")).get_json()["doc_id"]
    wait_ingested(rita, doc_id)
    before = [c["id"] for c in kb().chunks if c["doc"] == doc_id]
    assert replace(rita, doc_id, "scan.pdf", blank_pdf()).status_code == 202
    d = wait_ingested(rita, doc_id)
    assert d["versions"][0]["status"] == "failed" and d["current_version"] == 1
    assert [c["id"] for c in kb().chunks if c["doc"] == doc_id] == before
    listed = {x["id"]: x for x in rita.get("/api/documents").get_json()["documents"]}
    assert listed[doc_id]["status"] == "failed" and listed[doc_id]["current_version"] == 1


def test_replace_refused_while_a_version_is_processing(users):
    rita = login("rita")
    doc_id = upload(rita, "pipes.md", PIPES_MD.replace(b"Frozen pipes", b"Busy pipes")).get_json()["doc_id"]
    wait_ingested(rita, doc_id)
    v = docstore.get_version(doc_id, 1)
    docstore.update_version(v["id"], status="embedding")
    try:
        assert replace(rita, doc_id, "x.md", b"## a\nother text here").status_code == 409
        assert rita.delete(f"/api/documents/{doc_id}", headers=XHR).status_code == 409
    finally:
        docstore.update_version(v["id"], status="ready")


def test_tag_change_does_not_re_embed_but_title_change_does(users):
    rita = login("rita")
    doc_id = upload(rita, "pipes.md", PIPES_MD.replace(b"Frozen pipes", b"Noisy pipes")).get_json()["doc_id"]
    wait_ingested(rita, doc_id)

    def count():
        with docstore.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    before = count()
    assert rita.patch(f"/api/documents/{doc_id}", json={"tags": ["repair"], "publisher": "Someone"}, headers=XHR).status_code == 200
    assert count() == before
    r = rita.patch(f"/api/documents/{doc_id}", json={"title": "Noisy and knocking pipes"}, headers=XHR)
    assert r.status_code == 200
    d = r.get_json()
    assert d["title"] == "Noisy and knocking pipes"
    step = d["versions"][0]["trace"][-1]
    assert step["step"] == "re-embedded after title change" and step["new_embeddings"] == 2
    assert step["removed_embeddings"] == 2                         # old-title vectors no longer used by any chunk
    hit = next(c for c in kb().chunks if c["doc"] == doc_id)
    assert hit["title"] == "Noisy and knocking pipes"
    assert rita.patch(f"/api/documents/{doc_id}", json={"title": "  "}, headers=XHR).status_code == 400


def test_delete_removes_everything_but_shared_embeddings(users):
    rita = login("rita")
    text = PIPES_MD.replace(b"Frozen pipes", b"Shared pipes")
    a = upload(rita, "a.md", text).get_json()["doc_id"]
    b = upload(rita, "b.md", text + b"\n\n").get_json()["doc_id"]       # same text, different bytes
    wait_ingested(rita, a)
    assert wait_ingested(rita, b)["versions"][0]["stats"]["reused_embeddings"] == 2
    keys = [v[k] for v in docstore.get_document(a, with_versions=True)["versions"] for k in ("original_key", "md_key", "json_key")]
    import app as app_module
    paths = [app_module.storage.local_path(k) for k in keys]
    assert all(os.path.exists(p) for p in paths)

    r = rita.delete(f"/api/documents/{a}", headers=XHR)
    assert r.status_code == 200 and r.get_json()["embeddings"] == 0      # b still uses them
    assert not any(os.path.exists(p) for p in paths)
    assert rita.get(f"/api/documents/{a}").status_code == 404
    assert not [c for c in kb().chunks if c["doc"] == a] and [c for c in kb().chunks if c["doc"] == b]
    r = rita.delete(f"/api/documents/{b}", headers=XHR)
    assert r.get_json()["embeddings"] == 2                               # now nothing uses them
    assert login("bob").delete("/api/documents/gas-safety", headers=XHR).status_code == 403
    assert rita.delete("/api/documents/nope", headers=XHR).status_code == 404


def test_only_admins_upload_new_versions(users):
    assert replace(login("bob"), "gas-safety", "x.md", b"## a\nbody text").status_code == 403

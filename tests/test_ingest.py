"""Knowledge-base ingestion (final project, phase 2): extraction, labelling, pipeline, API, filters."""
import io
import json
import os
import time

import pytest

import app as app_module
import docstore
import ingest
import labeler
import tools
from extract import ExtractError, extract
from kb import get_kb
from schemas import DocumentMetadata
from test_users import XHR, login, users  # noqa: F401 - fixture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = os.path.join(ROOT, "knowledge", "seed")
DOCS = os.path.join(ROOT, "knowledge", "docs")

PIPES_MD = b"""---
title: Frozen pipes in rented homes
publisher: Test Water Board
source_url: https://example.org/frozen-pipes
---
## Prevention
Landlords should lag pipes in lofts and unheated spaces before winter. Tenants should keep the heating on low when away.

## After a burst
Turn off the stopcock, open the taps to drain the system and call a plumber. Any wet plaster must be dried before redecorating.
"""


def kb():
    k = get_kb(app_module._bedrock)
    k.ensure_index()
    return k


def upload(c, name, data, **form):
    return c.post("/api/documents", headers=XHR, content_type="multipart/form-data",
                  data={"file": (io.BytesIO(data), name), **form})


def wait_ingested(c, doc_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        d = c.get(f"/api/documents/{doc_id}").get_json()
        if d["versions"][0]["status"] in ("ready", "failed"):
            return d
        time.sleep(0.1)
    raise AssertionError("ingestion did not finish")


def blank_pdf():
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=595, height=842)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(os.listdir(SEED)))
def test_seed_files_extract_exactly_like_their_markdown_source(name):
    slug = name.rsplit(".", 1)[0]
    want = extract(f"{slug}.md", open(os.path.join(DOCS, f"{slug}.md"), "rb").read())
    got = extract(name, open(os.path.join(SEED, name), "rb").read())
    assert (got.title, got.publisher, got.source_url, got.sections) == \
           (want.title, want.publisher, want.source_url, want.sections)
    if name.endswith(".pdf"):
        assert got.page_count >= 1


def test_seed_covers_every_format():
    assert {n.rsplit(".", 1)[1] for n in os.listdir(SEED)} == {"pdf", "docx", "md"}


@pytest.mark.parametrize("name,data,message", [
    ("notes.exe", b"MZ...", "Unsupported file type"),
    ("fake.pdf", b"hello", "is not a PDF"),
    ("fake.docx", b"hello", "is not a Word document"),
    ("broken.docx", b"PK\x03\x04garbage", "could not be read"),
    ("empty.md", b"", "empty"),
    ("blank.pdf", None, "OCR"),
    ("bin.txt", b"abc\x00def", "binary"),
])
def test_bad_files_fail_with_a_clear_message(name, data, message):
    with pytest.raises(ExtractError, match=message):
        extract(name, blank_pdf() if data is None else data)


def test_markdown_without_front_matter_uses_first_heading_as_title():
    doc = extract("x.md", b"# My guide\nIntro text.\n## Part one\nBody one.\n### Detail\nBody two.")
    assert doc.title == "My guide"
    assert doc.sections == [("", "Intro text."), ("Part one", "Body one."), ("Detail", "Body two.")]


def test_chunking_splits_long_sections_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = ingest.chunk_sections("doc", "Title", [("Heading", text)], max_chars=300)
    assert len(chunks) > 3 and [c["id"] for c in chunks][:2] == ["doc#1", "doc#2"]
    assert all(len(c["text"]) <= 330 for c in chunks)
    first_last = chunks[0]["text"].rsplit(". ", 1)[-1]
    assert chunks[1]["text"].startswith(first_last.rstrip(".")) or first_last in chunks[1]["text"]


# --------------------------------------------------------------------------
# Labelling
# --------------------------------------------------------------------------
def test_labels_are_restricted_to_the_taxonomy():
    lab = labeler.Labels(category="gas_safety", tags=["deadline", "made_up", "deadline", "certificate"])
    assert lab.tags == ["deadline", "certificate"]
    with pytest.raises(Exception):
        labeler.Labels(category="not_a_category")


def test_model_labelling_and_its_failure_fallback():
    class Fake:
        def __init__(self, payload=None, boom=False):
            self.payload, self.boom = payload, boom

        def converse(self, **kw):
            assert kw["toolConfig"]["toolChoice"] == {"tool": {"name": "label_document"}}
            if self.boom:
                raise RuntimeError("throttled")
            return {"output": {"message": {"content": [{"toolUse": {"input": self.payload}}]}},
                    "usage": {"inputTokens": 900, "outputTokens": 40}}

    labels, info = labeler.label(Fake({"category": "flood_risk", "tags": ["inspection", "nope"], "language": "en",
                                       "confidence": 0.9}), "m", "Floods", "text")
    assert (labels.category.value, labels.tags, info["source"]) == ("flood_risk", ["inspection"], "ai")
    labels, info = labeler.label(Fake(boom=True), "m", "Floods", "text")
    assert (labels.category.value, labels.tags, info["source"]) == ("other", [], "failed")
    labels, info = labeler.label(Fake({"category": "invented"}), "m", "Floods", "text")
    assert info["source"] == "failed"


# --------------------------------------------------------------------------
# Seed + pipeline
# --------------------------------------------------------------------------
def test_seed_documents_are_ingested_through_the_pipeline():
    k = kb()
    docs = {d["id"]: d for d in docstore.list_documents()}
    seeded = {n.rsplit(".", 1)[0] for n in os.listdir(SEED)}
    assert seeded <= set(docs)
    for slug in seeded:
        d = docs[slug]
        assert d["status"] == "ready" and d["current_version"] == 1 and d["chunk_count"] > 0
    assert docs["gas-safety"]["category"] == "gas_safety" and docs["gas-safety"]["latest_format"] == "docx"
    assert docs["flood-risk"]["category"] == "flood_risk" and docs["flood-risk"]["latest_format"] == "pdf"
    assert k.get("gas-safety#2")["heading"] == "Records"           # citable ids unchanged from the hand-built index


def test_search_filters_by_category_and_tag():
    k = kb()
    hits = k.search("annual safety check certificate", top_k=6, categories=["electrical_safety"])
    assert hits and {h["category"] for h in hits} == {"electrical_safety"}
    tagged = k.search("annual safety check certificate", top_k=6, tags=["certificate"])
    assert tagged and all("certificate" in h["tags"] for h in tagged)
    assert k.search("anything", categories=["other"], tags=["scotland"]) == []


def test_search_tool_passes_filters_and_says_when_they_match_nothing():
    ctx = tools.ToolContext(submission={"photos": []}, storage=None, bedrock=None, kb=kb())
    out = tools.run_tool(ctx, "search_knowledge_base", {"query": "gas safety record", "categories": ["gas_safety", "bogus"]})
    assert out["filters"]["categories"] == ["gas_safety"] and out["results"]
    assert all(r["category"] == "gas_safety" for r in out["results"])
    out = tools.run_tool(ctx, "search_knowledge_base", {"query": "gas safety record", "categories": ["flood_risk"],
                                                        "tags": ["scotland"]})
    assert out["results"] == [] and "without filters" in out["note"]


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def test_upload_ingest_search_and_files(users):
    rita = login("rita")
    r = upload(rita, "frozen-pipes.md", PIPES_MD)
    assert r.status_code == 202 and r.get_json()["status"] == "queued"
    doc_id = r.get_json()["doc_id"]
    d = wait_ingested(rita, doc_id)
    v = d["versions"][0]
    assert v["status"] == "ready", v
    assert d["title"] == "Frozen pipes in rented homes" and d["publisher"] == "Test Water Board"
    assert v["stats"]["chunks"] == 2 and v["stats"]["new_embeddings"] == 2
    assert [t["step"] for t in v["trace"]] == ["extracting", "labeling", "chunking", "embedding"]
    assert v["uploaded_by"] == "rita" and len(d["chunks"]) == 2 and d["chunks"][0]["chunk_id"] == f"{doc_id}#1"
    meta = rita.get(f"/api/documents/{doc_id}/versions/1/metadata").get_json()
    DocumentMetadata.model_validate(meta)
    assert meta["status"] == "current" and meta["uploaded_by"] == "rita" and meta["file_hash"] == ingest.sha256(PIPES_MD)
    md = rita.get(f"/api/documents/{doc_id}/versions/1/markdown")
    assert md.status_code == 200 and b"## After a burst" in md.data
    orig = rita.get(f"/api/documents/{doc_id}/versions/1/original")
    assert orig.data == PIPES_MD and "attachment" in orig.headers["Content-Disposition"]
    hits = rita.get("/api/knowledge/search?q=burst pipe stopcock plumber").get_json()["results"]
    assert hits[0]["id"].startswith(doc_id)
    listed = {x["id"]: x for x in rita.get("/api/documents").get_json()["documents"]}
    assert listed[doc_id]["status"] == "ready" and listed[doc_id]["chunk_count"] == 2


def test_uploading_pdf_and_docx(users):
    rita = login("rita")
    for name in ("cracks-and-movement.pdf", "damp-and-mould.docx"):
        data = open(os.path.join(SEED, name), "rb").read()
        r = upload(rita, name, data)
        assert r.status_code == 200 and r.get_json()["duplicate"] is True    # same bytes as the seed
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Gutter maintenance")
    pdf.ln(12)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, "Gutters should be cleared every autumn. Blocked gutters cause damp on external walls.")
    r = upload(rita, "gutters.pdf", bytes(pdf.output()))
    d = wait_ingested(rita, r.get_json()["doc_id"])
    assert d["versions"][0]["status"] == "ready" and d["title"] == "Gutter maintenance"
    assert d["versions"][0]["page_count"] == 1


def test_only_admins_change_the_knowledge_base(users):
    bob = login("bob")
    assert upload(bob, "x.md", PIPES_MD).status_code == 403
    assert bob.patch("/api/documents/gas-safety", json={"tags": []}, headers=XHR).status_code == 403
    assert bob.post("/api/documents/gas-safety/archive", headers=XHR).status_code == 403
    listing = bob.get("/api/documents").get_json()
    assert listing["can_edit"] is False and listing["documents"]
    assert bob.get("/api/knowledge/search?q=gas safety").status_code == 200


def test_failed_ingestion_is_visible_and_retryable(users):
    rita = login("rita")
    r = upload(rita, "scan.pdf", blank_pdf())
    doc_id = r.get_json()["doc_id"]
    d = wait_ingested(rita, doc_id)
    assert d["versions"][0]["status"] == "failed" and "OCR" in d["versions"][0]["error"]
    listed = {x["id"]: x for x in rita.get("/api/documents").get_json()["documents"]}
    assert listed[doc_id]["status"] == "failed" and "OCR" in listed[doc_id]["latest_error"]
    assert rita.post(f"/api/documents/{doc_id}/versions/1/retry", headers=XHR).status_code == 202
    assert wait_ingested(rita, doc_id)["versions"][0]["status"] == "failed"
    assert upload(rita, "virus.exe", b"MZ").status_code == 400


def test_label_correction_archive_and_restore(users):
    rita = login("rita")
    r = rita.patch("/api/documents/flood-risk", json={"category": "flood_risk", "tags": ["inspection", "england"]},
                   headers=XHR)
    assert r.status_code == 200
    d = r.get_json()
    assert d["label_source"] == "manual" and d["tags"] == ["inspection", "england"]
    hits = rita.get("/api/knowledge/search?q=flood warning&tag=england&category=flood_risk").get_json()["results"]
    assert hits and all(h["doc"] == "flood-risk" for h in hits)               # filter applied at once
    meta = json.loads(rita.get("/api/documents/flood-risk/versions/1/metadata").data)
    assert meta["tags"] == ["inspection", "england"] and meta["label_source"] == "manual"
    assert rita.patch("/api/documents/flood-risk", json={"tags": ["nope"]}, headers=XHR).status_code == 400
    assert rita.patch("/api/documents/flood-risk", json={"category": "nope"}, headers=XHR).status_code == 400
    assert rita.get("/api/knowledge/search?q=x flood&tag=nope").status_code == 400

    assert rita.post("/api/documents/flood-risk/archive", headers=XHR).status_code == 200
    hits = rita.get("/api/knowledge/search?q=flood warning area near the property").get_json()["results"]
    assert all(h["doc"] != "flood-risk" for h in hits)
    assert kb().get("flood-risk#1") is None
    assert rita.post("/api/documents/flood-risk/restore", headers=XHR).status_code == 200
    assert kb().get("flood-risk#1") is not None


def test_unchanged_chunks_reuse_their_embeddings(users):
    rita = login("rita")
    first = wait_ingested(rita, upload(rita, "reuse-a.md", PIPES_MD.replace(b"Frozen pipes", b"Burst pipes")).get_json()["doc_id"])
    assert first["versions"][0]["stats"]["new_embeddings"] == 2
    # Different bytes (extra blank lines), same title/headings/text -> same embedding inputs.
    second = wait_ingested(rita, upload(rita, "reuse-b.md", PIPES_MD.replace(b"Frozen pipes", b"Burst pipes") + b"\n\n\n").get_json()["doc_id"])
    stats = second["versions"][0]["stats"]
    assert (stats["new_embeddings"], stats["reused_embeddings"]) == (0, 2)


def test_upload_validation(users):
    rita = login("rita")
    assert rita.post("/api/documents", headers=XHR, content_type="multipart/form-data", data={}).status_code == 400
    r = upload(rita, "x.md", b"## a\ntext here", source_url="ftp://nope")
    assert r.status_code == 400 and "source_url" in r.get_json()["fields"]
    assert rita.get("/api/documents/nope").status_code == 404
    assert rita.get("/api/documents/gas-safety/versions/9/markdown").status_code == 404

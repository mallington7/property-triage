"""Agent loop end to end with the scripted mock model: normal flow and every failure path."""
import pytest

import db
import triage
from conftest import make_image
from schemas import SubmissionInput
from storage import LocalStorage

DESC = ("Two-bed terraced house, gas combi boiler. Black mould in the back bedroom corner "
        "and a crack above the kitchen door.")


@pytest.fixture(scope="module")
def storage(tmp_path_factory):
    return LocalStorage(str(tmp_path_factory.mktemp("uploads")))


def run(storage, description=DESC, postcode=None, photos=0):
    sid = db.new_id()
    img = make_image()
    rows = []
    for i in range(1, photos + 1):
        key = f"{sid}/{i}.jpg"
        storage.put(key, img, "image/jpeg")
        rows.append({"idx": i, "key": key, "content_type": "image/jpeg", "width": 800, "height": 600,
                     "bytes": len(img), "original_name": f"{i}.jpg"})
    db.create_submission(sid, SubmissionInput(address="1 Test St", postcode=postcode, description=description), rows)
    triage.run_triage(sid, None, storage)
    return db.get_submission(sid)


def tools_called(sub):
    return [t["tool"] for t in sub["trace"] if t["kind"] == "tool"]


def test_normal_flow_uses_every_tool_and_cites(storage):
    sub = run(storage, postcode="LS6 1AA", photos=2)
    assert sub["status"] == db.STATUS_NEEDS_REVIEW
    called = tools_called(sub)
    assert called.count("analyze_photo") == 2
    for t in ("check_flood_risk", "estimate_repair_cost", "search_knowledge_base", "submit_triage"):
        assert t in called
    r = sub["result"]
    assert r["citations"] and all(d["citation_ids"] for d in r["defects"])
    assert all(d["estimated_cost"] for d in r["defects"] if d["severity"] != "low")
    assert any("flood warning area" in x for x in sub["review_reasons"])
    assert sub["prompt_version"] == __import__("prompts").PROMPT_VERSION


def test_clean_property_is_ready(storage):
    sub = run(storage, description="One-bed flat built 2015, electric heating, double glazing, recently redecorated, "
                                   "no known defects, all certificates available.", postcode="BD13 3SD", photos=1)
    assert sub["status"] == db.STATUS_READY, sub["review_reasons"]


@pytest.mark.parametrize("tag,status,needle", [
    ("invalid", "needs_review", "failed validation 1 time"),
    ("skip-photos", "needs_review", "were never analysed"),
    ("fake-cost", "needs_review", "did not come from the cost tool"),
    ("not-property", "needs_review", "do not appear to show a property"),
    ("photo-error", "needs_review", "Tool failed - analyze_photo"),
    ("fake-citation", "needs_review", "was not returned by a knowledge-base search"),
    ("bad-quote", "needs_review", "does not appear in that source"),
    ("no-search", "needs_review", "knowledge base was not consulted"),
    ("no-finish", "needs_review", "knowledge base was not consulted"),
    ("model-error", "failed", None),
])
def test_failure_paths(storage, tag, status, needle):
    sub = run(storage, description=f"{DESC} [test:{tag}]", photos=2)
    assert sub["status"] == status
    if needle:
        assert any(needle in x for x in sub["review_reasons"]), sub["review_reasons"]
    else:
        assert "throttled" in sub["error"] and sub["trace"][-1]["kind"] == "error"


def test_step_limit_forces_submit(storage):
    sub = run(storage, description=f"{DESC} [test:no-finish]")
    models = [t for t in sub["trace"] if t["kind"] == "model"]
    assert len(models) == triage.MAX_STEPS and models[-1]["forced_submit"]


@pytest.mark.parametrize("postcode,needle", [
    ("EH1 1YZ", "outside Environment Agency coverage"),
    ("ZZ1 1ZZ", "was not found"),
])
def test_flood_edge_cases(storage, postcode, needle):
    sub = run(storage, postcode=postcode)
    assert any(needle in x for x in sub["review_reasons"]), sub["review_reasons"]


def test_prompt_version_selectable(storage):
    sid = db.new_id()
    db.create_submission(sid, SubmissionInput(address="1 Test St", description=DESC), [])
    triage.run_triage(sid, None, storage, prompt_version="v2")
    assert db.get_submission(sid)["prompt_version"] == "v2"
    with pytest.raises(ValueError):
        triage.run_triage(sid, None, storage, prompt_version="v99")


def test_request_includes_todays_date():
    from datetime import date
    from prompts import user_prompt
    assert f"Today's date: {date.today().isoformat()}" in user_prompt("1 A St", None, "d" * 40, 0)


def test_uncited_answer_is_sent_back_once(storage):
    # Real case (Swindon, Nov 2026): good passages retrieved, final answer cited none.
    sub = run(storage, description=f"{DESC} [test:no-cite]", photos=1)
    nudges = [t for t in sub["trace"] if t["kind"] == "tool" and t["tool"] == "submit_triage"
              and t["status"] == "error" and "none were cited" in t["output"]]
    assert len(nudges) == 1
    r = sub["result"]
    assert r["citations"] and all(d["citation_ids"] for d in r["defects"])
    assert not any("No knowledge-base source supports" in x for x in sub["review_reasons"])


def test_no_nudge_when_nothing_relevant_was_retrieved(storage):
    sub = run(storage, description=f"{DESC} [test:no-search]")
    assert not any(t["kind"] == "tool" and t["tool"] == "submit_triage" and t["status"] == "error"
                   for t in sub["trace"])

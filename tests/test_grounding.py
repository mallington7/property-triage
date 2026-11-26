"""Output checks: grounding against tool results, citation verification, review rules."""
import copy
from types import SimpleNamespace

import pytest

from schemas import TriageResult
from triage import Facts, _check_citations, _quote_found, _unstringify, ground_check, review_reasons

PASSAGE = {"source_id": "damp-and-mould#2", "title": "Damp and mould", "publisher": "UKHSA", "score": 0.5,
           "text": "Condensation is the most common cause of damp in homes. It happens when warm, moist air meets a cold surface."}

BASE = {
    "summary": "s", "overall_condition": "fair", "confidence": 0.8, "photos_relevant": True,
    "recommended_action": "a",
    "property": {"property_type": "terraced", "features": []},
    "defects": [{"category": "damp_mould", "title": "Mould", "description": "d", "severity": "medium",
                 "source": "description", "evidence": "e", "photo_indexes": [], "confidence": 0.8,
                 "citation_ids": ["damp-and-mould#2"]}],
    "risks": [], "missing_info": [],
    "citations": [{"source_id": "damp-and-mould#2", "title": "x",
                   "excerpt": "Condensation is the most common cause of damp in homes.", "supports": "s"}],
}


def result(**changes):
    data = copy.deepcopy(BASE)
    data.update(changes)
    return TriageResult.model_validate(data)


def ctx(photos=(), analysed=()):
    kb = SimpleNamespace(get=lambda i: {"source_url": "https://example.gov.uk"} if i == PASSAGE["source_id"] else None)
    return SimpleNamespace(analysed_photos=set(analysed), kb=kb), {"photos": [{"idx": i} for i in photos]}


def facts(retrieved=True, searches=1):
    f = Facts()
    f.searches = searches
    if retrieved:
        f.retrieved[PASSAGE["source_id"]] = PASSAGE
    return f


# ---- quote matching ------------------------------------------------------
@pytest.mark.parametrize("quote,ok", [
    ("Condensation is the most common cause of damp in homes.", True),
    ("“It happens when warm, moist air meets a cold surface”", True),       # curly quotes ignored
    ("condensation is the MOST common cause   of damp in homes", True),            # case/whitespace
    ("Condensation is the most common cause ... meets a cold surface", True),       # ellipsis
    ("Condensation is the only cause of damp in homes.", False),                   # altered
    ("damp", False),                                                                # too short to verify
])
def test_quote_found(quote, ok):
    assert _quote_found(quote, PASSAGE["text"]) is ok


# ---- citations -----------------------------------------------------------
def test_valid_citation_kept_and_enriched():
    r = result()
    c, _ = ctx()
    reasons = _check_citations(r, c, facts())
    assert reasons == []
    assert r.citations[0].title == "Damp and mould" and r.citations[0].source_url == "https://example.gov.uk"


def test_citation_not_retrieved_removed():
    r = result()
    c, _ = ctx()
    reasons = _check_citations(r, c, facts(retrieved=False))
    assert r.citations == [] and r.defects[0].citation_ids == []
    assert any("not returned by a knowledge-base search" in x for x in reasons)
    assert any("No knowledge-base source supports: Mould" in x for x in reasons)


def test_altered_quote_removed():
    data = copy.deepcopy(BASE)
    data["citations"][0]["excerpt"] = "Condensation is never a cause of damp in homes."
    r = TriageResult.model_validate(data)
    c, _ = ctx()
    reasons = _check_citations(r, c, facts())
    assert r.citations == [] and any("does not appear in that source" in x for x in reasons)


def test_no_search_flagged():
    r = result(citations=[], defects=[])
    c, _ = ctx()
    assert "The knowledge base was not consulted." in _check_citations(r, c, facts(retrieved=False, searches=0))


# ---- grounding against tools ---------------------------------------------
def test_invented_cost_removed():
    data = copy.deepcopy(BASE)
    data["defects"][0]["estimated_cost"] = {"low": 1, "high": 2}
    r = TriageResult.model_validate(data)
    c, sub = ctx()
    reasons = ground_check(r, sub, c, facts())
    assert r.defects[0].estimated_cost is None and any("did not come from the cost tool" in x for x in reasons)


def test_wrong_cost_corrected_to_tool_value():
    data = copy.deepcopy(BASE)
    data["defects"][0]["estimated_cost"] = {"low": 1, "high": 2}
    r = TriageResult.model_validate(data)
    c, sub = ctx()
    f = facts()
    f.costs[("damp_mould", "medium")] = (600, 2500)
    reasons = ground_check(r, sub, c, f)
    assert (r.defects[0].estimated_cost.low, r.defects[0].estimated_cost.high) == (600, 2500)
    assert any("was corrected" in x for x in reasons)


def test_photo_evidence_must_come_from_analysed_photo():
    data = copy.deepcopy(BASE)
    data["defects"][0].update(source="photo", photo_indexes=[1, 7])
    r = TriageResult.model_validate(data)
    c, sub = ctx(photos=[1], analysed=[])
    reasons = ground_check(r, sub, c, facts())
    assert r.defects[0].photo_indexes == [1]                       # photo 7 does not exist
    assert any("do not exist" in x for x in reasons)
    assert any("never analysed" in x for x in reasons)
    assert any("claims photo evidence" in x for x in reasons)


def test_vision_says_not_a_property_overrides_agent():
    r = result()
    c, sub = ctx(photos=[1], analysed=[1])
    f = facts()
    f.photos[1] = {"shows_property": False, "image_quality": "good"}
    reasons = ground_check(r, sub, c, f)
    assert r.photos_relevant is False and any("do not appear to show a property" in x for x in reasons)


def test_flood_finding_must_be_reported_as_risk():
    r = result()
    c, sub = ctx()
    f = facts()
    f.flood = {"level": "in_or_near_warning_area", "coverage": "england"}
    reasons = ground_check(r, sub, c, f)
    assert any("flood warning area" in x for x in reasons)
    assert any("missing from the reported risks" in x for x in reasons)


def test_tool_errors_listed():
    r = result()
    c, sub = ctx()
    f = facts()
    f.tool_errors.append("check_flood_risk: unreachable")
    assert any("Tool failed - check_flood_risk" in x for x in ground_check(r, sub, c, f))


# ---- review rules --------------------------------------------------------
def test_confident_clean_result_has_no_reasons():
    assert review_reasons(result(), photo_count=2) == []


@pytest.mark.parametrize("changes,needle", [
    ({"confidence": 0.4}, "Low overall confidence"),
    ({"overall_condition": "unknown"}, "could not be determined"),
    ({"photos_relevant": False}, "do not appear to show the property"),
    ({"missing_info": [{"item": f"i{n}", "why_it_matters": "w"} for n in range(3)]}, "Key information missing"),
])
def test_review_rules(changes, needle):
    assert any(needle in x for x in review_reasons(result(**changes), photo_count=2))


def test_high_severity_and_uncertain_defects_flagged():
    data = copy.deepcopy(BASE)
    data["defects"].append({**data["defects"][0], "title": "Gas smell", "severity": "high"})
    data["defects"].append({**data["defects"][0], "title": "Maybe crack", "confidence": 0.3})
    reasons = review_reasons(TriageResult.model_validate(data), photo_count=2)
    assert "High-severity defect: Gas smell." in reasons
    assert any("Uncertain finding: Maybe crack" in x for x in reasons)


def test_no_photos_flagged():
    assert any("No photos supplied" in x for x in review_reasons(result(), photo_count=0))


# ---- model output repair ---------------------------------------------------
def test_stringified_lists_are_decoded():
    payload, fixed = _unstringify({"summary": "s", "defects": '[{"title": "x"}]', "risks": "[]"})
    assert payload["defects"] == [{"title": "x"}] and payload["risks"] == [] and set(fixed) == {"defects", "risks"}


def test_plain_strings_left_alone():
    payload, fixed = _unstringify({"summary": "[draft] fine", "recommended_action": "Book a survey"})
    assert payload["summary"] == "[draft] fine" and fixed == []


def test_answer_swallowed_into_a_string_is_recovered():
    # Real Haiku output: the defects string carries the rest of the answer and the closing brace.
    raw = {"summary": "s", "confidence": 0.7,
           "defects": '[{"title": "Mould"}], "risks": [], "recommended_action": "Survey", "citations": []}\n'}
    payload, fixed = _unstringify(raw)
    assert payload["defects"] == [{"title": "Mould"}]
    assert payload["recommended_action"] == "Survey" and payload["risks"] == [] and fixed == ["defects"]
    assert payload["summary"] == "s"          # explicit top-level keys are kept


def test_answer_swallowed_without_closing_brace_is_recovered():
    # Second shape seen in evaluation: same as above but the final "}" is missing.
    raw = {"confidence": 0.5,
           "defects": '[\n {"title": "Knotweed"}\n],\n "summary": "s", "recommended_action": "Get a survey"'}
    payload, fixed = _unstringify(raw)
    assert payload["defects"] == [{"title": "Knotweed"}]
    assert payload["summary"] == "s" and payload["recommended_action"] == "Get a survey"


def test_swallowed_values_beat_empty_top_level_ones():
    # A top-level empty list must not hide the citations recovered from the swallowed string.
    raw = {"summary": "s", "citations": [],
           "defects": '[{"title": "Crack"}], "citations": [{"source_id": "cracks-and-movement#2"}]}'}
    payload, _ = _unstringify(raw)
    assert payload["citations"] == [{"source_id": "cracks-and-movement#2"}]

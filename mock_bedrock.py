"""A scripted stand-in for the Bedrock runtime client (TRIAGE_MODE=mock).

It answers `converse` calls the way the agent and photo models would, so the real agent loop, real
tools (flood API, cost table) and real validation/grounding checks run without AWS.

Tags in the description trigger failure paths, for demos and tests:
  [test:invalid]       first submit_triage is schema-invalid (exercises the validation retry)
  [test:skip-photos]   tries to submit before analysing photos (exercises the photo guard)
  [test:fake-cost]     invents a repair cost instead of calling the cost tool
  [test:not-property]  photo 1 does not show a property
  [test:photo-error]   the photo model is throttled (tool failure, agent carries on)
  [test:model-error]   the main model is throttled (whole triage fails -> Retry)
  [test:no-finish]     never submits (exercises the step limit / forced final turn)
  [test:fake-citation] cites a source_id that was never retrieved
  [test:bad-quote]     alters a quote so it no longer matches the source
  [test:no-search]     never searches the knowledge base
  [test:no-cite]       first submit has no citations although passages were retrieved (citation nudge)
"""
import itertools
import json
import re

from botocore.exceptions import ClientError

_ids = itertools.count(1)


def _throttle():
    return ClientError({"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded (mock)"}}, "Converse")


def _response(content, usage_basis):
    tokens = max(50, len(json.dumps(usage_basis, default=str)) // 4)
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": "tool_use", "usage": {"inputTokens": tokens, "outputTokens": 120}}


def _use(name, payload):
    return {"toolUse": {"toolUseId": f"mock-{next(_ids)}", "name": name, "input": payload}}


class MockBedrock:
    def __init__(self, submission):
        self.sub = submission
        self.desc = submission["description"].lower()
        self.tags = set(re.findall(r"\[test:([a-z-]+)\]", self.desc))

    # ------------------------------------------------------------------
    def converse(self, **kw):
        tool_choice = kw.get("toolConfig", {}).get("toolChoice", {})
        if tool_choice.get("tool", {}).get("name") == "report_photo":
            return self._photo(kw)
        if "model-error" in self.tags:
            raise _throttle()
        return self._agent(kw["messages"], forced=tool_choice.get("tool", {}).get("name") == "submit_triage")

    # ------------------------------------------------------------------
    def _photo(self, kw):
        if "photo-error" in self.tags:
            raise _throttle()
        text = kw["messages"][0]["content"][0]["text"]
        n = int(re.search(r"Photo (\d+)", text).group(1))
        defects = []
        if n == 1 and "not-property" in self.tags:
            report = {"shows_property": False, "area": "unknown", "image_quality": "good",
                      "observations": ["[MOCK] Image shows a cat, not a building."], "defects": []}
        else:
            if n % 2 == 0 and re.search(r"mou?ld|damp|condensation", self.desc):
                defects.append({"category": "damp_mould", "title": "Dark staining consistent with mould",
                                "severity": "medium", "confidence": 0.7,
                                "evidence": f"[MOCK] Dark patches in the upper corner of the wall in photo {n}."})
            report = {"shows_property": True, "area": "front exterior" if n == 1 else "interior wall",
                      "image_quality": "good", "observations": [f"[MOCK] Observation for photo {n}."],
                      "defects": defects}
        return _response([_use("report_photo", report)], text)

    # ------------------------------------------------------------------
    def _results(self, messages):
        """(tool name, input, status, output) for every tool result so far."""
        calls = {}
        for m in messages:
            for b in m["content"]:
                if "toolUse" in b:
                    calls[b["toolUse"]["toolUseId"]] = b["toolUse"]
        out = []
        for m in messages:
            for b in m["content"]:
                if "toolResult" in b:
                    r = b["toolResult"]
                    call = calls[r["toolUseId"]]
                    payload = r["content"][0].get("json", r["content"][0].get("text"))
                    out.append((call["name"], call["input"], r["status"], payload))
        return out

    def _agent(self, messages, forced):
        results = self._results(messages)
        photos = [p["idx"] for p in self.sub["photos"]]
        first_turn = len(messages) == 1

        if "no-finish" in self.tags and not forced:
            return _response([{"text": "[MOCK] Thinking about it some more."},
                              _use("estimate_repair_cost", {"category": "other", "severity": "low"})], messages)

        if first_turn and "skip-photos" not in self.tags:
            calls = [_use("analyze_photo", {"photo_number": n}) for n in photos]
            if self.sub.get("postcode"):
                calls.append(_use("check_flood_risk", {"postcode": self.sub["postcode"]}))
            if calls:
                return _response([{"text": "[MOCK] Gathering evidence: photos and flood risk."}] + calls, messages)

        defects = self._defects(results)
        costed = {(i["category"], i["severity"]) for name, i, s, _ in results if name == "estimate_repair_cost"}
        need = sorted({(d["category"], d["severity"]) for d in defects if d["severity"] != "low"} - costed)
        if "fake-cost" in self.tags:
            need = []
        searched = {i["query"] for name, i, s, _ in results if name == "search_knowledge_base"}
        queries = [q for q in self._queries(defects, results) if q not in searched]
        if "no-search" in self.tags:
            queries = []
        if (need or queries) and not forced:
            return _response([{"text": "[MOCK] Estimating repair costs and checking the knowledge base."}] +
                             [_use("estimate_repair_cost", {"category": c, "severity": s}) for c, s in need] +
                             [_use("search_knowledge_base", {"query": q, "top_k": 3}) for q in queries], messages)

        prior_submits = sum(1 for name, *_ in results if name == "submit_triage")
        if "invalid" in self.tags and prior_submits == 0:
            return _response([_use("submit_triage", {"summary": "[MOCK] incomplete answer"})], messages)
        final = self._final(results, defects)
        if "no-cite" in self.tags and prior_submits == 0:
            final["citations"] = []
            for item in final["defects"] + final["risks"]:
                item["citation_ids"] = []
        return _response([{"text": "[MOCK] Submitting triage."}, _use("submit_triage", final)], messages)

    QUERIES = {"damp_mould": "black mould and damp on a bedroom wall", "structural": "hairline crack above a door",
               "electrics": "unsafe electrics", "heating": "faulty boiler"}

    def _queries(self, defects, results):
        qs = [self.QUERIES[c] for c in dict.fromkeys(d["category"] for d in defects) if c in self.QUERIES]
        if "gas" in self.desc:
            qs.append("gas safety certificate for a gas boiler")
        qs.append("EPC rating minimum standard for letting")
        flood = next((o for name, _, s, o in results if name == "check_flood_risk" and s == "success"), None)
        if isinstance(flood, dict) and flood.get("level") not in (None, "no_designated_area_nearby"):
            qs.append("property near a flood warning area")
        return qs

    # ------------------------------------------------------------------
    def _defects(self, results):
        defects = []
        if re.search(r"mou?ld|damp|condensation", self.desc):
            defects.append({"category": "damp_mould", "title": "Damp / mould reported", "severity": "high",
                            "description": "The description reports damp or mould.", "source": "description",
                            "evidence": "Description mentions damp/mould.", "photo_indexes": [], "confidence": 0.8})
        if "crack" in self.desc:
            defects.append({"category": "structural", "title": "Cracking reported", "severity": "medium",
                            "description": "Cracks are mentioned; cause unknown.", "source": "description",
                            "evidence": "Description mentions cracks.", "photo_indexes": [], "confidence": 0.45})
        for name, _, status, out in results:
            if name == "analyze_photo" and status == "success":
                for d in out["defects"]:
                    defects.append({**d, "description": d["evidence"], "source": "photo",
                                    "photo_indexes": [out["photo_number"]]})
        return defects

    def _final(self, results, defects):
        costs = {(i["category"], i["severity"]): o for name, i, s, o in results
                 if name == "estimate_repair_cost" and s == "success"}
        for d in defects:
            c = costs.get((d["category"], d["severity"]))
            if c:
                d["estimated_cost"] = {"low": c["low"], "high": c["high"], "currency": "GBP"}
            elif "fake-cost" in self.tags:
                d["estimated_cost"] = {"low": 99, "high": 199, "currency": "GBP"}

        risks, missing = [], [
            {"item": "EPC rating", "why_it_matters": "Required before letting (minimum E)."},
            {"item": "Gas safety certificate", "why_it_matters": "Legal requirement for lets with gas appliances."}]
        flood = next((o for name, _, s, o in results if name == "check_flood_risk"), None)
        if isinstance(flood, dict):
            if flood.get("level") not in (None, "no_designated_area_nearby"):
                risks.append({"title": "Flood exposure", "severity": "medium", "source": "external",
                              "detail": f"Environment Agency: {flood['level'].replace('_', ' ')}."})
                risks[-1]["citation_ids"] = []
            if flood.get("coverage") == "not_covered":
                missing.append({"item": "Flood risk", "why_it_matters": "Not covered by EA data for this country."})
        elif self.sub.get("postcode"):
            missing.append({"item": "Flood risk", "why_it_matters": "Flood check failed."})

        # Citations: the top passage of each search, quoting its first sentence verbatim.
        citations, by_query = [], {}
        for name, i, s, o in results:
            if name == "search_knowledge_base" and s == "success" and o["results"]:
                top = o["results"][0]
                quote = re.split(r"(?<=[.])\s", top["text"])[0]
                if "bad-quote" in self.tags and not citations:
                    quote = quote.replace(" ", " definitely ", 1)
                citations.append({"source_id": top["source_id"], "title": top["title"], "excerpt": quote,
                                  "supports": f"Guidance on: {i['query']}"})
                by_query[i["query"]] = top["source_id"]
        if "fake-citation" in self.tags:
            citations.append({"source_id": "made-up-doc#9", "title": "Invented", "excerpt": "This was never retrieved.",
                              "supports": "Nothing"})
        for d in defects:
            sid = by_query.get(self.QUERIES.get(d["category"], ""))
            d["citation_ids"] = [sid] if sid else []
            if "fake-citation" in self.tags and d["severity"] == "high":
                d["citation_ids"].append("made-up-doc#9")
        flood_sid = by_query.get("property near a flood warning area")
        for r in risks:
            if r["source"] == "external" and flood_sid:
                r["citation_ids"] = [flood_sid]

        not_property = any(name == "analyze_photo" and s == "success" and not o["shows_property"]
                           for name, _, s, o in results)
        bedrooms = re.search(r"(\d+)\s*-?\s*bed", self.desc)
        return {
            "summary": f"[MOCK] Triage for {self.sub['address']}: {len(defects)} defect(s) found from the "
                       f"description and {len(self.sub['photos'])} photo(s). Canned answer (TRIAGE_MODE=mock).",
            "overall_condition": "poor" if any(d["severity"] == "high" for d in defects) else "fair" if defects else "good",
            "property": {"property_type": "flat" if "flat" in self.desc else "unknown",
                         "bedrooms": int(bedrooms.group(1)) if bedrooms else None, "bathrooms": None,
                         "year_built": None, "heating": None, "epc_rating": None, "features": []},
            "defects": defects,
            "risks": risks,
            "missing_info": missing,
            "citations": citations,
            "recommended_action": "Arrange a survey for the reported defects." if defects else "Proceed to listing checks.",
            "photos_relevant": not not_property,
            "confidence": 0.55 if len(self.desc) < 80 else 0.8,
        }


class MockChatBedrock:
    """Scripted chat model (TRIAGE_MODE=mock): search the knowledge base with the question, then answer
    quoting the best passage. Tags in the question trigger failure paths:
      [test:chat-error]     the model is throttled (reply fails, the user sees why)
      [test:fake-citation]  cites a source_id that no search returned (citation removed + note)
      [test:bad-quote]      alters the quote (citation removed + note)
      [test:no-search]      answers without searching (note)
    "Remember that ..." saves the rest with remember_preference. A call without tools is a request to
    summarise older turns (context.py): the reply lists the first words of each user question.
    """

    def converse(self, **kw):
        messages = kw["messages"]
        if "toolConfig" not in kw:      # summary of older turns
            text = messages[-1]["content"][0]["text"]
            if "[test:summary-error]" in text:
                raise _throttle()
            asked = [q.strip()[:60] for q in re.findall(r"<user>\n(.*?)\n</user>", text, re.S)]
            prev = re.search(r"<previous_summary>\n(.*?)\n</previous_summary>", text, re.S)
            body = (prev.group(1) + " " if prev else "") + "; ".join(f"asked: {q}" for q in asked)
            return {"output": {"message": {"role": "assistant", "content": [{"text": f"[MOCK summary] {body}"}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": len(text) // 4, "outputTokens": 40}}
        question = next(b["text"] for m in reversed(messages) if m["role"] == "user"
                        for b in m["content"] if "text" in b)
        tags = set(re.findall(r"\[test:([a-z-]+)\]", question.lower()))
        if "chat-error" in tags:
            raise _throttle()
        results = MockBedrock._results(self, messages)
        forced = kw["toolConfig"]["toolChoice"].get("tool", {}).get("name") == "answer"
        remember = re.match(r"\s*remember(?: that)?\s+(.+)", question, re.I | re.S)
        if remember:
            saved = next((o for name, _, status, o in results if name == "remember_preference"), None)
            if saved is None and not forced:
                return _response([_use("remember_preference", {"text": remember.group(1).strip()[:200]})], messages)
            ok = isinstance(saved, dict) and saved.get("saved") is not None
            return _response([_use("answer", {"answer": "[MOCK] Noted, I will remember that." if ok else
                                              f"[MOCK] I could not save that: {saved}", "citations": []})], messages)
        if not results and not forced and "no-search" not in tags:
            query = re.sub(r"\[test:[a-z-]+\]", "", question).strip()[:200] or "property"
            return _response([_use("search_knowledge_base", {"query": query, "top_k": 3})], messages)
        hits = [h for name, _, status, out in results if name == "search_knowledge_base" and status == "success"
                for h in (out or {}).get("results", [])]
        if not hits:
            return _response([_use("answer", {"answer": "[MOCK] I could not find anything relevant in the "
                                                         "knowledge base for that question.", "citations": []})],
                             messages)
        best = hits[0]
        excerpt = re.split(r"(?<=[.!?])\s", best["text"].strip())[0][:400]
        source_id = best["source_id"]
        if "fake-citation" in tags:
            source_id = "made-up-source-1"
        if "bad-quote" in tags:
            excerpt = "This sentence is not in the source at all, it was invented."
        answer = f"[MOCK] According to {best['title']}: {excerpt} [{source_id}]"
        return _response([_use("answer", {"answer": answer,
                                          "citations": [{"source_id": source_id, "excerpt": excerpt}]})], messages)

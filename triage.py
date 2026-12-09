"""Run a triage for one submission: an agent loop over Bedrock Converse with tool use.

    user prompt (no images) ââº model ââº tool calls ââº run tools (in parallel) ââº tool results ââº model ââº ...
                                                                                          ââº submit_triage ââº validate ââº ground checks

- The model must call a tool every turn (toolChoice=any) and ends by calling submit_triage.
- submit_triage input is validated with Pydantic; errors go back to the model as a tool error.
- If it tries to submit before analysing every photo, it is told to analyse them first (once).
- After MAX_STEPS-1 turns the final turn forces submit_triage.
- Every step is recorded in a trace that the UI shows to the reviewer.
- After the loop, grounding checks compare the answer with what the tools actually returned and
  either fix it (e.g. a made-up cost) or route it to human review.

TRIAGE_MODE=mock swaps Bedrock for mock_bedrock.MockBedrock: the loop, tools (flood API, costs)
and checks still run for real; only the model's answers are scripted.
"""
import contextlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

from botocore.exceptions import ClientError, NoCredentialsError
from pydantic import ValidationError

import db
from prompts import PROMPT_VERSION, PROMPTS, user_prompt
from schemas import Severity, TriageResult
import observability as obs
from tools import TOOL_SPECS, ToolContext, ToolError, run_tool
from kb import get_kb

log = logging.getLogger("triage")

# Default: Claude Haiku 4.5 - cheapest current Claude; evaluation showed it handles this task (EVALUATION.md).
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-haiku-4-5-20251001-v1:0")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.2"))
MOCK = os.environ.get("TRIAGE_MODE", "").lower() == "mock"
MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "8"))
MAX_VALIDATION_RETRIES = 2
# Prompt caching: a cache point after the latest message lets each agent turn re-read the conversation so far
# from cache (~10% of the input price) instead of paying for it again. Ignored below the model's minimum size.
PROMPT_CACHE = os.environ.get("PROMPT_CACHE", "on").lower() not in ("0", "off", "false")

# Thresholds for routing a result to a human. Tuned in the evaluation phase.
MIN_CONFIDENCE = 0.6
MIN_FINDING_CONFIDENCE = 0.5
MAX_MISSING_ITEMS = 3
FLOOD_REVIEW_LEVELS = {"elevated_now": "Active flood warning within 3 km.",
                       "in_or_near_warning_area": "Within 1 km of an Environment Agency flood warning area."}

FRIENDLY_AWS_ERRORS = {
    "ThrottlingException": "The AI service is busy (throttled). Retry in a minute.",
    "AccessDeniedException": "The server is not allowed to call the model (check IAM role / model access).",
    "ModelTimeoutException": "The model took too long to respond. Retry.",
    "ServiceUnavailableException": "The AI service is temporarily unavailable. Retry shortly.",
}


class TriageError(Exception):
    """A failure that is shown to the user as-is."""


def _aws_message(exc: ClientError):
    err = exc.response.get("Error", {})
    code = err.get("Code", "ClientError")
    if code == "ValidationException":
        return f"The AI service rejected the request: {err.get('Message', '')}"
    return FRIENDLY_AWS_ERRORS.get(code, f"{code}: {err.get('Message', '')}")


# --------------------------------------------------------------------------
# Trace
# --------------------------------------------------------------------------
def _short(value, limit=4000):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "â¦ (truncated)"


class Trace:
    def __init__(self):
        self.items = []
        self.started = time.monotonic()

    def add(self, **item):
        item["t_ms"] = int((time.monotonic() - self.started) * 1000)
        self.items.append(item)


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------
class Facts:
    """What the tools actually returned - used to ground-check the final answer."""

    def __init__(self):
        self.photos = {}        # photo_number -> analysis dict
        self.flood = None       # check_flood_risk output
        self.costs = {}         # (category, severity) -> (low, high)
        self.tool_errors = []   # "tool: message"
        self.retrieved = {}     # source_id -> chunk returned by search_knowledge_base (above threshold)
        self.searches = 0
        self.remembered = 0     # remember_preference calls (chat)

    def record(self, name, args, output):
        if name == "remember_preference":
            self.remembered += 1
        elif name == "analyze_photo":
            self.photos[output["photo_number"]] = output
        elif name == "check_flood_risk":
            self.flood = output
        elif name == "estimate_repair_cost":
            self.costs[(output["category"], output["severity"])] = (output["low"], output["high"])
        elif name == "search_knowledge_base":
            self.searches += 1
            for r in output["results"]:
                self.retrieved[r["source_id"]] = r


def _execute(ctx, facts, trace, step, use):
    """Run one tool call (often on a worker thread): its span joins the request's trace."""
    with obs.use(ctx.tracer) if ctx.tracer else contextlib.nullcontext(), \
            obs.span("tool", use["name"], step=step) as sp:
        return _execute_traced(ctx, facts, trace, step, use, sp)


def _execute_traced(ctx, facts, trace, step, use, sp):
    name, args = use["name"], use.get("input") or {}
    t0 = time.monotonic()
    try:
        output = run_tool(ctx, name, args)
        facts.record(name, args, output)
        status, content = "ok", [{"json": output}]
    except ToolError as exc:
        output, status, content = str(exc), "error", [{"text": str(exc)}]
    except ClientError as exc:  # e.g. photo model throttled: the agent carries on without it
        output, status, content = _aws_message(exc), "error", [{"text": _aws_message(exc)}]
    except Exception:  # noqa: BLE001
        log.exception("Tool %s crashed", name)
        output, status, content = "Internal tool error.", "error", [{"text": "Internal tool error."}]
    sp.set(input=_short(args, 1000))
    if status == "error":
        sp.error(output)
        facts.tool_errors.append(f"{name}: {output}")
    trace.add(step=step, kind="tool", tool=name, input=args, status=status, output=_short(output),
              ms=int((time.monotonic() - t0) * 1000))
    return {"toolResult": {"toolUseId": use["toolUseId"], "status": "success" if status == "ok" else "error",
                           "content": content}}


def _run_agent(sub, ctx, facts, trace, system_prompt):
    bedrock = ctx.bedrock
    photo_numbers = {p["idx"] for p in sub["photos"]}
    messages = [{"role": "user", "content": [{"text": user_prompt(
        sub["address"], sub["postcode"], sub["description"], len(photo_numbers))}]}]
    validation_failures = 0
    nagged_about_photos = False
    nagged_about_citations = False
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")
    try:
        for step in range(1, MAX_STEPS + 1):
            final_turn = step == MAX_STEPS
            choice = {"tool": {"name": "submit_triage"}} if final_turn else {"any": {}}
            t0 = time.monotonic()
            with obs.span("model_call", "triage agent", step=step, model=MODEL_ID,
                          prompt_version=ctx.prompt_version, forced_submit=final_turn) as sp:
                resp = bedrock.converse(
                    modelId=MODEL_ID,
                    system=[{"text": system_prompt}],
                    messages=_with_cache_point(messages) if PROMPT_CACHE else messages,
                    toolConfig={"tools": TOOL_SPECS, "toolChoice": choice},
                    inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": TEMPERATURE},
                )
                record_usage(sp, MODEL_ID, resp)
            ctx.add_usage(resp.get("usage"))
            message = resp["output"]["message"]
            text = " ".join(b["text"] for b in message["content"] if b.get("text")).strip()
            uses = [b["toolUse"] for b in message["content"] if "toolUse" in b]
            trace.add(step=step, kind="model", text=_short(text, 1500) if text else None,
                      calls=[u["name"] for u in uses], forced_submit=final_turn,
                      ms=int((time.monotonic() - t0) * 1000), usage=resp.get("usage"))
            if resp.get("stopReason") == "max_tokens":
                raise TriageError("The model ran out of output space before finishing. Retry, or shorten the description.")
            if not uses:
                raise TriageError("The model stopped without submitting a triage.")
            messages.append(message)

            submits = [u for u in uses if u["name"] == "submit_triage"]
            others = [u for u in uses if u["name"] != "submit_triage"]
            results = list(pool.map(lambda u: _execute(ctx, facts, trace, step, u), others))
            submit = submits[0] if submits else None
            results += [_error_result(u, "Only one submit_triage call per turn.") for u in submits[1:]]

            if submit:
                missing = sorted(photo_numbers - ctx.analysed_photos)
                payload, repaired = _unstringify(submit.get("input") or {})
                if repaired:
                    trace.add(step=step, kind="note", text=f"Repaired fields sent as JSON strings: {', '.join(repaired)}")
                try:
                    result = TriageResult.model_validate(payload)
                except ValidationError as exc:
                    validation_failures += 1
                    details = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5])
                    trace.add(step=step, kind="tool", tool="submit_triage", input="(final answer)", status="error",
                              output=f"Schema validation failed ({exc.error_count()} error(s)): {details}", ms=0)
                    log.warning("submit_triage validation failed: %s", details)
                    if validation_failures > MAX_VALIDATION_RETRIES or final_turn:
                        raise TriageError(f"The model's triage failed validation {validation_failures} times.") from exc
                    results.append(_error_result(submit, f"Validation failed, fix and call submit_triage again:\n{exc}"))
                else:
                    uncited = _uncited_sources(result, facts)
                    if missing and not nagged_about_photos and not final_turn:
                        nagged_about_photos = True
                        msg = f"Not accepted yet: analyse photo(s) {missing} with analyze_photo first, then submit again."
                        trace.add(step=step, kind="tool", tool="submit_triage", input="(final answer)", status="error",
                                  output=msg, ms=0)
                        results.append(_error_result(submit, msg))
                    elif uncited and not nagged_about_citations and not final_turn:
                        # Seen on a real case: good passages retrieved, answer cited none. Ask once.
                        nagged_about_citations = True
                        msg = ("Not accepted yet: your knowledge-base searches returned relevant passages, but the "
                               "answer has no citations. For each finding a passage supports, add a citation "
                               "(source_id + an exact quote from it) and list it in that finding's citation_ids. "
                               "Do not cite a passage that does not support the finding. Then submit again.\n"
                               "Retrieved passages:\n" + "\n".join(uncited))
                        trace.add(step=step, kind="tool", tool="submit_triage", input="(final answer)", status="error",
                                  output="Not accepted yet: relevant passages were retrieved but none were cited.", ms=0)
                        results.append(_error_result(submit, msg))
                    else:
                        trace.add(step=step, kind="tool", tool="submit_triage", input="(final answer)", status="ok",
                                  output="Accepted.", ms=0)
                        return result, validation_failures
            messages.append({"role": "user", "content": results})
    finally:
        pool.shutdown(wait=False)
    raise TriageError(f"The agent did not finish within {MAX_STEPS} steps.")


def record_usage(sp, model_id, resp):
    """Tokens, cost and stop reason of one Converse response, on its model_call span."""
    u = resp.get("usage") or {}
    if MOCK:                      # scripted model: no real cost
        model_id = "mock"
        sp.set(model="mock")
    sp.set(input_tokens=u.get("inputTokens"), output_tokens=u.get("outputTokens"),
           cache_read_tokens=u.get("cacheReadInputTokens"), cache_write_tokens=u.get("cacheWriteInputTokens"),
           cost_usd=obs.model_cost(model_id, u), stop_reason=resp.get("stopReason"),
           calls=[b["toolUse"]["name"] for b in resp["output"]["message"]["content"] if "toolUse" in b])


def _uncited_sources(result: TriageResult, facts: Facts) -> list[str]:
    """If searches returned passages but the answer cites none of them, list those passages (one line each)."""
    if not facts.retrieved or not (result.defects or result.risks):
        return []
    if any(c.source_id in facts.retrieved for c in result.citations):
        return []
    return [f"- {sid}: {c['title']} - {c.get('section', '')}" for sid, c in facts.retrieved.items()]


def _unstringify(payload):
    """Some models occasionally send a nested list/object as a JSON-encoded string (e.g. defects='[...]').
    Decode those before validation instead of spending a whole retry on it. Returns (payload, repaired keys)."""
    if not isinstance(payload, dict):
        return payload, []
    out, repaired = dict(payload), []
    for key, value in payload.items():
        if isinstance(value, str) and value.strip()[:1] in ("[", "{"):
            try:
                out[key] = json.loads(value)
            except ValueError:
                # Seen with Haiku: the string holds this field's value AND the rest of the answer,
                # e.g. defects='[...], "risks": [...], "recommended_action": "..."}'. Re-wrap and merge.
                # Two shapes seen in evaluation: with and without the final closing brace.
                tail = None
                for candidate in ('{"%s": %s' % (key, value.strip()), '{"%s": %s}' % (key, value.strip())):
                    try:
                        tail = json.loads(candidate)
                        break
                    except ValueError:
                        continue
                if not isinstance(tail, dict):
                    continue
                for k, v in tail.items():
                    # Recovered values win over missing or empty top-level ones (e.g. citations=[]).
                    if k == key or k not in payload or payload[k] in (None, "", [], {}):
                        out[k] = v
            repaired.append(key)
    return out, repaired


def _with_cache_point(messages):
    """Copy of messages with a cache point appended to the last one (the stored history stays clean)."""
    last = messages[-1]
    return messages[:-1] + [{**last, "content": list(last["content"]) + [{"cachePoint": {"type": "default"}}]}]


def _error_result(use, text):
    return {"toolResult": {"toolUseId": use["toolUseId"], "status": "error", "content": [{"text": text}]}}


# --------------------------------------------------------------------------
# Grounding checks + review rules: decide Ready vs Needs review
# --------------------------------------------------------------------------
def ground_check(result: TriageResult, sub, ctx, facts: Facts) -> list[str]:
    """Compare the answer with tool outputs. Fixes what it safely can, returns review reasons."""
    reasons = []
    photo_count = len(sub["photos"])

    unanalysed = sorted({p["idx"] for p in sub["photos"]} - ctx.analysed_photos)
    if unanalysed:
        reasons.append(f"Photo(s) {unanalysed} were never analysed.")
    not_property = [n for n, a in facts.photos.items() if not a["shows_property"]]
    if not_property:
        reasons.append(f"Photo(s) {sorted(not_property)} do not appear to show a property.")
        result.photos_relevant = False
    unusable = [n for n, a in facts.photos.items() if a["image_quality"] == "unusable"]
    if unusable:
        reasons.append(f"Photo(s) {sorted(unusable)} are too poor to assess.")

    for d in result.defects:
        bad = [i for i in d.photo_indexes if not 1 <= i <= photo_count]
        if bad:
            d.photo_indexes = [i for i in d.photo_indexes if 1 <= i <= photo_count]
            reasons.append(f"'{d.title}' referred to photo(s) {bad} that do not exist.")
        if d.source.value == "photo":
            unsupported = [i for i in d.photo_indexes if i not in facts.photos]
            if not d.photo_indexes or unsupported:
                reasons.append(f"'{d.title}' claims photo evidence that no photo analysis returned.")
        if d.estimated_cost is not None:
            tool_cost = facts.costs.get((d.category.value, d.severity.value))
            if tool_cost is None:
                d.estimated_cost = None
                reasons.append(f"Cost for '{d.title}' did not come from the cost tool and was removed.")
            elif (d.estimated_cost.low, d.estimated_cost.high) != tool_cost:
                d.estimated_cost.low, d.estimated_cost.high = tool_cost
                reasons.append(f"Cost for '{d.title}' did not match the cost tool and was corrected.")

    for err in facts.tool_errors:
        reasons.append(f"Tool failed - {err}")
    if facts.flood:
        level = facts.flood.get("level")
        if level in FLOOD_REVIEW_LEVELS:
            reasons.append(FLOOD_REVIEW_LEVELS[level])
            if not any(r.source.value == "external" for r in result.risks):
                reasons.append("The flood finding is missing from the reported risks.")
        if facts.flood.get("coverage") == "not_covered":
            reasons.append("Flood risk not checked: outside Environment Agency coverage.")

    reasons += _check_citations(result, ctx, facts)
    return reasons


def _norm(text):
    return " ".join(re.sub(r"[‘’“”\"']", "", text).lower().split())


def _quote_found(excerpt, source_text):
    """True if every fragment of the quote (split on ellipses) appears verbatim in the source."""
    src = _norm(source_text)
    fragments = [f.strip(" .") for f in re.split(r"\.\.\.|…", _norm(excerpt))]
    fragments = [f for f in fragments if len(f) >= 12]
    return bool(fragments) and all(f in src for f in fragments)


def _check_citations(result: TriageResult, ctx, facts: Facts) -> list[str]:
    """Keep only citations that point at retrieved passages and quote them correctly."""
    reasons, kept = [], []
    for c in result.citations:
        chunk = facts.retrieved.get(c.source_id)
        if not chunk:
            reasons.append(f"Citation '{c.source_id}' was not returned by a knowledge-base search; removed.")
            continue
        if not _quote_found(c.excerpt, chunk["text"]):
            reasons.append(f"Quote attributed to '{c.source_id}' does not appear in that source; citation removed.")
            continue
        full = ctx.kb.get(c.source_id) if ctx.kb else None
        c.title = chunk["title"]
        c.publisher = chunk.get("publisher") or None
        c.source_url = (full or {}).get("source_url") or None
        if c.source_id not in {k.source_id for k in kept}:
            kept.append(c)
    result.citations = kept

    valid = {c.source_id for c in kept}
    unsupported = []
    for item in list(result.defects) + list(result.risks):
        bad = [i for i in item.citation_ids if i not in valid]
        if bad:
            item.citation_ids = [i for i in item.citation_ids if i in valid]
        if item.severity in (Severity.high, Severity.medium) and not item.citation_ids:
            unsupported.append(item.title)
    if facts.searches == 0:
        reasons.append("The knowledge base was not consulted.")
    if unsupported:
        reasons.append(f"No knowledge-base source supports: {', '.join(unsupported[:4])}"
                       + (f" (+{len(unsupported) - 4} more)." if len(unsupported) > 4 else "."))
    return reasons


def review_reasons(result: TriageResult, photo_count: int) -> list[str]:
    reasons = []
    if result.confidence < MIN_CONFIDENCE:
        reasons.append(f"Low overall confidence ({result.confidence:.2f}).")
    if result.overall_condition.value == "unknown":
        reasons.append("Overall condition could not be determined.")
    if photo_count == 0:
        reasons.append("No photos supplied: condition is based on the description only.")
    elif not result.photos_relevant:
        reasons.append("One or more photos do not appear to show the property.")
    for d in result.defects:
        if d.severity == Severity.high:
            reasons.append(f"High-severity defect: {d.title}.")
        elif d.confidence < MIN_FINDING_CONFIDENCE:
            reasons.append(f"Uncertain finding: {d.title} (confidence {d.confidence:.2f}).")
    if len(result.missing_info) >= MAX_MISSING_ITEMS:
        reasons.append(f"Key information missing ({len(result.missing_info)} items).")
    return list(dict.fromkeys(reasons))


# --------------------------------------------------------------------------
# Entry point (background job)
# --------------------------------------------------------------------------
def run_triage(sid, bedrock, storage, prompt_version=None, parent_request_id=None):
    """Triage one submission and store the outcome. Never raises. Traced as its own job.

    prompt_version selects a system prompt from prompts.PROMPTS (default: the current one).
    """
    sub = db.get_submission(sid)
    with obs.job("triage", subject=sid, owner_id=(sub or {}).get("owner_id"),
                 parent_request_id=parent_request_id) as tracer:
        if sub:
            db.set_submission_trace(sid, tracer.request_id)
        _run_triage(sid, bedrock, storage, prompt_version, tracer)
        latest = db.get_submission(sid) or {}
        tracer.root.set(submission_status=latest.get("status"), prompt_version=latest.get("prompt_version"))
        if latest.get("status") == db.STATUS_FAILED:
            tracer.root.error(latest.get("error") or "failed")


def _run_triage(sid, bedrock, storage, prompt_version, tracer):
    prompt_version = prompt_version or os.environ.get("PROMPT_VERSION") or PROMPT_VERSION
    if prompt_version not in PROMPTS:
        raise ValueError(f"Unknown prompt version {prompt_version}")
    sub = db.get_submission(sid)
    if not sub:
        return
    if MOCK:
        from mock_bedrock import MockBedrock
        bedrock = MockBedrock(sub)
    ctx = ToolContext(submission=sub, storage=storage, bedrock=bedrock, kb=get_kb(bedrock), tracer=tracer,
                      prompt_version=prompt_version)
    facts, trace = Facts(), Trace()
    try:
        result, validation_failures = _run_agent(sub, ctx, facts, trace, PROMPTS[prompt_version])
        reasons = ground_check(result, sub, ctx, facts) + review_reasons(result, len(sub["photos"]))
        if validation_failures:
            reasons.append(f"Model answer failed validation {validation_failures} time(s) before being accepted.")
        if any("do not appear to show a property" in r for r in reasons):  # specific reason already given
            reasons = [r for r in reasons if not r.startswith("One or more photos do not appear")]
        reasons = list(dict.fromkeys(reasons))
        status = db.STATUS_NEEDS_REVIEW if reasons else db.STATUS_READY
        latency = int((time.monotonic() - trace.started) * 1000)
        db.save_result(sid, status=status, result=result.model_dump(mode="json"), review_reasons=reasons,
                       model_id="mock" if MOCK else MODEL_ID, prompt_version=prompt_version,
                       input_tokens=ctx.usage["inputTokens"], output_tokens=ctx.usage["outputTokens"],
                       cache_read_tokens=ctx.usage["cacheReadInputTokens"],
                       cache_write_tokens=ctx.usage["cacheWriteInputTokens"],
                       latency_ms=latency, trace=trace.items)
        log.info(json.dumps({"event": "triage_done", "submission": sid, "status": status,
                             "steps": sum(1 for t in trace.items if t["kind"] == "model"),
                             "tool_errors": len(facts.tool_errors), "latency_ms": latency, **ctx.usage,
                             "review_reasons": len(reasons)}))
    except TriageError as exc:
        _fail(sid, str(exc), ctx, trace)
    except NoCredentialsError:
        _fail(sid, "AWS credentials not found on the server.", ctx, trace)
    except ClientError as exc:
        _fail(sid, _aws_message(exc), ctx, trace)
    except Exception:  # noqa: BLE001 - a background job must always leave a final state
        log.exception("Triage crashed for %s", sid)
        _fail(sid, "Unexpected server error during triage.", ctx, trace)


def _fail(sid, message, ctx, trace):
    latency = int((time.monotonic() - trace.started) * 1000)
    trace.add(kind="error", text=message)
    db.save_failure(sid, message, latency, trace.items, ctx.usage["inputTokens"], ctx.usage["outputTokens"])
    log.warning(json.dumps({"event": "triage_failed", "submission": sid, "error": message, "latency_ms": latency}))

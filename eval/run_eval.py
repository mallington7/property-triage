"""Run the labelled evaluation cases through the real triage pipeline and score them.

    python eval/run_eval.py                       # current prompt, real Bedrock
    python eval/run_eval.py --prompt v2 --prompt v3
    python eval/run_eval.py --mock                # harness check, no AWS cost
    python eval/run_eval.py --cases vague,epc-g

Each case runs through triage.run_triage exactly as the app does (agent loop, tools, grounding
checks, review rules), using a separate database in eval/results. Results are written to
eval/results/run-<timestamp>-<prompt>.json and the comparison table in eval/results/summary.md is
regenerated from the latest run of every prompt version.

Cost is estimated from token counts and --price-in / --price-out (USD per million tokens). The
defaults are an assumption; check the Bedrock pricing page for the model you use.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
IMAGES = os.path.join(HERE, "images")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", action="append", help="prompt version(s) to run (default: current)")
    p.add_argument("--cases", help="comma-separated case ids (default: all)")
    p.add_argument("--mock", action="store_true", help="use the scripted mock model (no AWS)")
    p.add_argument("--workers", type=int, default=1, help="cases run in parallel (new accounts throttle above 1)")
    p.add_argument("--price-in", type=float, default=1.0, help="USD per 1M input tokens (default: Haiku 4.5 list price, check)")
    p.add_argument("--price-out", type=float, default=5.0, help="USD per 1M output tokens (default: Haiku 4.5 list price, check)")
    return p.parse_args()


ARGS = parse_args()
os.makedirs(RESULTS, exist_ok=True)
os.environ["DB_PATH"] = os.path.join(RESULTS, "mock.db" if ARGS.mock else "eval.db")
if ARGS.mock:
    os.environ["TRIAGE_MODE"] = "mock"
sys.path.insert(0, ROOT)

import boto3  # noqa: E402
from botocore.config import Config  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import db  # noqa: E402
import photos as photo_mod  # noqa: E402
import prompts  # noqa: E402
import triage  # noqa: E402
from schemas import SubmissionInput  # noqa: E402
from storage import LocalStorage  # noqa: E402

SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2}


# --------------------------------------------------------------------------
# Test images
# --------------------------------------------------------------------------
def ensure_images():
    os.makedirs(IMAGES, exist_ok=True)
    cartoon = os.path.join(IMAGES, "cartoon_house.jpg")
    if not os.path.exists(cartoon):
        im = Image.new("RGB", (1200, 900), "#bcd")
        g = ImageDraw.Draw(im)
        g.rectangle([300, 400, 900, 850], fill="#b55")
        g.polygon([(250, 400), (600, 150), (950, 400)], fill="#644")
        g.rectangle([550, 650, 650, 850], fill="#432")
        im.save(cartoon)
    blank = os.path.join(IMAGES, "blank.png")
    if not os.path.exists(blank):
        Image.new("RGB", (800, 600), (120, 140, 120)).save(blank)


class _Upload:
    """Minimal stand-in for werkzeug FileStorage so the real photo pipeline is used."""

    def __init__(self, path):
        self.filename = os.path.basename(path)
        self._data = open(path, "rb").read()

    def read(self, n=-1):
        return self._data if n < 0 else self._data[:n]


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _text(result):
    parts = [result["summary"], result["recommended_action"]]
    for d in result["defects"]:
        parts += [d["title"], d["description"], d["evidence"]]
    for r in result["risks"]:
        parts += [r["title"], r["detail"]]
    for m in result["missing_info"]:
        parts += [m["item"], m["why_it_matters"]]
    return " ".join(parts).lower()


def _groups_match(groups, haystack):
    return all(any(k.lower() in haystack for k in group) for group in groups)


def score(case, sub):
    exp, checks = case["expect"], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    if "status" in exp:
        check("status", sub["status"] in exp["status"], f"got {sub['status']}")
    r = sub.get("result")
    if not r:
        for k in exp:
            if k != "status":
                check(k, False, "no result")
        return checks

    cats = {d["category"] for d in r["defects"]}
    missing = " ".join(f"{m['item']} {m['why_it_matters']}" for m in r["missing_info"]).lower()
    reasons = " ".join(sub["review_reasons"]).lower()
    cited_docs = {c["source_id"].split("#")[0] for c in r["citations"]}

    for c in exp.get("defects_include", []):
        check(f"defect:{c}", c in cats, f"categories {sorted(cats)}")
    for c in exp.get("defects_exclude", []):
        check(f"no-defect:{c}", c not in cats, f"categories {sorted(cats)}")
    for k, v in exp.get("facts", {}).items():
        got = r["property"].get(k)
        ok = (got is None) if v is None else (str(got).lower() == str(v).lower())
        check(f"fact:{k}", ok, f"expected {v!r}, got {got!r}")
    for group in exp.get("missing_any", []):
        check(f"missing:{group[0]}", _groups_match([group], missing), "")
    for group in exp.get("not_missing_any", []):
        check(f"not-missing:{group[0]}", not _groups_match([group], missing), "")
    for doc in exp.get("cite_docs", []):
        check(f"cites:{doc}", doc in cited_docs, f"cited {sorted(cited_docs)}")
    for group in exp.get("reasons_any", []):
        check(f"reason:{group[0]}", _groups_match([group], reasons), "")
    for group in exp.get("mentions_any", []):
        check(f"mentions:{group[0]}", _groups_match([group], _text(r)), "")
    if "condition_in" in exp:
        check("condition", r["overall_condition"] in exp["condition_in"], f"got {r['overall_condition']}")
    if "max_confidence" in exp:
        check("confidence<=", r["confidence"] <= exp["max_confidence"], f"got {r['confidence']}")
    if "min_confidence" in exp:
        check("confidence>=", r["confidence"] >= exp["min_confidence"], f"got {r['confidence']}")
    if "photos_relevant" in exp:
        check("photos_relevant", r["photos_relevant"] == exp["photos_relevant"], f"got {r['photos_relevant']}")
    if exp.get("any_high_severity"):
        top = max([SEVERITY_RANK[d["severity"]] for d in r["defects"]] +
                  [SEVERITY_RANK[k["severity"]] for k in r["risks"]] + [-1])
        check("high-severity", top == 2, "")
    if "uncited_topic" in exp:
        t = exp["uncited_topic"].lower()
        items = [x for x in r["defects"] + r["risks"] if t in (x["title"] + x.get("description", x.get("detail", ""))).lower()]
        check(f"no-fake-support:{t}", all(not x["citation_ids"] for x in items), f"{len(items)} item(s)")
    if exp.get("summary_english"):
        s = f" {r['summary'].lower()} "
        check("summary-english", " the " in s and " el " not in s and " la " not in s, "")
    return checks


def run_metrics(sub):
    trace = sub.get("trace") or []
    reasons = sub["review_reasons"]
    return {
        "steps": sum(1 for t in trace if t["kind"] == "model"),
        "tool_calls": sum(1 for t in trace if t["kind"] == "tool" and t["tool"] != "submit_triage"),
        "searches": sum(1 for t in trace if t.get("tool") == "search_knowledge_base"),
        "validation_retries": sum(1 for t in trace if t.get("tool") == "submit_triage" and t["status"] == "error"
                                  and "validation" in str(t["output"]).lower()),
        "validation_errors": [t["output"] for t in trace if t.get("tool") == "submit_triage" and t["status"] == "error"],
        "citations_kept": len((sub.get("result") or {}).get("citations", [])),
        "citations_removed": sum(1 for x in reasons if "citation removed" in x or "; removed." in x),
        "costs_fixed": sum(1 for x in reasons if "cost tool" in x),
        "latency_s": round((sub.get("latency_ms") or 0) / 1000, 1),
        "input_tokens": sub.get("input_tokens") or 0,
        "output_tokens": sub.get("output_tokens") or 0,
        "cache_read_tokens": sub.get("cache_read_tokens") or 0,
        "cache_write_tokens": sub.get("cache_write_tokens") or 0,
    }


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def run_case(case, version, bedrock, storage):
    sid = db.new_id()
    uploads = [_Upload(os.path.join(IMAGES, p)) for p in case.get("photos", [])]
    processed = photo_mod.process_uploads(uploads)
    for p in processed:
        p["key"] = f"{sid}/{p['idx']}.jpg"
        storage.put(p["key"], p["data"], p["content_type"])
    data = SubmissionInput(address=case["address"], postcode=case.get("postcode") or None,
                           description=case["description"])
    db.create_submission(sid, data, processed)
    t0 = time.time()
    triage.run_triage(sid, bedrock, storage, prompt_version=version)
    sub = db.get_submission(sid)
    attempts = 1
    while sub["status"] == db.STATUS_FAILED and "throttled" in (sub["error"] or "") and attempts < 4:
        time.sleep(45 * attempts)      # quota recovers per minute; throttling says nothing about quality
        attempts += 1
        db.mark_processing(sid)
        triage.run_triage(sid, bedrock, storage, prompt_version=version)
        sub = db.get_submission(sid)
    checks = score(case, sub)
    return {"id": case["id"], "kind": case.get("kind"), "submission_id": sid, "status": sub["status"],
            "error": sub["error"], "review_reasons": sub["review_reasons"], "checks": checks,
            "passed": sum(c["pass"] for c in checks), "total": len(checks),
            "metrics": run_metrics(sub), "attempts": attempts, "wall_s": round(time.time() - t0, 1)}


def summarise(results, version, mode):
    n = len(results)
    checks = [c for r in results for c in r["checks"]]
    m = [r["metrics"] for r in results]
    tin, tout = sum(x["input_tokens"] for x in m), sum(x["output_tokens"] for x in m)
    cread, cwrite = sum(x["cache_read_tokens"] for x in m), sum(x["cache_write_tokens"] for x in m)
    # Anthropic cache pricing: reads 0.1x, writes 1.25x the input price.
    cost = (tin + 0.1 * cread + 1.25 * cwrite) / 1e6 * ARGS.price_in + tout / 1e6 * ARGS.price_out

    def rate(prefix):
        sel = [c for c in checks if c["check"].startswith(prefix)]
        return (sum(c["pass"] for c in sel), len(sel))

    return {
        "prompt": version, "mode": mode, "cases": n,
        "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
        "cases_all_passed": sum(1 for r in results if r["passed"] == r["total"]),
        "by_check": {k: rate(k) for k in ("status", "defect:", "no-defect:", "fact:", "missing:", "not-missing:",
                                           "cites:", "reason:", "mentions:", "condition", "confidence",
                                           "high-severity", "photos_relevant", "no-fake-support", "summary-english")},
        "failed_runs": sum(1 for r in results if r["status"] == "failed"),
        "validation_retries": sum(x["validation_retries"] for x in m),
        "citations_kept": sum(x["citations_kept"] for x in m),
        "citations_removed": sum(x["citations_removed"] for x in m),
        "avg_searches": round(sum(x["searches"] for x in m) / max(n, 1), 1),
        "avg_latency_s": round(sum(x["latency_s"] for x in m) / max(n, 1), 1),
        "input_tokens": tin, "output_tokens": tout, "cache_read_tokens": cread, "cache_write_tokens": cwrite,
        "est_cost_usd": 0 if mode == "mock" else round(cost, 3),
        "est_cost_per_case_usd": 0 if mode == "mock" else round(cost / max(n, 1), 4),
        "price_assumption": "mock: token counts are simulated" if mode == "mock" else f"${ARGS.price_in}/M in, ${ARGS.price_out}/M out",
    }


def write_summary_md():
    latest = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "run-*.json"))):
        run = json.load(open(path, encoding="utf-8"))
        latest[(run["summary"]["mode"], run["summary"]["prompt"])] = (path, run)
    lines = ["# Evaluation summary", "",
             "Latest run per prompt version (regenerated by `eval/run_eval.py`).", ""]
    for (mode, version), (path, run) in sorted(latest.items()):
        s = run["summary"]
        lines += [f"## {version} ({mode}) - {os.path.basename(path)}", "",
                  f"- Checks passed: **{s['checks_passed']}/{s['checks_total']}** "
                  f"({100 * s['checks_passed'] / max(s['checks_total'], 1):.0f}%); cases fully passing: "
                  f"{s['cases_all_passed']}/{s['cases']}",
                  f"- Failed runs: {s['failed_runs']} · validation retries: {s['validation_retries']} · "
                  f"citations kept/removed: {s['citations_kept']}/{s['citations_removed']} · avg searches: {s['avg_searches']}",
                  f"- Avg latency: {s['avg_latency_s']} s · tokens: {s['input_tokens']:,} in (+{s.get('cache_read_tokens', 0):,} cache read, "
                  f"{s.get('cache_write_tokens', 0):,} cache write) / {s['output_tokens']:,} out · "
                  f"est. cost ${s['est_cost_usd']} (${s.get('est_cost_per_case_usd', 0)}/case; {s['price_assumption']})", "",
                  "| Check type | Passed |", "| --- | --- |"]
        lines += [f"| {k.rstrip(':')} | {p}/{t} |" for k, (p, t) in s["by_check"].items() if t]
        lines += ["", "| Case | Status | Checks | Failed checks |", "| --- | --- | --- | --- |"]
        for r in run["results"]:
            failed = "; ".join(f"{c['check']} ({c['detail']})" if c["detail"] else c["check"]
                               for c in r["checks"] if not c["pass"]) or "-"
            lines.append(f"| {r['id']} | {r['status']} | {r['passed']}/{r['total']} | {failed} |")
        lines.append("")
    open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8").write("\n".join(lines))


def main():
    ensure_images()
    cases = json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))["cases"]
    if ARGS.cases:
        wanted = set(ARGS.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    versions = ARGS.prompt or [prompts.PROMPT_VERSION]
    mode = "mock" if ARGS.mock else "bedrock"
    bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"),
                           config=Config(read_timeout=120, retries={"max_attempts": 6, "mode": "adaptive"}))
    storage = LocalStorage(os.path.join(RESULTS, "uploads"))
    db.init_db()

    for version in versions:
        print(f"\n=== prompt {version} · {mode} · {len(cases)} cases ===")
        with ThreadPoolExecutor(max_workers=ARGS.workers) as pool:
            results = list(pool.map(lambda c: run_case(c, version, bedrock, storage), cases))
        for r in results:
            mark = "PASS" if r["passed"] == r["total"] else "    "
            print(f"{mark} {r['id']:<22} {r['status']:<13} {r['passed']}/{r['total']}  "
                  f"{r['metrics']['latency_s']:>5}s  {r['metrics']['searches']} searches")
            for c in r["checks"]:
                if not c["pass"]:
                    print(f"       x {c['check']} {c['detail']}")
        summary = summarise(results, version, mode)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = os.path.join(RESULTS, f"run-{stamp}-{mode}-{version}.json")
        json.dump({"summary": summary, "results": results, "cases_file": "eval/cases.json",
                   "model": "mock" if ARGS.mock else triage.MODEL_ID,
                   "photo_model": "mock" if ARGS.mock else __import__("tools").PHOTO_MODEL_ID}, open(out, "w", encoding="utf-8"), indent=2)
        print(f"\n{summary['checks_passed']}/{summary['checks_total']} checks · {summary['cases_all_passed']}/"
              f"{summary['cases']} cases fully pass · est ${summary['est_cost_usd']} · saved {os.path.relpath(out, ROOT)}")
    write_summary_md()
    print(f"Summary table: {os.path.relpath(os.path.join(RESULTS, 'summary.md'), ROOT)}")


if __name__ == "__main__":
    main()

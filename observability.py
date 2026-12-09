"""Observability: request ids, spans, estimated cost, redacted JSON logs.

Every HTTP request gets a request id (X-Request-ID: taken from the caller if it is a safe token,
otherwise generated) and a Tracer. Work done for the request records spans:

    http                    the request itself (root)
      context_build         chat: token budget sections (context.py)
      model_call            one Bedrock Converse call: model, prompt version, tokens, cost
      tool                  one tool call: name, status, error
        retrieval           cosine search: candidates, filters, selected sources and scores
          rerank            reranker: model, latency, fallback and error
      summary               chat: summarising older turns
    triage / ingest         background jobs get their own trace, linked by parent_request_id
      ingest_step           extracting, labeling, chunking, embedding

Spans are stored in SQLite (traces, spans) and each finished trace is logged as one JSON line
(CloudWatch picks up container stdout). The /traces/<request_id> page shows the tree.

Why not OpenTelemetry? One process on one VM: a small span model in the existing database is
enough, has no collector to run, and the viewer reads it directly. The span fields follow OTel's
shape (trace id, parent, kind, start, duration, attributes), so an exporter could be added later.

Redaction: a logging filter masks AWS keys, secrets, passwords, bearer tokens, emails and UK
phone numbers in every log line; span attributes go through the same function before storage.
"""
import contextlib
import json
import logging
import re
import threading
import time
import uuid

import db

log = logging.getLogger("trace")

# --------------------------------------------------------------------------
# Cost: list prices in USD for us-east-1 / us-west-2 on-demand, Dec 2026 (estimates; check the
# Bedrock pricing page before relying on them).
# --------------------------------------------------------------------------
PRICES = {   # per million tokens
    "anthropic.claude-haiku-4-5": {"input": 1.00, "output": 5.00, "cache_read": 0.10, "cache_write": 1.25},
    "amazon.titan-embed-text-v2": {"input": 0.02, "output": 0.0},
}
PER_QUERY = {"amazon.rerank-v1:0": 1.00 / 1000, "cohere.rerank-v3-5:0": 2.00 / 1000}  # per rerank query


def _price(model_id):
    base = re.sub(r"^(global|us|eu|apac)\.", "", model_id or "")
    return next((p for k, p in PRICES.items() if base.startswith(k)), None)


def model_cost(model_id, usage):
    """Estimated USD for one Converse call from its usage block; None for unknown models (e.g. mock)."""
    p = _price(model_id)
    if not p or not usage:
        return None
    u = {k: usage.get(k) or 0 for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")}
    return round((u["inputTokens"] * p["input"] + u["outputTokens"] * p["output"]
                  + u["cacheReadInputTokens"] * p.get("cache_read", p["input"])
                  + u["cacheWriteInputTokens"] * p.get("cache_write", p["input"])) / 1e6, 6)


def rerank_cost(model_id):
    return PER_QUERY.get(model_id)


def embed_cost(model_name, tokens):
    p = _price(model_name)
    return round(tokens * p["input"] / 1e6, 8) if p else None


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------
_REDACTIONS = [
    (re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)(aws_secret_access_key|secret_access_key|secret|api[_-]?key|token|password|passwd|pwd)"
                r"(\"?\s*[:=]\s*\"?)([^\s\"',;&]+)"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [REDACTED]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<![\w])(\+44\s?|0)(\d[\s-]?){9,10}(?![\w])"), "[REDACTED_PHONE]"),
]


def redact(text):
    if not isinstance(text, str) or not text:
        return text
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def redact_value(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v) for v in value]
    return value


class RedactingFilter(logging.Filter):
    """Masks secrets and personal data in every record; adds record.request_id."""

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad format string must not lose the log line
            message = str(record.msg)
        record.msg, record.args = redact(message), None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        tracer = current()
        record.request_id = tracer.request_id if tracer else "-"
        return True


def install_log_redaction():
    """Attach the filter to every root handler (call after logging.basicConfig)."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())


# --------------------------------------------------------------------------
# Request ids and tracers
# --------------------------------------------------------------------------
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def new_request_id():
    return uuid.uuid4().hex


def request_id_from(header_value):
    return header_value if header_value and _SAFE_ID.match(header_value) else new_request_id()


class Span:
    def __init__(self, tracer, kind, name, parent_id, attrs):
        self.tracer, self.kind, self.name, self.parent_id = tracer, kind, name, parent_id
        self.id = uuid.uuid4().hex[:16]
        self.attrs = dict(attrs)
        self.status = "ok"
        self.start = time.time()
        self._t0 = time.monotonic()
        self.duration_ms = None

    def set(self, **attrs):
        self.attrs.update({k: v for k, v in attrs.items() if v is not None})
        return self

    def error(self, message):
        self.status = "error"
        self.attrs["error"] = str(message)[:1000]

    def end(self):
        if self.duration_ms is None:
            self.duration_ms = int((time.monotonic() - self._t0) * 1000)


class _NullSpan:
    """Returned when there is no tracer, so instrumented code needs no checks."""
    id = None

    def set(self, **_):
        return self

    def error(self, _):
        pass


_local = threading.local()     # current tracer + span stack for this thread


def current():
    return getattr(_local, "tracer", None)


@contextlib.contextmanager
def use(tracer):
    """Make tracer current in this thread (e.g. a tool worker thread) for the block."""
    previous = getattr(_local, "tracer", None)
    previous_stack = getattr(_local, "stack", None)
    _local.tracer, _local.stack = tracer, []
    try:
        yield tracer
    finally:
        _local.tracer, _local.stack = previous, previous_stack


class Tracer:
    def __init__(self, kind, *, request_id=None, owner_id=None, subject=None, parent_request_id=None, **attrs):
        self.request_id = request_id or new_request_id()
        self.kind, self.owner_id, self.subject = kind, owner_id, subject
        self.parent_request_id = parent_request_id
        self.spans = []
        self._lock = threading.Lock()
        name = f"{attrs['method']} {attrs['path']}" if "method" in attrs and "path" in attrs else kind
        self.root = Span(self, kind, name, None, attrs)
        self.spans.append(self.root)
        self.finished = False

    def _parent(self):
        stack = getattr(_local, "stack", None)
        if current() is self and stack:
            return stack[-1].id
        return self.root.id

    @contextlib.contextmanager
    def span(self, kind, name=None, **attrs):
        s = Span(self, kind, name or kind, self._parent(), attrs)
        with self._lock:
            self.spans.append(s)
        own = current() is self
        if own:
            _local.stack.append(s)
        try:
            yield s
        except Exception as exc:
            s.error(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            s.end()
            if own and _local.stack and _local.stack[-1] is s:
                _local.stack.pop()

    def totals(self):
        spans = self.spans
        tok_in = sum(s.attrs.get("input_tokens", 0) or 0 for s in spans if s.kind == "model_call")
        tok_out = sum(s.attrs.get("output_tokens", 0) or 0 for s in spans if s.kind == "model_call")
        costs = [s.attrs["cost_usd"] for s in spans if isinstance(s.attrs.get("cost_usd"), (int, float))]
        return {"input_tokens": tok_in, "output_tokens": tok_out,
                "cost_usd": round(sum(costs), 6) if costs else None,
                "errors": sum(1 for s in spans if s.status == "error"),
                "fallbacks": sum(1 for s in spans if s.attrs.get("fallback"))}

    def finish(self, status=None, store=True):
        """Store the trace and its spans (unless store=False), and log one JSON line. Once; never raises."""
        if self.finished:
            return
        self.finished = True
        self.root.end()
        self.root.kind = self.kind          # e.g. an http request that turned out to be a chat answer
        if status:
            self.root.status = status
        totals = self.totals()
        if store:
            self._store(totals)
        log.info(json.dumps({"event": "trace", "request_id": self.request_id, "kind": self.kind,
                             "subject": self.subject, "status": self.root.status, "ms": self.root.duration_ms,
                             "spans": len(self.spans), **totals,
                             "parent_request_id": self.parent_request_id,
                             **{k: v for k, v in self.root.attrs.items() if k in ("method", "path", "http_status")}}))

    def _store(self, totals):
        try:
            db.save_trace(self.request_id, kind=self.kind, owner_id=self.owner_id, subject=self.subject,
                          parent_request_id=self.parent_request_id, status=self.root.status,
                          started=self.root.start, duration_ms=self.root.duration_ms, **totals,
                          spans=[{"id": s.id, "parent_id": s.parent_id, "kind": s.kind, "name": s.name,
                                  "start": s.start, "duration_ms": s.duration_ms if s.duration_ms is not None else 0,
                                  "status": s.status, "attrs": redact_value(s.attrs)} for s in self.spans])
        except Exception:  # noqa: BLE001 - tracing must never break the request
            log.exception("Could not store trace %s", self.request_id)


@contextlib.contextmanager
def span(kind, name=None, **attrs):
    """A span on the current thread's tracer, or a no-op when there is none."""
    tracer = current()
    if tracer is None:
        yield _NullSpan()
        return
    with tracer.span(kind, name, **attrs) as s:
        yield s


def activate(tracer):
    """Make tracer current on this thread until deactivate() (for request hooks that can't use `with`)."""
    _local.tracer, _local.stack = tracer, []


def deactivate():
    _local.tracer, _local.stack = None, None


def annotate(**attrs):
    """Add attributes to the innermost open span on this thread (no-op without a tracer)."""
    tracer = current()
    stack = getattr(_local, "stack", None)
    if tracer is not None:
        (stack[-1] if stack else tracer.root).set(**attrs)


def record(kind, name, *, start, duration_ms, status="ok", **attrs):
    """Add an already finished span (e.g. an ingestion step timed elsewhere) to the current trace."""
    tracer = current()
    if tracer is None:
        return
    s = Span(tracer, kind, name, tracer._parent(), attrs)
    s.start, s.duration_ms, s.status = start, duration_ms, status
    with tracer._lock:
        tracer.spans.append(s)


@contextlib.contextmanager
def job(kind, **kwargs):
    """Trace a background job: its own tracer, current for the block, stored at the end."""
    tracer = Tracer(kind, **kwargs)
    with use(tracer):
        try:
            yield tracer
        except Exception as exc:
            tracer.root.error(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            tracer.finish()

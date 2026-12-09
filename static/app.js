"use strict";

/* Property Triage frontend: plain JS, talks to the Flask JSON API.
   All model/user text is inserted with textContent (via h()), never innerHTML. */

const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

async function api(path, opts = {}) {
  let res;
  try {
    // X-Requested-With: the server's CSRF guard for cookie logins (other sites cannot set it).
    res = await fetch(path, { ...opts, headers: { "X-Requested-With": "fetch", ...(opts.headers || {}) } });
  } catch {
    throw Object.assign(new Error("Network error: could not reach the server."), { status: 0 });
  }
  if (res.status === 401) {               // session expired: back to the login page, then here again
    location.href = `/login?next=${encodeURIComponent(location.pathname + location.search)}`;
    throw Object.assign(new Error("Login required."), { status: 401 });
  }
  if (res.status === 204) return null;
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    throw Object.assign(new Error((body && body.error) || `Request failed (${res.status}).`),
      { status: res.status, fields: (body && body.fields) || {} });
  }
  return body;
}

const STATUS_LABEL = { processing: "Processing", ready: "Ready", needs_review: "Needs review", failed: "Failed" };
const DECISION_LABEL = { pending: "Pending", approved: "Approved", rejected: "Rejected" };
const humanise = (s) => (s || "").replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
const cssId = (s) => String(s).replace(/[^a-zA-Z0-9_-]/g, "_");
const money = (n) => new Intl.NumberFormat("en-GB", { style: "currency", currency: "GBP", maximumFractionDigits: 0 }).format(n);
const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);

function fmtDate(iso) {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
function statusBadge(status) { return h("span", { class: `badge status-${status}` }, STATUS_LABEL[status] || status); }
function decisionBadge(d) { return h("span", { class: `badge decision-${d}` }, DECISION_LABEL[d] || d); }
function sevBadge(s) { return h("span", { class: `badge sev-${s}` }, humanise(s)); }

async function refreshNavCount() {
  try {
    const { counts } = await api("/api/submissions?status=needs_review");
    const n = counts.awaiting_review || 0;
    const el = $("#nav-review-count");
    el.textContent = n;
    el.hidden = n === 0;
  } catch { /* cosmetic */ }
}

/* ------------------------------------------------------------------ */
/* Submit page                                                          */
/* ------------------------------------------------------------------ */
function initSubmit() {
  const limits = JSON.parse(document.body.dataset.limits);
  const form = $("#submit-form");
  const input = $("#photos");
  const previews = $("#previews");
  const dz = $("#dropzone");
  const desc = $("#description");
  const count = $("#desc-count");
  const ACCEPT = ["image/jpeg", "image/png", "image/webp"];
  let files = [];

  const setFieldError = (name, msg) => {
    const p = $(`.field-error[data-for="${name}"]`);
    if (p) p.textContent = msg || "";
    const f = form.elements[name];
    if (f && f.classList) f.classList.toggle("invalid", !!msg);
  };
  const clearErrors = () => {
    form.querySelectorAll(".field-error").forEach((p) => (p.textContent = ""));
    form.querySelectorAll(".invalid").forEach((f) => f.classList.remove("invalid"));
    $("#form-error").hidden = true;
  };

  // Clear a field's error as soon as the user edits it.
  form.addEventListener("input", (e) => { if (e.target.name) setFieldError(e.target.name, ""); });

  desc.addEventListener("input", () => {
    count.textContent = `${desc.value.length} / ${limits.max_description}`;
    count.classList.toggle("warn", desc.value.trim().length < limits.min_description);
  });

  function addFiles(list) {
    setFieldError("photos", "");
    const problems = [];
    for (const f of list) {
      if (files.length >= limits.max_photos) { problems.push(`Only ${limits.max_photos} photos allowed.`); break; }
      if (!ACCEPT.includes(f.type)) { problems.push(`${f.name}: not a JPEG, PNG or WebP image.`); continue; }
      if (f.size > limits.max_photo_mb * 1024 * 1024) { problems.push(`${f.name}: larger than ${limits.max_photo_mb} MB.`); continue; }
      files.push(f);
    }
    if (problems.length) setFieldError("photos", problems.join(" "));
    renderPreviews();
  }

  function renderPreviews() {
    previews.replaceChildren(...files.map((f, i) => {
      const url = URL.createObjectURL(f);
      return h("li", { class: "preview" },
        h("img", { src: url, alt: f.name, onload: () => URL.revokeObjectURL(url) }),
        h("span", { class: "preview-label" }, `Photo ${i + 1}`),
        h("button", { type: "button", class: "remove", "aria-label": `Remove ${f.name}`,
          onclick: () => { files.splice(i, 1); renderPreviews(); } }, "×"));
    }));
    dz.classList.toggle("full", files.length >= limits.max_photos);
  }

  input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearErrors();
    // Client-side checks mirror the server's; the server is still the authority.
    let ok = true;
    if (form.address.value.trim().length < 3) { setFieldError("address", "Enter the property address."); ok = false; }
    if (desc.value.trim().length < limits.min_description) {
      setFieldError("description", `Please write at least ${limits.min_description} characters.`); ok = false;
    }
    if (!ok) return;

    const fd = new FormData();
    fd.append("address", form.address.value);
    fd.append("postcode", form.postcode.value);
    fd.append("description", desc.value);
    files.forEach((f) => fd.append("photos", f, f.name));

    const btn = $("#submit-btn");
    btn.disabled = true;
    btn.replaceChildren(h("span", { class: "spinner small" }), " Uploading…");
    try {
      const res = await api("/api/submissions", { method: "POST", body: fd });
      location.href = res.url;
    } catch (err) {
      const box = $("#form-error");
      box.textContent = err.message;
      box.hidden = false;
      for (const [k, v] of Object.entries(err.fields || {})) setFieldError(k, v);
      btn.disabled = false;
      btn.textContent = "Run triage";
    }
  });
}

/* ------------------------------------------------------------------ */
/* Result page                                                          */
/* ------------------------------------------------------------------ */
function initResult() {
  const sid = document.body.dataset.sid;
  const root = $("#result-root");
  let timer = null;
  let polls = 0;

  async function load() {
    try {
      const sub = await api(`/api/submissions/${sid}`);
      render(sub);
      if (sub.status !== "processing") chatPanel($("#chat-root"), { submissionId: sid });
      if (sub.status === "processing") {
        polls += 1;
        timer = setTimeout(load, polls < 20 ? 1500 : 4000);
      } else {
        refreshNavCount();
      }
    } catch (err) {
      root.replaceChildren(h("div", { class: "alert error" }, err.status === 404 ? "Submission not found." : err.message));
      if (err.status !== 404) timer = setTimeout(load, 5000);
    }
  }

  function photoThumbs(sub, indexes) {
    if (!indexes || !indexes.length) return null;
    return h("div", { class: "thumbs" }, indexes.map((i) => {
      const p = sub.photos.find((x) => x.idx === i);
      return p ? h("a", { href: p.url, target: "_blank", rel: "noopener", title: `Photo ${i}` },
        h("img", { src: p.url, alt: `Photo ${i}` }), h("span", {}, `Photo ${i}`)) : null;
    }));
  }

  function section(title, ...body) {
    return h("section", { class: "card" }, h("h2", {}, title), ...body);
  }

  // Citation numbers follow the order of r.citations; defects/risks link to them.
  let citeIndex = {};
  function citeMarks(ids) {
    if (!ids || !ids.length) return null;
    return h("span", { class: "cites" }, ids.map((id) => h("a", { href: `#cite-${cssId(id)}`, title: id }, `[${citeIndex[id] || "?"}]`)));
  }

  function render(sub) {
    const r = sub.result;
    citeIndex = {};
    if (r) r.citations.forEach((c, i) => { citeIndex[c.source_id] = i + 1; });
    const header = h("div", { class: "result-head" },
      h("div", {},
        h("h1", {}, sub.address),
        h("p", { class: "muted" }, [sub.postcode, `Submitted ${fmtDate(sub.created_at)}`].filter(Boolean).join(" · "))),
      h("div", { class: "head-badges" }, statusBadge(sub.status), decisionBadge(sub.decision)));

    const blocks = [header];

    if (sub.status === "processing") {
      blocks.push(h("div", { class: "card processing" }, h("span", { class: "spinner" }),
        h("div", {}, h("strong", {}, "Analysing description and photos…"),
          h("p", { class: "muted" }, "This usually takes 15–60 seconds. The page updates automatically."))));
    } else if (sub.status === "failed") {
      blocks.push(h("div", { class: "alert error big" },
        h("strong", {}, "Triage failed. "), sub.error || "Unknown error.",
        h("div", { class: "actions" }, h("button", { class: "btn", type: "button", onclick: retry }, "Retry triage"))));
    } else if (sub.status === "needs_review") {
      blocks.push(h("div", { class: "alert warn big" },
        h("strong", {}, "Needs human review"),
        h("ul", {}, sub.review_reasons.map((x) => h("li", {}, x)))));
    } else if (sub.status === "ready") {
      blocks.push(h("div", { class: "alert ok big" }, h("strong", {}, "Ready. "),
        "No review rules were triggered. A reviewer should still confirm before acting."));
    }

    if (r) {
      blocks.push(h("div", { class: "grid-2" },
        section("Summary",
          h("p", { class: "summary" }, r.summary),
          h("dl", { class: "kv" },
            h("dt", {}, "Overall condition"), h("dd", {}, h("span", { class: `badge cond-${r.overall_condition}` }, humanise(r.overall_condition))),
            h("dt", {}, "Confidence"), h("dd", {}, confidenceBar(r.confidence)),
            h("dt", {}, "Recommended action"), h("dd", {}, r.recommended_action),
            ...totalCost(r.defects))),
        section("Property facts", factsTable(r.property))));

      blocks.push(section(`Defects (${r.defects.length})`,
        r.defects.length ? h("div", { class: "items" }, r.defects.map((d) => h("article", { class: `item sev-border-${d.severity}` },
          h("div", { class: "item-head" }, h("h3", {}, d.title, citeMarks(d.citation_ids)), sevBadge(d.severity)),
          h("p", {}, d.description),
          h("p", { class: "evidence" }, h("span", { class: "label" }, `Evidence (${humanise(d.source)}): `), d.evidence),
          h("div", { class: "item-foot" },
            h("span", { class: "muted small" }, `${humanise(d.category)} · confidence ${pct(d.confidence)}`,
              d.estimated_cost ? h("span", { class: "cost", title: "Indicative range from the repair-cost tool, not a quote" },
                ` · est. ${money(d.estimated_cost.low)}–${money(d.estimated_cost.high)}`) : null),
            photoThumbs(sub, d.photo_indexes)))))
          : h("p", { class: "muted" }, "No defects identified.")));

      const side = [];
      side.push(section(`Risks (${r.risks.length})`,
        r.risks.length ? h("ul", { class: "plain" }, r.risks.map((k) => h("li", {},
          sevBadge(k.severity), " ", h("strong", {}, k.title), citeMarks(k.citation_ids), h("p", { class: "muted" }, k.detail))))
          : h("p", { class: "muted" }, "None identified.")));
      side.push(section(`Missing information (${r.missing_info.length})`,
        r.missing_info.length ? h("ul", { class: "plain missing" }, r.missing_info.map((m) => h("li", {},
          h("strong", {}, m.item), h("p", { class: "muted" }, m.why_it_matters))))
          : h("p", { class: "muted" }, "Nothing flagged as missing.")));
      blocks.push(h("div", { class: "grid-2" }, ...side));

      blocks.push(section(`Sources (${r.citations.length})`,
        r.citations.length ? h("ol", { class: "sources" }, r.citations.map((c) => h("li", { id: `cite-${cssId(c.source_id)}` },
          h("div", {}, h("span", { class: "chip" }, c.source_id), " ",
            c.source_url && c.source_url.startsWith("http")
              ? h("a", { href: c.source_url, target: "_blank", rel: "noopener" }, h("strong", {}, c.title))
              : h("strong", {}, c.title),
            c.publisher ? h("span", { class: "muted small" }, ` · ${c.publisher}`) : null),
          h("blockquote", {}, c.excerpt),
          h("p", { class: "muted small" }, "Supports: ", c.supports))))
          : h("p", { class: "muted" }, "No knowledge-base passages were cited. Statements rest only on the description, photo analysis and tool results."),
        h("p", { class: "muted small" }, "Quotes are checked against the knowledge base; a citation whose quote does not match its source is removed. ",
          h("a", { href: "/knowledge" }, "Browse the knowledge base"))));
    }

    if (sub.trace && sub.trace.length) blocks.push(traceSection(sub.trace, sub.trace_request_id));

    if (sub.photos.length) {
      blocks.push(section(`Photos (${sub.photos.length})`, photoThumbs(sub, sub.photos.map((p) => p.idx))));
    }
    blocks.push(section("Original description", h("p", { class: "pre" }, sub.description)));

    if (sub.status !== "processing") blocks.push(reviewPanel(sub));

    blocks.push(h("p", { class: "meta muted small" },
      [sub.model_id && `Model ${sub.model_id}`, sub.prompt_version && `prompt ${sub.prompt_version}`,
        sub.latency_ms != null && `${(sub.latency_ms / 1000).toFixed(1)} s`,
        sub.input_tokens != null && `${sub.input_tokens} in / ${sub.output_tokens} out tokens`].filter(Boolean).join(" · ")));

    root.replaceChildren(...blocks);
  }

  function totalCost(defects) {
    const costed = defects.filter((d) => d.estimated_cost);
    if (!costed.length) return [];
    const lo = costed.reduce((a, d) => a + d.estimated_cost.low, 0);
    const hi = costed.reduce((a, d) => a + d.estimated_cost.high, 0);
    return [h("dt", {}, "Indicative repairs"),
      h("dd", {}, `${money(lo)}–${money(hi)}`, h("span", { class: "muted small" }, ` (${costed.length} of ${defects.length} defects costed)`))];
  }

  function traceSection(trace, requestId) {
    const steps = trace.filter((t) => t.kind === "model").length;
    const tools = trace.filter((t) => t.kind === "tool");
    const failed = tools.filter((t) => t.status === "error").length;
    const rows = trace.map((t) => {
      if (t.kind === "model") {
        return h("li", { class: "tr-model" },
          h("div", { class: "tr-head" }, h("span", { class: "tr-step" }, `Step ${t.step}`), h("strong", {}, "Model"),
            h("span", { class: "muted small" }, `${(t.ms / 1000).toFixed(1)} s${t.forced_submit ? " · final turn, submit forced" : ""}`)),
          t.text ? h("p", { class: "tr-text" }, t.text) : null,
          t.calls && t.calls.length ? h("p", { class: "muted small" }, "Calls: ", t.calls.join(", ")) : null);
      }
      if (t.kind === "tool") {
        return h("li", { class: `tr-tool tr-${t.status}` },
          h("details", {},
            h("summary", {}, h("span", { class: "chip" }, t.tool), " ",
              h("span", { class: `badge ${t.status === "ok" ? "status-ready" : "status-failed"}` }, t.status === "ok" ? "OK" : "Error"),
              h("span", { class: "muted small" }, ` ${t.ms} ms`), " ", h("span", { class: "tr-args" }, argSummary(t.input))),
            typeof t.input === "object" ? h("pre", {}, "Input: " + JSON.stringify(t.input, null, 2)) : null,
            h("pre", {}, "Output: " + prettyMaybe(t.output))));
      }
      if (t.kind === "note") return h("li", { class: "tr-note" }, h("span", { class: "muted small" }, t.text));
      return h("li", { class: "tr-error" }, h("strong", {}, "Stopped: "), t.text);
    });
    return h("section", { class: "card" },
      h("details", { class: "trace" },
        h("summary", {}, h("h2", { class: "inline" }, "How the AI reached this"),
          h("span", { class: "muted small" }, ` ${steps} model step(s) · ${tools.length} tool call(s)${failed ? ` · ${failed} failed` : ""}`),
          requestId ? h("a", { class: "small", href: `/traces/${requestId}` }, " · full trace (spans, tokens, cost)") : null),
        h("ol", { class: "trace-list" }, rows)));
  }

  function argSummary(input) {
    if (!input || typeof input !== "object") return input || "";
    return Object.entries(input).map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ");
  }
  function prettyMaybe(s) {
    try { return JSON.stringify(JSON.parse(s), null, 2); } catch { return s; }
  }

  function confidenceBar(c) {
    const level = c < 0.6 ? "low" : c < 0.8 ? "mid" : "high";
    return h("span", { class: `conf conf-${level}` }, h("span", { class: "bar" }, h("span", { style: `width:${Math.round(c * 100)}%` })), pct(c));
  }

  function factsTable(p) {
    const row = (k, v) => [h("dt", {}, k), h("dd", { class: v == null || v === "unknown" ? "unknown" : "" }, v == null ? "Not stated" : v)];
    return h("dl", { class: "kv" },
      row("Type", humanise(p.property_type)), row("Bedrooms", p.bedrooms), row("Bathrooms", p.bathrooms),
      row("Year built", p.year_built), row("Heating", p.heating), row("EPC rating", p.epc_rating),
      row("Features", p.features.length ? p.features.join(", ") : null));
  }

  function reviewPanel(sub) {
    const note = h("textarea", { rows: 2, maxlength: 1000, placeholder: "Reviewer note (required to reject)" }, sub.reviewer_note || "");
    const err = h("p", { class: "field-error" });
    const decide = async (decision) => {
      err.textContent = "";
      try {
        const updated = await api(`/api/submissions/${sid}/decision`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision, note: note.value }),
        });
        render(updated);
        refreshNavCount();
      } catch (e) { err.textContent = e.message; }
    };
    return h("section", { class: "card review" },
      h("h2", {}, "Reviewer decision"),
      sub.decision !== "pending"
        ? h("p", {}, decisionBadge(sub.decision), ` on ${fmtDate(sub.decided_at)}`, sub.reviewer_note ? ` — “${sub.reviewer_note}”` : "")
        : h("p", { class: "muted" }, "Confirm or reject the AI triage."),
      note, err,
      h("div", { class: "actions" },
        h("button", { class: "btn primary", type: "button", onclick: () => decide("approved") }, "Approve"),
        h("button", { class: "btn danger", type: "button", onclick: () => decide("rejected") }, "Reject"),
        sub.decision !== "pending" ? h("button", { class: "btn ghost", type: "button", onclick: () => decide("pending") }, "Reset") : null));
  }

  async function retry() {
    try {
      await api(`/api/submissions/${sid}/retry`, { method: "POST" });
      polls = 0;
      clearTimeout(timer);
      load();
    } catch (e) { alert(e.message); }
  }

  load();
}

/* ------------------------------------------------------------------ */
/* Queue page                                                           */
/* ------------------------------------------------------------------ */
function initQueue() {
  const body = $("#queue-body");
  let status = new URLSearchParams(location.search).get("status") || "";
  let timer = null;

  document.querySelectorAll("#filters .filter").forEach((b) => {
    b.classList.toggle("active", b.dataset.status === status);
    b.addEventListener("click", () => {
      status = b.dataset.status;
      document.querySelectorAll("#filters .filter").forEach((x) => x.classList.toggle("active", x === b));
      history.replaceState(null, "", status ? `?status=${status}` : location.pathname);
      load();
    });
  });

  async function load() {
    clearTimeout(timer);
    try {
      const { items, counts, scope } = await api(`/api/submissions${status ? `?status=${status}` : ""}`);
      $("#owner-col").hidden = scope !== "all";
      const total = Object.entries(counts).filter(([k]) => k !== "awaiting_review").reduce((a, [, b]) => a + b, 0);
      document.querySelectorAll("#filters .filter").forEach((b) => {
        $(".count", b).textContent = b.dataset.status ? (counts[b.dataset.status] || 0) : total;
      });
      body.replaceChildren(...(items.length ? items.map((s) => h("tr", { class: "clickable", tabindex: 0,
        onclick: () => (location.href = `/s/${s.id}`), onkeydown: (e) => e.key === "Enter" && (location.href = `/s/${s.id}`) },
        h("td", { class: "nowrap" }, fmtDate(s.created_at)),
        scope === "all" ? h("td", {}, s.owner || "–") : null,
        h("td", {}, h("div", {}, s.address), s.review_reasons.length
          ? h("div", { class: "muted small" }, s.review_reasons[0] + (s.review_reasons.length > 1 ? ` (+${s.review_reasons.length - 1} more)` : "")) : null),
        h("td", {}, s.photo_count),
        h("td", {}, s.overall_condition ? h("span", { class: `badge cond-${s.overall_condition}` }, humanise(s.overall_condition)) : "–"),
        h("td", {}, pct(s.confidence)),
        h("td", {}, statusBadge(s.status)),
        h("td", {}, decisionBadge(s.decision))))
        : [h("tr", {}, h("td", { colspan: 7, class: "muted center" }, "Nothing here yet. ", h("a", { href: "/" }, "Create a submission")))]));
      $("#nav-review-count").textContent = counts.awaiting_review || 0;
      $("#nav-review-count").hidden = !counts.awaiting_review;
      if (counts.processing) timer = setTimeout(load, 3000);
    } catch (err) {
      body.replaceChildren(h("tr", {}, h("td", { colspan: 7, class: "error-text center" }, err.message)));
    }
  }
  load();
}

/* ------------------------------------------------------------------ */
/* Knowledge page                                                       */
/* ------------------------------------------------------------------ */
const DOC_STATUS = { queued: "Queued", extracting: "Extracting text", labeling: "Labelling", chunking: "Chunking",
  embedding: "Embedding", ready: "Ready", failed: "Failed", archived: "Archived", superseded: "Superseded" };
const DOC_BADGE = { ready: "status-ready", failed: "status-failed", archived: "", superseded: "" };
function docBadge(st) { return h("span", { class: `badge ${DOC_BADGE[st] ?? "status-processing"}` }, DOC_STATUS[st] || st); }

function initKnowledge() {
  const results = $("#kb-results");
  const tbody = $("#kb-docs");
  const detail = $("#kb-detail");
  let taxonomy = { categories: {}, tags: {} };
  let canEdit = false;
  let openDoc = null;
  let timer = null;
  const catLabel = (c) => humanise(c);
  const retrievalNote = (info, min) => {
    const tail = `Passages below ${min} are not given to the agent; at most ${info.max_per_doc} per document.`;
    if (info.mode === "rerank") return `Reranked by ${info.model} (${info.candidates} candidates, ${info.rerank_ms} ms). ${tail}`;
    if (info.fallback) return `Reranker unavailable, so this is cosine order. ${tail}`;
    return `Cosine similarity (reranking is off). ${tail}`;
  };

  $("#kb-search").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#kb-q").value.trim();
    const params = new URLSearchParams({ q });
    if ($("#kb-cat").value) params.append("category", $("#kb-cat").value);
    if ($("#kb-tag").value) params.append("tag", $("#kb-tag").value);
    results.replaceChildren(h("p", { class: "muted" }, "Searching…"));
    try {
      const res = await api(`/api/knowledge/search?${params}`);
      results.replaceChildren(
        h("p", { class: "muted small" }, retrievalNote(res.retrieval, res.min_score)),
        res.results.length ? h("ol", { class: "kb-hits" }, res.results.map((r) => h("li", { class: r.relevant ? "" : "irrelevant" },
          h("div", {}, h("span", { class: `badge ${r.relevant ? "status-ready" : ""}` }, r.score.toFixed(2)), " ",
            r.rerank_score !== undefined ? h("span", { class: "muted small" }, `cosine ${r.cosine_score.toFixed(2)} `) : null,
            h("span", { class: "chip" }, r.id), " ", h("strong", {}, r.title), h("span", { class: "muted" }, ` — ${r.heading}`),
            " ", h("span", { class: "badge" }, catLabel(r.category))),
          h("p", { class: "small" }, r.text))))
          : h("p", { class: "muted" }, "No documents match these filters."));
    } catch (err) {
      results.replaceChildren(h("p", { class: "error-text" }, err.message));
    }
  });

  const form = $("#kb-upload");
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("#kb-upload-msg");
    form.querySelectorAll(".field-error").forEach((el) => { el.textContent = ""; });
    const btn = form.querySelector("button");
    btn.disabled = true;
    msg.className = "small muted";
    msg.textContent = "Uploading…";
    try {
      const res = await api("/api/documents", { method: "POST", body: new FormData(form) });
      msg.className = res.duplicate ? "small warn" : "small";
      msg.textContent = res.duplicate ? res.message : `Uploaded as ${res.doc_id} v${res.version}. Processing…`;
      if (!res.duplicate) form.reset();
      openDoc = res.doc_id;
      load();
    } catch (err) {
      msg.className = "small error-text";
      msg.textContent = err.message;
      for (const [k, v] of Object.entries(err.fields || {})) {
        const el = form.querySelector(`.field-error[data-for="${k}"]`);
        if (el) el.textContent = v;
      }
    } finally {
      btn.disabled = false;
    }
  });

  async function load() {
    clearTimeout(timer);
    try {
      const res = await api("/api/documents");
      taxonomy = res.taxonomy;
      canEdit = res.can_edit;
      $("#kb-upload-card").hidden = !canEdit;
      $("#kb-max").textContent = res.max_mb;
      if ($("#kb-cat").options.length === 1) {
        Object.keys(taxonomy.categories).forEach((c) => $("#kb-cat").append(h("option", { value: c }, catLabel(c))));
        Object.keys(taxonomy.tags).forEach((t) => $("#kb-tag").append(h("option", { value: t }, humanise(t))));
      }
      const docs = res.documents;
      const n = docs.filter((d) => d.status === "ready").reduce((a, d) => a + d.chunk_count, 0);
      $("#kb-meta").textContent = `${docs.length} documents · ${n} searchable passages`;
      tbody.replaceChildren(...(docs.length ? docs.map(row) : [h("tr", {}, h("td", { colspan: 7, class: "muted center" }, "No documents yet."))]));
      if (docs.some((d) => ["queued", "extracting", "labeling", "chunking", "embedding"].includes(d.status))) timer = setTimeout(load, 1500);
      if (openDoc) showDetail(openDoc);
    } catch (err) {
      tbody.replaceChildren(h("tr", {}, h("td", { colspan: 7, class: "error-text center" }, err.message)));
    }
  }

  function row(d) {
    return h("tr", { class: `clickable ${d.id === openDoc ? "selected" : ""}`, tabindex: 0,
      onclick: () => { openDoc = d.id; showDetail(d.id); tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected")); },
      onkeydown: (e) => e.key === "Enter" && showDetail(d.id) },
      h("td", {}, h("div", {}, h("strong", {}, d.title || d.id)),
        h("div", { class: "muted small" }, [d.publisher, d.latest_format && d.latest_format.toUpperCase()].filter(Boolean).join(" · "))),
      h("td", {}, h("span", { class: "badge" }, catLabel(d.category)), d.label_source === "manual" ? h("span", { class: "muted small", title: "Set by a person" }, " ✎") : null),
      h("td", { class: "small" }, d.tags.map((t) => h("span", { class: "chip" }, t)), d.tags.length ? null : "–"),
      h("td", {}, docBadge(d.status), d.status === "failed" ? h("div", { class: "small error-text" }, d.latest_error) : null),
      h("td", {}, d.current_version ? `v${d.current_version}` : "–",
        d.latest_version !== d.current_version ? h("span", { class: "muted small" }, ` (v${d.latest_version} ${DOC_STATUS[d.latest_status] || d.latest_status})`) : null),
      h("td", {}, d.chunk_count),
      h("td", { class: "muted small nowrap" }, fmtDate(d.updated_at)));
  }

  async function showDetail(id) {
    let d;
    try { d = await api(`/api/documents/${encodeURIComponent(id)}`); } catch (err) {
      detail.hidden = false; detail.replaceChildren(h("p", { class: "error-text" }, err.message)); return;
    }
    detail.hidden = false;
    const editor = canEdit ? labelEditor(d) : null;
    detail.replaceChildren(...[
      h("div", { class: "card-head" },
        h("div", {}, h("h2", {}, d.title), h("p", { class: "muted small" },
          h("span", { class: "chip" }, d.id), " ", d.publisher || "", d.source_url && d.source_url.startsWith("http")
            ? [" · ", h("a", { href: d.source_url, target: "_blank", rel: "noopener" }, "source")] : null)),
        canEdit ? h("div", { class: "actions" },
          h("button", { class: "btn", type: "button", onclick: () => act(d.id, d.archived ? "restore" : "archive") }, d.archived ? "Restore" : "Archive"),
          h("button", { class: "btn danger", type: "button", onclick: () => remove(d) }, "Delete")) : null),
      d.archived ? h("div", { class: "alert warn" }, "Archived: kept, but not searched by the agent or the chat.") : null,
      h("dl", { class: "kv" },
        h("dt", {}, "Category"), h("dd", {}, catLabel(d.category)),
        h("dt", {}, "Tags"), h("dd", {}, d.tags.length ? d.tags.join(", ") : "–"),
        h("dt", {}, "Labelled by"), h("dd", {}, { ai: "AI model", rules: "keyword rules (mock mode)", manual: "a person", failed: "AI failed: defaults used", file: "the file" }[d.label_source] || "–",
          d.label_confidence != null ? ` (confidence ${pct(d.label_confidence)})` : ""),
        h("dt", {}, "Language"), h("dd", {}, d.language || "–")),
      editor,
      canEdit ? detailsEditor(d) : null,
      canEdit ? newVersionForm(d) : null,
      h("h3", { class: "mt" }, "Versions"),
      h("table", { class: "queue small" }, h("thead", {}, h("tr", {}, ["Version", "File", "Status", "Passages", "Embeddings", "Uploaded", "Files"].map((t) => h("th", {}, t)))),
        h("tbody", {}, d.versions.map((v) => h("tr", {},
          h("td", {}, `v${v.version}`),
          h("td", {}, v.filename, v.page_count ? h("span", { class: "muted" }, ` · ${v.page_count} page(s)`) : null),
          h("td", {}, docBadge(v.status), v.request_id ? h("a", { href: `/traces/${v.request_id}`, class: "small" }, " trace") : null,
            v.error ? h("div", { class: "error-text" }, v.error) : null,
            canEdit && v.status === "failed" ? h("button", { class: "btn small", type: "button", onclick: () => retry(d.id, v.version) }, "Retry") : null),
          h("td", {}, v.stats.chunks ?? "–"),
          h("td", {}, v.stats.chunks != null ? `${v.stats.new_embeddings} new · ${v.stats.reused_embeddings} reused` : "–",
            v.stats.unchanged_content ? h("div", { class: "muted" }, "same text as before") : null),
          h("td", { class: "nowrap" }, fmtDate(v.uploaded_at), v.uploaded_by ? h("div", { class: "muted" }, v.uploaded_by) : null),
          h("td", { class: "nowrap" }, [["markdown", ".md", v.md_available], ["metadata", ".json", v.json_available], ["original", "original", v.original_available]]
            .filter(([, , ok]) => ok).map(([k, label]) => h("a", { href: `/api/documents/${encodeURIComponent(d.id)}/versions/${v.version}/${k}`, target: "_blank", rel: "noopener", class: "filelink" }, label))))))),
      h("details", { class: "mt" }, h("summary", {}, `Passages in the current version (${d.chunks.length})`),
        d.chunks.map((c) => h("div", { class: "kb-chunk" }, h("span", { class: "chip" }, c.chunk_id), " ", h("strong", {}, c.heading), h("p", { class: "small" }, c.text))))]
      .filter(Boolean));   // replaceChildren would print null; h() skips it
  }

  function labelEditor(d) {
    const cat = h("select", { "aria-label": "Category" }, Object.entries(taxonomy.categories).map(([k, desc]) =>
      h("option", { value: k, title: desc, selected: k === d.category }, catLabel(k))));
    const boxes = Object.entries(taxonomy.tags).map(([k, desc]) => h("label", { class: "tagbox", title: desc },
      h("input", { type: "checkbox", value: k, checked: d.tags.includes(k) }), " ", humanise(k)));
    const msg = h("span", { class: "small" });
    return h("details", { class: "label-editor" }, h("summary", {}, "Correct the labels"),
      h("div", { class: "field" }, h("label", {}, "Category"), cat),
      h("div", { class: "field" }, h("label", {}, "Tags (up to 6)"), h("div", { class: "tagboxes" }, boxes)),
      h("button", { class: "btn primary", type: "button", onclick: async () => {
        const tags = boxes.map((b) => b.querySelector("input")).filter((i) => i.checked).map((i) => i.value);
        try {
          await api(`/api/documents/${encodeURIComponent(d.id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ category: cat.value, tags }) });
          load();
        } catch (err) { msg.className = "small error-text"; msg.textContent = err.message; }
      } }, "Save labels"), " ", msg);
  }

  function detailsEditor(d) {
    const title = h("input", { type: "text", value: d.title, maxlength: 200, "aria-label": "Title" });
    const publisher = h("input", { type: "text", value: d.publisher || "", maxlength: 200, "aria-label": "Publisher" });
    const url = h("input", { type: "text", value: d.source_url || "", maxlength: 500, "aria-label": "Source URL", placeholder: "https://..." });
    const msg = h("span", { class: "small" });
    return h("details", { class: "label-editor" }, h("summary", {}, "Edit title and source"),
      h("p", { class: "muted small" }, "The title is part of every passage's embedding, so changing it re-embeds this document. Publisher and URL do not."),
      h("div", { class: "field" }, h("label", {}, "Title"), title),
      h("div", { class: "grid-2 tight" }, h("div", { class: "field" }, h("label", {}, "Publisher"), publisher),
        h("div", { class: "field" }, h("label", {}, "Source URL"), url)),
      h("button", { class: "btn primary", type: "button", onclick: async () => {
        msg.className = "small muted"; msg.textContent = "Saving…";
        try {
          await api(`/api/documents/${encodeURIComponent(d.id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: title.value, publisher: publisher.value, source_url: url.value }) });
          load();
        } catch (err) { msg.className = "small error-text"; msg.textContent = err.message; }
      } }, "Save details"), " ", msg);
  }

  function newVersionForm(d) {
    const file = h("input", { type: "file", name: "file", accept: ".pdf,.docx,.md,.markdown,.txt", required: true });
    const msg = h("span", { class: "small" });
    const form = h("form", { class: "label-editor" },
      h("strong", {}, "Upload a new version"),
      h("p", { class: "muted small" }, `Replaces v${d.current_version || "–"} once it is processed; until then the current version keeps being searched. Passages whose text did not change reuse their embeddings.`),
      file, " ", h("button", { class: "btn primary", type: "submit" }, "Upload new version"), " ", msg);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      msg.className = "small muted"; msg.textContent = "Uploading…";
      try {
        const res = await api(`/api/documents/${encodeURIComponent(d.id)}/versions`, { method: "POST", body: new FormData(form) });
        msg.className = res.duplicate ? "small warn" : "small";
        msg.textContent = res.duplicate ? res.message : `Uploaded as v${res.version}. Processing…`;
        if (!res.duplicate) load();
      } catch (err) { msg.className = "small error-text"; msg.textContent = err.message; }
    });
    return form;
  }

  async function remove(d) {
    if (!confirm(`Delete "${d.title}" permanently? All ${d.versions.length} version(s), their passages, embeddings and stored files are removed. This cannot be undone. (Archive keeps it instead.)`)) return;
    try {
      await api(`/api/documents/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      openDoc = null;
      detail.hidden = true;
      load();
    } catch (err) { alert(err.message); }
  }

  async function act(id, action) {
    if (action === "archive" && !confirm("Archive this document? The agent and the chat will stop using it. You can restore it later.")) return;
    try { await api(`/api/documents/${encodeURIComponent(id)}/${action}`, { method: "POST" }); load(); } catch (err) { alert(err.message); }
  }

  async function retry(id, n) {
    try { await api(`/api/documents/${encodeURIComponent(id)}/versions/${n}/retry`, { method: "POST" }); load(); } catch (err) { alert(err.message); }
  }

  load();
}

/* ------------------------------------------------------------------ */
/* Chat (result page panel + Ask page)                                  */
/* ------------------------------------------------------------------ */
function chatPanel(root, { submissionId = null, conversationId = null, onChange = null } = {}) {
  if (root.dataset.ready === "1" && !conversationId) return root._chat;
  root.dataset.ready = "1";
  root.hidden = false;
  root.querySelectorAll(".chat-body").forEach((el) => el.remove());
  const log = h("div", { class: "chat-log", "aria-live": "polite" });
  const input = h("textarea", { rows: 2, maxlength: 2000, placeholder: submissionId
    ? "e.g. Is the mould a landlord responsibility? What would the repairs cost?"
    : "e.g. How often does a gas safety check have to be done?", "aria-label": "Your question" });
  const send = h("button", { class: "btn primary", type: "submit" }, "Send");
  const err = h("p", { class: "field-error" });
  const form = h("form", { class: "chat-form" }, input, h("div", { class: "chat-actions" }, err, send));
  root.append(h("div", { class: "chat-body" }, log, form));
  let cid = conversationId;

  function bubble(m) {
    const cites = {};
    (m.citations || []).forEach((c, i) => { cites[c.source_id] = i + 1; });
    // Replace [source-id] markers with numbered links; everything stays textContent.
    const parts = [];
    const re = /\[([A-Za-z0-9_.:#-]+)\]/g;
    let last = 0, mt;
    while ((mt = re.exec(m.content))) {
      parts.push(m.content.slice(last, mt.index));
      parts.push(cites[mt[1]] ? h("a", { href: `#c-${m.id}-${cites[mt[1]]}`, class: "cite", title: mt[1] }, `[${cites[mt[1]]}]`) : mt[0]);
      last = re.lastIndex;
    }
    parts.push(m.content.slice(last));
    return h("div", { class: `msg ${m.role} ${m.status === "failed" ? "failed" : ""}` },
      h("div", { class: "msg-text pre" }, parts),
      m.citations && m.citations.length ? h("ol", { class: "msg-cites small" }, m.citations.map((c, i) =>
        h("li", { id: `c-${m.id}-${i + 1}` }, h("span", { class: "chip" }, c.source_id), " ",
          c.source_url && c.source_url.startsWith("http") ? h("a", { href: c.source_url, target: "_blank", rel: "noopener" }, c.title) : h("strong", {}, c.title),
          c.section ? h("span", { class: "muted" }, ` — ${c.section}`) : null,
          c.version ? h("span", { class: "badge" }, `v${c.version}`) : null,
          h("blockquote", {}, c.excerpt)))) : null,
      m.notes && m.notes.length ? h("ul", { class: "msg-notes small" }, m.notes.map((n) => h("li", {}, n))) : null,
      m.role === "assistant" ? h("div", { class: "msg-meta muted small" },
        [m.status === "failed" ? "Failed" : null, m.latency_ms != null && `${(m.latency_ms / 1000).toFixed(1)} s`,
          m.input_tokens != null && `${m.input_tokens} in / ${m.output_tokens} out tokens`,
          m.trace ? `${m.trace.filter((t) => t.kind === "tool" && t.tool !== "answer").length} tool call(s)` : null,
          contextNote(m.trace)]
          .filter(Boolean).join(" · "),
        m.request_id ? h("a", { href: `/traces/${m.request_id}`, class: "trace-link" }, " · trace") : null) : null,
      m.role === "user" ? h("div", { class: "msg-meta small" },
        h("button", { class: "linkish", type: "button", onclick: () => rememberThis(m) }, "Remember this")) : null);
  }

  function contextNote(trace) {
    const c = (trace || []).find((t) => t.kind === "context");
    if (!c) return null;
    const bits = [`context ${c.input_tokens} tokens${c.method === "estimate" ? " (estimated)" : ""}`];
    if (c.memory_items) bits.push(`${c.memory_items} memory item(s)`);
    if (c.summarised_now) bits.push(`summarised ${c.summarised_turns} older turn(s)`);
    else if (c.sections && c.sections.summary) bits.push("older turns summarised");
    if (c.turns_dropped) bits.push(`${c.turns_dropped} turn(s) dropped`);
    return bits.join(", ");
  }

  async function rememberThis(m) {
    const text = window.prompt("Remember this for your future conversations (one preference or fact, up to 200 characters):",
      m.content.slice(0, 200));
    if (!text || !text.trim()) return;
    try {
      const res = await api("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, conversation_id: cid }) });
      err.textContent = res.created ? "Saved to My memory." : "Already in My memory.";
    } catch (e2) {
      err.textContent = e2.message;
    }
  }

  function show(messages) {
    log.replaceChildren(...(messages.length ? messages.map(bubble)
      : [h("p", { class: "muted small" }, "No questions yet.")]));
    log.scrollTop = log.scrollHeight;
  }

  async function load() {
    if (!cid && submissionId) {
      const { items } = await api(`/api/conversations?submission_id=${encodeURIComponent(submissionId)}`);
      if (items.length) cid = items[0].id;
    }
    if (cid) show((await api(`/api/conversations/${cid}`)).messages);
    else show([]);
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const content = input.value.trim();
    if (!content) return;
    err.textContent = "";
    send.disabled = input.disabled = true;
    send.textContent = "Thinking…";
    if (log.querySelector("p.muted")) log.replaceChildren();
    const pending = h("div", { class: "msg user" }, h("div", { class: "msg-text pre" }, content));
    const thinking = h("div", { class: "msg assistant thinking" }, h("span", { class: "spinner" }), " Searching the knowledge base…");
    log.append(pending, thinking);
    log.scrollTop = log.scrollHeight;
    try {
      if (!cid) {
        const conv = await api("/api/conversations", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ submission_id: submissionId }) });
        cid = conv.id;
      }
      const res = await api(`/api/conversations/${cid}/messages`, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content }) });
      pending.replaceWith(bubble(res.user_message));
      thinking.replaceWith(bubble(res.assistant_message));
      input.value = "";
      if (onChange) onChange(cid);
    } catch (ex) {
      pending.remove(); thinking.remove();
      err.textContent = ex.message;
    } finally {
      send.disabled = input.disabled = false;
      send.textContent = "Send";
      input.focus();
      log.scrollTop = log.scrollHeight;
    }
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });

  load().catch((ex) => { log.replaceChildren(h("p", { class: "error-text" }, ex.message)); });
  root._chat = { get id() { return cid; } };
  return root._chat;
}

function initAsk() {
  const list = $("#conv-list");
  const root = $("#chat-root");
  let current = new URLSearchParams(location.search).get("c");

  async function refresh() {
    try {
      const { items } = await api("/api/conversations?submission_id=none");
      list.replaceChildren(...(items.length ? items.map((c) => h("li", { class: c.id === current ? "active" : "" },
        h("a", { href: `?c=${c.id}`, onclick: (e) => { e.preventDefault(); open(c.id); } }, c.title),
        h("span", { class: "muted small" }, `${c.message_count} message(s) · ${fmtDate(c.updated_at)}`),
        h("button", { class: "btn ghost small del", type: "button", title: "Delete conversation", "aria-label": `Delete ${c.title}`,
          onclick: async () => {
            if (!confirm(`Delete "${c.title}"? This cannot be undone.`)) return;
            await api(`/api/conversations/${c.id}`, { method: "DELETE" });
            if (c.id === current) open(null);
            refresh();
          } }, "×")))
        : [h("li", { class: "muted small" }, "No conversations yet.")]));
    } catch (ex) {
      list.replaceChildren(h("li", { class: "error-text" }, ex.message));
    }
  }

  function open(id) {
    current = id;
    history.replaceState(null, "", id ? `?c=${id}` : location.pathname);
    root.dataset.ready = "";
    chatPanel(root, { conversationId: id, onChange: (cid) => { current = cid; history.replaceState(null, "", `?c=${cid}`); refresh(); } });
    refresh();
  }

  $("#new-conv").addEventListener("click", () => open(null));
  open(current);
}

function initMemory() {
  const list = $("#mem-list"), error = $("#mem-error"), clear = $("#mem-clear");
  async function load() {
    const { items, limit } = await api("/api/memory");
    clear.hidden = !items.length;
    list.replaceChildren(...(items.length ? items.map((m) => h("li", {},
      h("span", {}, m.text), " ",
      h("span", { class: "muted small" }, `${m.source === "user" ? "added by you" : "saved by the assistant"} · ${m.created_at.slice(0, 10)}`), " ",
      h("button", { class: "linkish", type: "button", onclick: async () => {
        await api(`/api/memory/${m.id}`, { method: "DELETE" }); load();
      } }, "Delete")))
      : [h("li", { class: "muted small" }, `Nothing remembered yet (up to ${limit} items). Say "remember that ..." in a conversation, or add one here.`)]));
  }
  $("#mem-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    error.textContent = "";
    try {
      await api("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("#mem-text").value }) });
      $("#mem-text").value = "";
      load();
    } catch (err) {
      error.textContent = err.message;
    }
  });
  clear.addEventListener("click", async () => {
    if (!window.confirm("Delete everything in your memory? This cannot be undone.")) return;
    await api("/api/memory", { method: "DELETE" });
    load();
  });
  load().catch((e) => { error.textContent = e.message; });
}

function initTraces() {
  const root = $("#trace-root"), body = $("#trace-body");
  const rid = root.dataset.requestId;
  const ms = (v) => (v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${v} ms`);
  const usd = (v) => (v == null ? "–" : `$${v < 0.01 ? v.toFixed(5) : v.toFixed(3)}`);
  const KEY_ATTRS = ["model", "prompt_version", "input_tokens", "output_tokens", "cost_usd", "retrieval_mode",
    "candidates", "threshold", "fallback", "used", "error", "chat_error", "http_status", "submission_status"];

  async function list() {
    const { items } = await api("/api/traces");
    body.replaceChildren(items.length ? h("table", { class: "queue small" },
      h("thead", {}, h("tr", {}, ["When", "Kind", "Subject", "Status", "Time", "Tokens in/out", "Cost", "Errors", "Fallbacks"].map((t) => h("th", {}, t)))),
      h("tbody", {}, items.map((t) => h("tr", {},
        h("td", { class: "nowrap" }, h("a", { href: `/traces/${t.request_id}` }, new Date(t.started_at * 1000).toLocaleString())),
        h("td", {}, t.kind), h("td", {}, t.subject || "–"),
        h("td", {}, h("span", { class: `badge ${t.status === "ok" ? "status-ready" : "status-failed"}` }, t.status)),
        h("td", {}, ms(t.duration_ms)), h("td", {}, `${t.input_tokens || 0} / ${t.output_tokens || 0}`),
        h("td", {}, usd(t.cost_usd)), h("td", {}, t.errors || 0), h("td", {}, t.fallbacks || 0)))))
      : h("p", { class: "muted" }, "No traces yet."));
  }

  async function one() {
    const t = await api(`/api/traces/${encodeURIComponent(rid)}`);
    const t0 = Math.min(...t.spans.map((s) => s.start));
    const total = Math.max(t.duration_ms || 1, ...t.spans.map((s) => (s.start - t0) * 1000 + s.duration_ms));
    const depth = {};
    const byId = Object.fromEntries(t.spans.map((s) => [s.id, s]));
    const level = (s) => (depth[s.id] ??= s.parent_id && byId[s.parent_id] ? level(byId[s.parent_id]) + 1 : 0);
    // Children directly after their parent, in start order.
    const kids = {};
    t.spans.forEach((s) => { (kids[s.parent_id || ""] ??= []).push(s); });
    const ordered = [];
    const walk = (pid) => (kids[pid] || []).sort((a, b) => a.start - b.start).forEach((s) => { ordered.push(s); walk(s.id); });
    walk("");
    t.spans.filter((s) => !ordered.includes(s)).forEach((s) => ordered.push(s));
    body.replaceChildren(
      h("dl", { class: "facts" },
        h("dt", {}, "Request id"), h("dd", {}, h("code", {}, t.request_id)),
        h("dt", {}, "Kind"), h("dd", {}, t.kind, t.subject ? ` · ${t.subject}` : ""),
        h("dt", {}, "Status"), h("dd", {}, h("span", { class: `badge ${t.status === "ok" ? "status-ready" : "status-failed"}` }, t.status)),
        h("dt", {}, "Duration"), h("dd", {}, ms(t.duration_ms)),
        h("dt", {}, "Tokens"), h("dd", {}, `${t.input_tokens || 0} in / ${t.output_tokens || 0} out`),
        h("dt", {}, "Estimated cost"), h("dd", {}, usd(t.cost_usd), h("span", { class: "muted small" }, " (list prices; estimate)")),
        h("dt", {}, "Errors / fallbacks"), h("dd", {}, `${t.errors || 0} / ${t.fallbacks || 0}`),
        t.parent_request_id ? [h("dt", {}, "Started by"), h("dd", {}, h("a", { href: `/traces/${t.parent_request_id}` }, t.parent_request_id))] : null,
        t.children.length ? [h("dt", {}, "Started"), h("dd", {}, t.children.map((c) => h("div", {}, h("a", { href: `/traces/${c.request_id}` }, `${c.kind} ${c.subject || ""}`), ` (${c.status})`)))] : null),
      h("ol", { class: "spans" }, ordered.map((s) => {
        const left = ((s.start - t0) * 1000 / total) * 100, width = Math.max(0.5, (s.duration_ms / total) * 100);
        const key = KEY_ATTRS.filter((k) => s.attrs[k] !== undefined && s.attrs[k] !== null)
          .map((k) => `${k}=${typeof s.attrs[k] === "object" ? JSON.stringify(s.attrs[k]) : s.attrs[k]}`);
        return h("li", { class: `span span-${s.kind} ${s.status === "error" ? "span-error" : ""} ${s.attrs.fallback ? "span-fallback" : ""}` },
          h("details", {},
            h("summary", {},
              h("span", { class: "span-name", style: `padding-left:${level(s) * 16}px` }, h("span", { class: "chip" }, s.kind), " ", s.name),
              h("span", { class: "span-bar" }, h("span", { style: `left:${left}%;width:${width}%` })),
              h("span", { class: "muted small span-ms" }, ms(s.duration_ms)),
              key.length ? h("div", { class: "muted small span-key", style: `padding-left:${level(s) * 16}px` }, key.join(" · ")) : null),
            h("pre", {}, JSON.stringify(s.attrs, null, 2))));
      })));
  }
  (rid ? one() : list()).catch((e) => body.replaceChildren(h("p", { class: "error-text" }, e.message)));
}

const page = document.body.dataset.page;
if (page === "submit") initSubmit();
if (page === "result") initResult();
if (page === "queue") initQueue();
if (page === "knowledge") initKnowledge();
if (page === "ask") initAsk();
if (page === "memory") initMemory();
if (page === "traces") initTraces();
if (page !== "queue" && page !== "login") refreshNavCount();

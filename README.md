# Property Triage

Submit a property description and photos; an AI agent (Claude on Amazon Bedrock, with tools and a knowledge base) drafts a structured
triage (facts, defects with evidence, risks, missing information) and routes anything uncertain to a
human review queue. Team members can then ask follow-up questions in a chat that cites its sources.

**Final project additions** (on top of the second project):

| Improvement | Where |
| --- | --- |
| Users and roles (session login, reviewers), private conversations | `auth.py`, `db.py` |
| Chat over the knowledge base and a property's triage, with checked citations | `chat.py`, `/ask`, result page |
| Document ingestion: PDF / DOCX / Markdown upload, labelling with Haiku, versioning, re-embedding only what changed | `extract.py`, `labeler.py`, `ingest.py`, `docstore.py`, `/knowledge` |
| Reranking: cosine top 20, then Bedrock Rerank, threshold and 2 passages per document, cosine fallback | `rerank.py` |
| Context and memory: 12k-token budget with CountTokens, summaries of older turns, per-user memory | `context.py`, `/memory` |
| Observability: request ids, spans with tokens and cost, redacted JSON logs, trace viewer | `observability.py`, `/traces` |
| Evaluation: 24 RAG/chat cases, baseline vs improved | `eval/run_rag_eval.py`, [EVALUATION.md](EVALUATION.md) |

## Pages

| URL | What |
| --- | --- |
| `/` | New submission form (address, postcode, description, up to 5 photos) |
| `/s/<id>` | Result: status banner, summary, defects with photo evidence, risks, missing info, reviewer decision |
| `/queue` | Review queue with status filters |
| `/knowledge` | Knowledge base: documents with labels, versions and status; upload / replace / edit / archive / delete (reviewers); a search box showing the reranked selection and near misses |
| `/ask` | Chat with the knowledge base; conversations are private to their owner |
| `/memory` | My memory: preferences and facts the assistant uses for you; add, delete, clear |
| `/traces`, `/traces/<id>` | Recent traces and one trace's span tree (timings, tokens, cost, sources, errors, fallbacks) |
| `/login` | Session login (HTTP Basic still works for scripts) |

## API

| Method | Path | |
| --- | --- | --- |
| POST | `/api/submissions` | multipart: `address`, `postcode`, `description`, `photos[]` → `202 {id}` |
| GET | `/api/submissions?status=` | list + counts per status |
| GET | `/api/submissions/<id>` | submission, result, review reasons |
| GET | `/api/submissions/<id>/photos/<n>` | photo (local file, or redirect to presigned S3 URL) |
| POST | `/api/submissions/<id>/retry` | re-run a failed triage |
| POST | `/api/submissions/<id>/decision` | `{decision: approved|rejected|pending, note}` |
| DELETE | `/api/submissions/<id>` | delete submission and its photos |
| GET | `/api/knowledge` | knowledge documents and passages |
| GET | `/api/knowledge/search?q=&category=&tag=` | the selection the agent would get (reranked), then near misses, with both scores |
| GET, POST | `/api/documents` | list documents / upload one (reviewers): multipart `file` → `202`, or `200 {duplicate}` |
| GET, PATCH, DELETE | `/api/documents/<id>` | document with versions / edit labels or title / delete |
| POST | `/api/documents/<id>/versions` | upload a new version (unchanged passages reuse their embeddings) |
| POST | `/api/documents/<id>/archive`, `/restore` | take out of / back into retrieval |
| GET | `/api/documents/<id>/versions/<n>/markdown`, `/metadata`, `/original` | stored files of a version |
| GET, POST | `/api/conversations` | my conversations / start one (`submission_id` for a case chat) |
| POST | `/api/conversations/<id>/messages` | ask; the reply has citations, notes, trace and `request_id` |
| GET, POST, DELETE | `/api/memory`, `/api/memory/<id>` | my memory items |
| GET | `/api/traces`, `/api/traces/<request_id>` | traces I may see (mine; reviewers also triage and ingestion) |

## Code layout

| File | Role |
| --- | --- |
| `app.py` | Flask routes, upload handling, background job pool |
| `schemas.py` | Input validation and the `TriageResult` output schema (Pydantic) |
| `photos.py` | Image validation, EXIF/GPS stripping, resizing |
| `triage.py` | Agent loop (Converse tool use), validation + retry, grounding checks, review rules, trace |
| `tools.py` | Agent tools: `analyze_photo`, `check_flood_risk`, `estimate_repair_cost` (+ `submit_triage` spec) |
| `mock_bedrock.py` | Scripted stand-in for Bedrock (`TRIAGE_MODE=mock`) with `[test:...]` failure triggers |
| `knowledge/repair_costs.json` | Indicative repair cost ranges used by `estimate_repair_cost` |
| `kb.py` | Knowledge index: current, non-archived chunks and their Titan vectors in one numpy matrix; cosine search with category/tag filters |
| `rerank.py` | Candidates -> Bedrock Rerank (Cohere 3.5, then Amazon Rerank) -> threshold + per-document cap; cosine fallback |
| `extract.py`, `labeler.py`, `ingest.py`, `docstore.py` | Ingestion: extract (PDF/DOCX/MD) -> label (Haiku, fixed taxonomy) -> chunk -> embed (reuse by hash); documents, versions, chunks, embeddings |
| `chat.py`, `context.py` | Chat agent loop with the `answer` and `remember_preference` tools; context builder (budget, CountTokens, summaries, memory) |
| `auth.py` | Users from `APP_USERS` (or a secret), scrypt hashes, session login, lockout |
| `observability.py` | Request ids, spans, cost estimates, log redaction |
| `knowledge/seed/` | Seed documents (PDF, DOCX, Markdown) ingested into an empty database |
| `knowledge/docs/*.md` | Source text of the seed documents (`tools/make_kb_seed.py` builds `knowledge/seed`) |
| `demo/` | Gas safety booking policy v1 and v2 (DOCX) for the document-update demo (`tools/make_demo_docs.py`) |
| `prompts.py` | Versioned triage prompts (`PROMPT_VERSION` is stored with every result) |
| `db.py` | SQLite: users, submissions, photos, conversations, messages, memories, traces, spans |
| `storage.py` | Photo and document storage: local disk or S3 (`S3_BUCKET`) |

## How a triage runs (agent)

1. The agent model gets the address, postcode and description (no images) plus four tools.
2. Turn 1: it calls `analyze_photo` for every photo (a separate vision call per photo, run in parallel)
   and `check_flood_risk` if there is a postcode (postcodes.io -> Environment Agency flood API).
3. Turn 2: `estimate_repair_cost` for each medium/high defect and `search_knowledge_base` for each
   defect/risk type and applicable compliance item (gas, EICR, EPC, alarms, flood).
4. Final turn: `submit_triage` with the structured result, validated against `TriageResult`.

Guard rails: a tool call is required every turn; at most `AGENT_MAX_STEPS` turns (last one forces
`submit_triage`); invalid answers are returned to the model as tool errors (max 2); submitting before
analysing all photos is refused once; tool failures are reported to the model, which carries on.

After the loop, **grounding checks** compare the answer with what the tools actually returned:
photo evidence must come from an analysed photo, costs must match the cost tool (fixed or removed
otherwise), a photo the vision model says is not a property overrides `photos_relevant`, and flood
findings must appear as a risk. Anything fixed or doubtful, plus low confidence, high-severity
defects, tool failures and missing information, puts the result in **Needs review** with reasons.

Every step (model turns, tool inputs/outputs, timings) is saved and shown on the result page under
"How the AI reached this".

### Mock mode test triggers

With `TRIAGE_MODE=mock`, put one of these in a description to force a failure path:
`[test:invalid]`, `[test:skip-photos]`, `[test:fake-cost]`, `[test:not-property]`,
`[test:photo-error]`, `[test:model-error]`, `[test:no-finish]`, `[test:fake-citation]`,
`[test:bad-quote]`, `[test:no-search]` (see `mock_bedrock.py`). Mock mode uses a local hashing
embedder instead of Titan.
Tools other than the model (flood API, cost table) run for real in mock mode.

## Grounded answers (RAG)

`knowledge/docs/` holds ten short documents (damp and mould, HHSRS / Awaab's Law, gas safety, EICR,
smoke/CO alarms, EPC/MEES, cracks, flood risk, older-property hazards, internal triage policy).
Each `##` section is one passage with a citable id like `gas-safety#2`. Passages are embedded with
Amazon Titan Text Embeddings v2 (512 dims) and kept in SQLite; search is a cosine-similarity dot
product in numpy (38 passages - a vector database would be overkill and OpenSearch Serverless has a
high monthly minimum). The index rebuilds automatically when documents change.

Only passages scoring >= 0.22 are returned to the agent (tuned on sample queries: relevant 0.38-0.80,
unrelated ~0.14). If nothing passes, the tool says so and the agent must record the gap in
`missing_info` instead of answering from general knowledge.

Citation checks after the agent finishes: each citation must be a passage the agent actually
retrieved, and its quote must appear verbatim in that passage (whitespace/quote-mark insensitive,
`...` allowed); otherwise it is removed and the reason shown. Medium/high findings without a
supporting source, or a run that never searched, go to review.

**The knowledge documents are short summaries written for this project from the cited official
pages, not the pages themselves.** They were checked against those pages on 10 November 2026 and
corrected; for example, the HHSRS has had 21 hazards since June 2026, Awaab's Law phase 2 starts on
30 November 2026, and the EPC C deadline for private lets is 1 October 2030. Re-check them when
the rules change.

## Run locally

Needs Python 3.12. Without AWS credentials, use mock mode:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:TRIAGE_MODE = "mock"; python app.py          # http://127.0.0.1:5000
```

With AWS credentials (`aws configure`) and Bedrock model access, leave `TRIAGE_MODE` unset.
With Docker: `docker compose -f docker-compose.yml -f docker-compose.local.yml up --build`.

## Deploy to AWS

**As deployed:** one EC2 instance built in the console. Run `python infra/ops.py package`, copy
`dist/` and your `vm.env` with `scp`, then run `sudo bash vm-setup.sh` on the instance. S3 holds
photos, knowledge documents and backups, CloudWatch holds the logs, and an IAM role gives access.
See DEPLOY.md, "Manual VM route".

**Alternative:** one CloudFormation stack (`infra/triage-stack.yaml`) plus
`python infra/ops.py deploy`, for accounts that allow CloudFormation.

Step-by-step instructions, costs and clean-up are in [DEPLOY.md](DEPLOY.md). The diagram and
technology choices are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Tests and evaluation

```powershell
pip install -r requirements-dev.txt
python -m pytest -q                              # 173 offline tests (mock model, no network)
python eval/run_rag_eval.py --compare --mock     # RAG/chat harness check, no AWS cost
python eval/run_rag_eval.py --compare            # 24 RAG/chat cases, baseline vs improved, real Bedrock
python eval/run_eval.py --mock                   # triage harness check
python eval/run_eval.py                          # 16 labelled triage cases on real Bedrock (regression suite)
```

See [EVALUATION.md](EVALUATION.md) for the method, results, prompt history and known limitations.

## Configuration

`AWS_REGION` (us-east-1), `BEDROCK_MODEL_ID` (agent model, default Claude Haiku 4.5), `PHOTO_MODEL_ID` (vision model for
`analyze_photo`; defaults to `BEDROCK_MODEL_ID` - a smaller Claude model here cuts cost),
`AGENT_MAX_STEPS` (8), `EMBED_MODEL_ID` (amazon.titan-embed-text-v2:0), `KB_DOCS_DIR`, `MAX_TOKENS` (4096), `TEMPERATURE` (0.2),
`DB_PATH` (`./data/triage.db`, `/data/triage.db` in Docker), `S3_BUCKET`, `S3_PREFIX` (uploads),
`TRIAGE_MODE` (`mock`), `TRIAGE_WORKERS` (2), `LOG_LEVEL` (INFO), `PROMPT_CACHE` (on),
`KB_S3_PREFIX` (load knowledge documents from S3).

Users and login (see `auth.py`): `APP_USERS` (`alice=pw;bob=pw`, or JSON), `APP_USERS_SECRET_ARN` or
`APP_USERS_SSM_PARAM` (the same list from a managed secret), `APP_ADMINS` (reviewers who see every submission),
`SECRET_KEY` (session signing; default: a random key kept on the data volume), `SESSION_HOURS` (12),
`SESSION_COOKIE_SECURE` (set when served over HTTPS). The second project's single login
(`APP_PASSWORD[_SECRET_ARN|_SSM_PARAM]`, user `APP_USER`=triage) still works and becomes an admin. With no users
configured the app runs open as a built-in `local` admin (local development only).

Chat: `CHAT_MAX_STEPS` (5), `CHAT_MAX_TOKENS` (2048), `MEMORY_ENABLED` (on).
Context: `CONTEXT_BUDGET` (12000), `CONTEXT_RESPONSE_RESERVE` (2000), `CONTEXT_EVIDENCE_RESERVE` (3000),
`SUMMARY_TRIGGER_TOKENS` (6000), `SUMMARY_KEEP_RECENT_TOKENS` (2500), `COUNT_TOKENS` (on).
Reranking: `RERANK_ENABLED` (on), `RERANK_MODEL_IDS` (`cohere.rerank-v3-5:0,amazon.rerank-v1:0`),
`RERANK_REGION` (us-west-2), `RERANK_CANDIDATES` (20), `RERANK_TIMEOUT` (4 s), `RERANK_MAX_PER_DOC` (2),
`RERANK_MIN_SCORE` (overrides the per-model floor).

Knowledge base: documents are uploaded on the Knowledge page (admins) and ingested in the background
(`ingest.py`: extract -> label -> chunk -> embed). A fresh database ingests `knowledge/seed` (PDF, DOCX and
Markdown generated from `knowledge/docs` by `tools/make_kb_seed.py`). `KB_SEED_DIR` overrides the seed folder;
with `KB_S3_PREFIX` + `S3_BUCKET` the seed files come from S3.

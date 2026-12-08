# Property Triage

Submit a property description and photos; an AI agent (Claude on Amazon Bedrock, with tools and a knowledge base) drafts a structured
triage (facts, defects with evidence, risks, missing information) and routes anything uncertain to a
human review queue.

## Pages

| URL | What |
| --- | --- |
| `/` | New submission form (address, postcode, description, up to 5 photos) |
| `/s/<id>` | Result: status banner, summary, defects with photo evidence, risks, missing info, reviewer decision |
| `/queue` | Review queue with status filters |
| `/knowledge` | Knowledge base documents + a search box showing what retrieval returns |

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
| GET | `/api/knowledge/search?q=` | top passages with similarity scores |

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
| `kb.py` | Knowledge base: chunking, Titan embeddings, SQLite vector store, cosine search (`python kb.py build`, `python kb.py search "..."`) |
| `knowledge/docs/*.md` | Knowledge base documents (one passage per `##` section) |
| `prompts.py` | Versioned prompts (`PROMPT_VERSION` is stored with every result) |
| `db.py` | SQLite tables `submissions` and `photos` |
| `storage.py` | Photo storage: local disk or S3 (`S3_BUCKET`) |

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
python -m pytest -q                              # 79 offline tests (mock model, no network)
python eval/run_eval.py --mock                   # check the evaluation harness, no AWS cost
python eval/run_eval.py --prompt v2 --prompt v3  # 16 labelled cases on real Bedrock, compares prompts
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

Chat: `CHAT_MAX_STEPS` (5), `CHAT_HISTORY_MESSAGES` (10), `CHAT_MAX_TOKENS` (2048).

Knowledge base: documents are uploaded on the Knowledge page (admins) and ingested in the background
(`ingest.py`: extract -> label -> chunk -> embed). A fresh database ingests `knowledge/seed` (PDF, DOCX and
Markdown generated from `knowledge/docs` by `tools/make_kb_seed.py`). `KB_SEED_DIR` overrides the seed folder;
with `KB_S3_PREFIX` + `S3_BUCKET` the seed files come from S3.

# Architecture

This is the deployment that is running for the coursework: one EC2 instance in a shared AWS
account, built by hand in the console (the "Manual VM route" in [DEPLOY.md](DEPLOY.md)). A
one-template CloudFormation version of the same design is in `infra/triage-stack.yaml` (see
[the alternative](#alternative-cloudformation-stack) below).

```mermaid
flowchart LR
    user([Reviewer's browser<br/>allowed IP only]) -- "HTTP :80 + login" --> sg
    dev([Developer PC<br/>ops.py package + scp/ssh]) -- "SSH :22, key pair" --> sg

    subgraph aws [AWS account - us-east-1]
        subgraph vpc [Default VPC]
            sg{{Security group<br/>80 + 22 from one IP only}} --> ec2
            subgraph ec2 [EC2 t4g.small - Amazon Linux 2023 ARM]
                subgraph docker [Docker container - Flask + gunicorn]
                    ui[Frontend<br/>submit / result / queue / knowledge pages]
                    api[REST API<br/>validation, review decisions]
                    agent[Triage agent loop<br/>tool use, grounding checks,<br/>review rules]
                    kbmod[Knowledge index<br/>numpy cosine search]
                end
                sqlite[(SQLite in Docker volume<br/>submissions, results,<br/>traces, vectors)]
                envf[/env file, root-only<br/>settings + login password/]
                timer[[systemd timer<br/>daily backup]]
            end
        end

        bedrock[[Amazon Bedrock<br/>Claude Haiku 4.5 - agent + photo analysis<br/>Titan Text Embeddings v2]]
        s3[(S3 bucket - private, SSE-S3<br/>uploads/ knowledge/docs/ backups/)]
        cw[[CloudWatch Logs<br/>/property-triage/markallington<br/>14-day retention]]
        iam[/IAM role triage-ec2-role<br/>Bedrock + this bucket + this log group/]
    end

    ext[(postcodes.io +<br/>Environment Agency<br/>flood API)]

    ui --> api --> agent
    agent -- "Converse + tools" --> bedrock
    kbmod -- "embed" --> bedrock
    agent --> kbmod
    api <--> sqlite
    agent <--> sqlite
    api -- "photos, 5-min presigned URLs" --> s3
    kbmod -- "sync docs at start-up" --> s3
    timer -- "SQLite copy" --> s3
    agent -- "check_flood_risk (HTTPS)" --> ext
    docker -- "awslogs driver" --> cw
    envf -. "read at start-up" .-> docker
    iam -. "credentials via IMDSv2 (hop limit 2)" .- ec2
```

## Final project: ingestion, retrieval, memory and tracing

```mermaid
flowchart TB
    subgraph ingest [Ingestion - background job, ingest.py]
        up([Reviewer uploads PDF / DOCX / MD<br/>or a new version]) --> hash{Same file hash<br/>as current version?}
        hash -- yes --> dup[200 duplicate<br/>nothing re-processed]
        hash -- no --> ext[extract.py<br/>text + headings]
        ext --> lab[labeler.py<br/>Haiku: category, tags,<br/>fixed taxonomy]
        lab --> chunk[Chunk by heading<br/>content hash per chunk]
        chunk --> emb{Chunk hash<br/>already embedded?}
        emb -- yes --> reuse[Reuse vector]
        emb -- no --> titan[Titan v2 embed]
        reuse --> cur[Mark version current<br/>old version kept, not retrieved]
        titan --> cur
    end

    subgraph ask [Chat request - chat.py]
        q([Question]) --> ctx[context.py builder<br/>budget 12k: system + tools,<br/>memory, summary, recent turns, evidence]
        mem[(Memories<br/>per user)] --> ctx
        summ[(Conversation summary<br/>of older turns, Haiku)] --> ctx
        ctx -- CountTokens --> ctx
        ctx --> agent[Haiku agent loop<br/>search_knowledge_base,<br/>remember_preference, answer]
        agent --> ret[kb.py cosine top 20<br/>+ category / tag filter]
        ret --> rr{Bedrock Rerank<br/>us-west-2}
        rr -- ok --> sel[threshold + max 2 per doc<br/>top 5]
        rr -- error / timeout --> fb[cosine fallback<br/>flagged in trace]
        fb --> sel
        sel --> agent
        agent --> chk[Citation checks:<br/>retrieved + verbatim quote]
        chk --> a([Answer with sources,<br/>version numbers, notes])
    end

    cur --> ret
    subgraph obs [observability.py]
        tr[(traces + spans in SQLite<br/>request id, timings, tokens,<br/>cost, sources, errors, fallbacks)]
        logs[[Redacted JSON logs<br/>CloudWatch]]
    end
    ingest -.-> tr
    ask -.-> tr
    tr -.-> logs
    tr --> viewer[/traces viewer<br/>owner or reviewer only/]
```

- **Users and isolation:** every conversation, memory item and submission has an owner. The API
  returns 404 for other people's items; reviewers (`APP_ADMINS`) also see submissions and
  triage/ingestion traces, but never another user's conversations or memory.
- **Rerank models:** Cohere Rerank 3.5 is tried first and Amazon Rerank 1.0 second. In the course
  account Cohere returns 403 (it needs an AWS Marketplace subscription the account does not allow),
  so after the first refusal it is skipped for 15 minutes and Amazon Rerank does the work.
- **Context budget:** system prompt and tools about 2.2k tokens, memory up to 30 items, the
  summary, the most recent turns (2.5k), and 3k reserved for retrieved evidence and 2k for the
  answer. When older turns pass 6k they are summarised by Haiku; the summary is labelled as
  "re-check against the sources" so it never outranks a current document.

## Request flow

1. The reviewer opens the app. The security group only lets in their IP, and every page except
   `/health` needs an HTTP Basic login.
2. **Submit:** the API validates the fields and photos (decode, size, EXIF/GPS strip, resize),
   stores the photos in S3 and a row in SQLite, and starts the triage in a background thread (HTTP 202).
3. **Agent loop** (Bedrock Converse with tool use and prompt caching):
   - `analyze_photo`: a separate vision call per photo, returning structured observations and defects
   - `check_flood_risk`: postcodes.io plus Environment Agency flood areas and live warnings
   - `search_knowledge_base`: Titan embedding of the query, cosine search over 38 passages
   - `estimate_repair_cost`: indicative ranges from a table
   - `submit_triage`: the final answer, validated against a Pydantic schema. It is sent back once
     if photos were not analysed, or if retrieved passages were not cited.
4. **Grounding checks** compare the answer with what the tools returned (photo evidence, costs,
   citations and verbatim quotes, flood findings). **Review rules** then decide *Ready* or
   *Needs review*, with reasons.
5. The result page polls the API. It shows the summary, defects (with photo thumbnails, costs and
   citation markers), risks, missing information, sources and the full agent trace. A reviewer
   approves or rejects.

## Where data lives

| Data | Where | Protection |
| --- | --- | --- |
| Uploaded photos | S3 `uploads/<submission>/<n>.jpg` | Private bucket, SSE-S3, public access blocked; browser gets 5-minute presigned URLs; EXIF/GPS removed before upload |
| Knowledge documents | S3 `knowledge/docs/` (copies also in the image as a fallback) | Same bucket; the index (vectors) is rebuilt in SQLite when the documents change |
| Results, traces, decisions | SQLite in Docker volume `triage-data` on the instance's EBS volume | Daily consistent copy to S3 `backups/` |
| Logs | CloudWatch Logs, one JSON line per triage plus access logs | 14-day retention |
| Login password | `/opt/triage/env` on the instance | Root-only (mode 600); not in code, image, S3 or git (see limitations) |

## Technology choices

| Choice | Why |
| --- | --- |
| **Python 3.12 + Flask + gunicorn** | Small, readable API and server-rendered pages; one process holds the background job pool and SQLite safely |
| **Plain HTML/CSS/JS frontend** | No build step; all model text is inserted with `textContent`, so model output cannot inject HTML |
| **Amazon Bedrock, Claude Haiku 4.5** | Tool use and vision in one API with IAM auth (no API keys). Haiku passed the full evaluation at about $0.02 and 15 s per triage, against about $0.40 and 77 s for Opus (EVALUATION.md) |
| **Agent loop in code (no n8n)** | Full control over validation, retries, step limit, parallel tools and the audit trace |
| **Titan Text Embeddings v2 + numpy + SQLite** | 38 passages fit in memory; a vector database (e.g. OpenSearch Serverless) would add a large monthly floor for no benefit |
| **Pydantic** | One schema drives input validation, the model's tool schema and output validation |
| **EC2 + Docker** | Cheapest always-on option that fits SQLite and background threads; the image is built on the instance, so no registry is needed |
| **S3, CloudWatch, IAM role** | Durable photo, knowledge and backup storage; central logs; no access keys on the instance |

## Security summary

- **Network:** inbound HTTP (80) and SSH (22) from one IP only, and SSH needs the key pair.
  IMDSv2 is required. Outbound traffic is HTTPS to AWS APIs and the flood APIs.
- **Identity:** the instance role can only invoke Claude and Titan models, use its own bucket and
  write to its own log group. It cannot read logs or touch other resources.
- **Data:** S3 is private and encrypted, and photo EXIF/GPS is removed on upload.
- **Application:**
  - login on every route except `/health`;
  - uploads validated by decoding them;
  - model output is schema-validated and grounded;
  - the description is treated as untrusted (prompt-injection case in the evaluation).
- **Known gaps:**
  - No HTTPS.
  - The password is not in a managed secret store, because the shared account denies the
    student login `secretsmanager:CreateSecret` and Parameter Store. The app supports both
    (`APP_PASSWORD_SECRET_ARN`, `APP_PASSWORD_SSM_PARAM`).
  - SSH is used for deployment, where Session Manager would avoid opening port 22.

## Alternative: CloudFormation stack

`infra/triage-stack.yaml` builds the same design in one step for an account where you may use
CloudFormation. It closes the gaps above:

- a generated Secrets Manager password;
- no SSH port (deploy and shell through Systems Manager, `infra/ops.py deploy`);
- an encrypted root volume set in the template;
- an HTTPS-only bucket policy and lifecycle rules;
- one-click clean-up.

It was linted, but not deployed, because the coursework account does not allow CloudFormation.

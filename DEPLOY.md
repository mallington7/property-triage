# Deploying to AWS

There are two ways to deploy:

- **[Manual VM route](#alternative-manual-vm-route-no-cloudformation): this is what is deployed
  for the coursework.** One EC2 instance plus S3, CloudWatch and an IAM role, created in the
  console, with code shipped by `infra/ops.py package` + `scp` + `vm-setup.sh`. Its cost and
  clean-up are at the end of that section.
- **CloudFormation stack** (sections 1-2 and the cost and clean-up sections below): everything in
  one template, [`infra/triage-stack.yaml`](infra/triage-stack.yaml), operated with
  [`infra/ops.py`](infra/ops.py). Use it where your login may use CloudFormation.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the diagram and why each service was chosen.

## What the stack creates

| Role | Resource | Notes |
| --- | --- | --- |
| Hosting | EC2 `t4g.micro` (Graviton/ARM, Amazon Linux 2023) running the Docker container | Frontend and API are served by the same Flask app on port 80 |
| Storage | S3 bucket: `uploads/` (photos), `knowledge/docs/` (RAG documents), `releases/` (code), `backups/` (daily SQLite copy, kept 30 days) | Private, encrypted (SSE-S3), public access blocked, HTTPS-only bucket policy |
| Storage | SQLite on the instance's encrypted EBS volume (Docker volume `triage-data`) | Submissions, results, traces, knowledge index |
| Access | Instance role: Bedrock invoke (Claude + Titan only), its own bucket, its own log group, its own secret; SSM for management | No access keys on the instance |
| Access | Deploy policy attached to your IAM user: upload to the bucket, run the deploy command on this instance, read its logs | Scoped to this stack's resources |
| Network | Security group: HTTP (80) from **one IP range** only; **no SSH port** (shell via Session Manager) | IMDSv2 required |
| Secrets | Login password generated in Secrets Manager; the app reads it at start-up | Never in code, image or user data |
| Logs | Container logs -> CloudWatch Logs group `/property-triage/<stack>`, 14-day retention | Includes one JSON line per triage (status, steps, tokens, latency) |

## 1. Create the stack (AWS console, once)

1. Region **US East (N. Virginia) us-east-1**. Find your IP: <https://checkip.amazonaws.com>.
2. CloudFormation -> **Create stack** -> *With new resources* -> **Upload a template file** -> `infra/triage-stack.yaml`.
3. Stack name `property-triage`. Parameters:
   - `AllowedCidr`: your IP followed by `/32`
   - `DeployUserName`: the IAM user your AWS CLI uses (e.g. `triage-dev-markallington`)
   - leave the rest as defaults.
4. Tick **"I acknowledge that AWS CloudFormation might create IAM resources"** and create. ~3 minutes.

The IAM user that creates the stack needs rights to create EC2, S3, IAM roles/policies, Logs and
Secrets Manager resources (an administrator). The deploy user itself only needs the policy the
stack attaches, plus Bedrock invoke for local development.

## 2. Deploy the code (from this folder)

```powershell
.venv\Scripts\python infra\ops.py deploy     # zip -> S3, sync knowledge docs, build + restart via SSM
.venv\Scripts\python infra\ops.py smoke      # health, login checks, one real triage end to end
```

Open the `AppUrl` stack output. Log in as user **triage**; the password is in Secrets Manager
(stack output `SecretArn` -> *Retrieve secret value*) or `python infra\ops.py password`.

Re-run `deploy` after any code or knowledge-document change. On first boot the instance also
deploys by itself as soon as a release appears in S3.

## Alternative: manual VM route (no CloudFormation)

Use this when your console login cannot use CloudFormation, for example in a shared or tutor
account. The app is the same Docker container on one EC2 instance; you create each piece in the
console. Skip any optional step your account doesn't allow; the app still works.

1. **Instance role** (IAM -> Roles -> *Create role* -> AWS service **EC2**, no managed policies,
   name `triage-ec2-role`; then *Add permissions -> Create inline policy -> JSON* and paste
   [`infra/vm-role-policy.json`](infra/vm-role-policy.json), with `BUCKET-NAME` replaced, or that
   statement removed if you have no bucket). If you can't create roles, put the deploy user's
   access keys in `vm.env` instead. That is weaker: the keys sit on the VM.
2. An **S3 bucket** (private, SSE-S3) and a CloudWatch **log group** (14-day retention), plus a
   second inline policy on the role from [`infra/vm-role-policy-storage.json`](infra/vm-role-policy-storage.json)
   that allows only that bucket and that log group (replace `ACCOUNT_ID` and the names with
   yours). Set `S3_BUCKET`, `S3_PREFIX`, `KB_S3_PREFIX` and
   `LOG_GROUP` in `vm.env`; `vm-setup.sh` then syncs the knowledge docs to S3 and installs a daily
   SQLite backup to `s3://<bucket>/backups/` (systemd timer).
   For the user list, use a Secrets Manager secret (`APP_USERS_SECRET_ARN`) or a Parameter
   Store SecureString (`APP_USERS_SSM_PARAM`) if your account allows it, and grant the role
   `secretsmanager:GetSecretValue` / `ssm:GetParameter` on just that item. Otherwise use `APP_USERS`
   (and `APP_ADMINS` for reviewers):
   it then lives only in `/opt/triage/env` on the VM (root-only, mode 600) and in your git-ignored
   `dist/vm.env`.

   *As deployed for the coursework (shared tutor account):* bucket `property-triage-markallington-ACCOUNT_ID`,
   log group `/property-triage/markallington`, role `triage-ec2-role-markallington`. The account
   denies `secretsmanager:CreateSecret` and `ssm:DescribeParameters`/`PutParameter` to the student
   login, so the password uses the `APP_PASSWORD` fallback. This is a known limitation; the code
   supports both managed options.
3. **Key pair**: EC2 -> Key pairs -> *Create* (`triage-key`, .pem). Keep the file private.
4. **Launch instance**: Amazon Linux 2023, **64-bit (Arm)**, `t4g.small` (or `t4g.micro`, which is
   slower to build), key pair `triage-key`.
   - *Network*: a new security group with **SSH 22** and **HTTP 80**, both from **My IP** only.
   - *Storage*: 16 GiB gp3, encrypted.
   - *Advanced details*: IAM instance profile `triage-ec2-role`; metadata **IMDSv2 required**,
     **hop limit 2**, which the container needs to reach the role's credentials.
5. **Package** on your PC: `python infra\ops.py package`, then copy `infra\vm.env.example` to
   `dist\vm.env` and fill it in. `vm.env` is ignored by git.
6. **Copy and install** (Windows has `scp` and `ssh` built in; use the instance's public IP):
   ```powershell
   scp -i triage-key.pem dist\app.zip dist\vm-setup.sh dist\vm.env ec2-user@<public-ip>:~
   ssh -i triage-key.pem ec2-user@<public-ip> "sudo bash vm-setup.sh"
   ```
   The script installs Docker, adds swap, builds the image on the VM, starts the container on port
   80 with `--restart unless-stopped`, and checks `/health`. To update, re-run steps 5–6.
7. Open `http://<public-ip>/` and log in as `triage`.

**Cost of the deployed VM** (us-east-1 on-demand list prices; check the AWS pricing pages):

| Item | Approx. monthly |
| --- | --- |
| EC2 t4g.small (~$0.0168/h) | ~$12.30 |
| Public IPv4 address (~$0.005/h) | ~$3.65 |
| EBS gp3 16 GB | ~$1.30 |
| S3, CloudWatch Logs | < $0.50 at coursework volumes |
| **Fixed total** | **~$18 / month** (~$0.60 / day) |
| Bedrock per triage (Haiku 4.5, measured) | ~$0.02 |

**Per-request costs added by the final project** (list prices; measured token counts from the traces):

| Item | Price | Per unit |
| --- | --- | --- |
| Chat answer (Haiku 4.5, $1 / $5 per M tokens in/out, prompt cache on) | ~5-9k input, ~300 output tokens | ~$0.006-0.012 per answer |
| Rerank, Amazon Rerank 1.0 (us-west-2) | $1.00 per 1,000 queries (up to 100 documents each) | **$0.001 per search** |
| Rerank, Cohere Rerank 3.5 (if your account can subscribe) | $2.00 per 1,000 queries | $0.002 per search |
| CountTokens (context builder) | free | - |
| Summary of older turns (Haiku) | ~1-3k tokens | ~$0.002, only when a conversation passes 6k tokens of history |
| Document labelling (Haiku) | ~2k tokens | ~$0.002 per new version |
| Titan v2 embeddings | $0.02 per M tokens | < $0.0001 per document (unchanged chunks are reused) |

An answer usually makes one or two searches, so reranking adds about $0.001-0.002 to a
~$0.01 answer. The live trace viewer shows the estimated cost of each request.

**Extra IAM for reranking and token counting:** add a third inline policy to the role from
[`infra/vm-role-policy-rerank.json`](infra/vm-role-policy-rerank.json) (`bedrock:Rerank`,
`bedrock:InvokeModel` on the two rerank models in us-west-2, `bedrock:CountTokens` on Claude). In the
course account it is `triage-rerank-counttokens-markallington` on `triage-ec2-role-markallington`.
Cohere Rerank also needs an AWS Marketplace subscription (`aws-marketplace:Subscribe`); without
it the app uses Amazon Rerank, and if neither works it falls back to cosine ranking and says so
in the trace.

You can stop the instance between sessions (EC2 -> *Instance state* -> *Stop*) to pay only for
storage and the IP, about $0.15 a day. The public IP changes on restart; the data is kept.

**Clean-up (stops all charges):**

1. EC2 -> terminate the instance; check its volume is deleted (Volumes).
2. EC2 -> delete the key pair and the security group.
3. S3 -> empty, then delete, the bucket.
4. CloudWatch -> delete the log group.
5. IAM -> delete the role, which removes its inline policies.
6. Delete the local `infra/triage-key.pem` and `dist/vm.env`.

## Operating

- Logs: `python infra\ops.py logs -n 100` or CloudWatch -> Log groups -> `/property-triage/property-triage`.
- Shell on the instance: EC2 -> instance -> **Connect** -> *Session Manager* (no SSH key or open port).
- Your IP changed: update the stack (*Update* -> *Use existing template*) with the new `AllowedCidr`.
- Database backup: daily to `s3://<bucket>/backups/`; run now with `sudo systemctl start triage-backup` (Session Manager).

## Cost estimate - CloudFormation stack (us-east-1, on-demand list prices - check the AWS pricing pages)

| Item | Approx. monthly |
| --- | --- |
| EC2 t4g.micro (~$0.0084/h) | ~$6.10 |
| Public IPv4 address (~$0.005/h) | ~$3.65 |
| EBS gp3 16 GB | ~$1.30 |
| Secrets Manager (1 secret) | $0.40 |
| S3, CloudWatch Logs, SSM | < $0.50 at coursework volumes |
| **Fixed total** | **~$12 / month** (~$0.40 / day) |
| Bedrock per triage (Haiku 4.5, measured tokens; assumed $1/$5 per M) | ~$0.02 |
| Titan embeddings (knowledge index, 38 passages) | < $0.01 per rebuild |

Example: running for two weeks with 100 test triages is roughly $6 + $2 = **~$8**. New accounts may
have free-tier credits that cover some of this.

## Clean-up - CloudFormation stack (stop all charges)

1. `python infra\ops.py empty-bucket` (CloudFormation cannot delete a non-empty bucket).
2. CloudFormation -> `property-triage` -> **Delete**. This removes the instance, volume, public IP,
   bucket, log group, secret (after Secrets Manager's recovery window), roles and the deploy policy.
3. IAM -> Users -> your deploy user -> Security credentials -> **delete the access key** (and the
   `bedrock-invoke` inline policy / the user, if no longer needed).
4. Check **Billing -> Bills** the next day for anything left running.

## Security notes and limitations

- **HTTP, not HTTPS.** Traffic is limited to your IP, and the login is HTTP Basic, which is only
  safe on an encrypted connection. For anything beyond a demo, put an Application Load Balancer
  with an ACM certificate (needs a domain) or CloudFront in front, and close port 80 to the world.
- Single instance + SQLite: no high availability; the daily S3 backup is the recovery path.
- Photos are served to the browser through 5-minute presigned S3 URLs; the bucket stays private.

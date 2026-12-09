# Final project demo script (target 6-7 minutes)

App: `http://<instance public IP>/` (the IP changes when the instance restarts; EC2 -> instance ->
Public IPv4). Files to upload are in `demo/`.

## Before recording (10 minutes)

1. **Two ordinary users for the isolation step.** The live app has the reviewer login `triage`.
   Add two users with passwords **you choose**: open the env file on the VM
   ```powershell
   ssh -t -i infra\triage-key.pem ec2-user@<public-ip> "sudo nano /opt/triage/env"
   ```
   add one line `APP_USERS=alice=<password you pick>;bob=<password you pick>`, save, then restart
   with the same settings:
   ```powershell
   ssh -i infra\triage-key.pem ec2-user@<public-ip> "sudo bash vm-setup.sh"
   ```
   `triage` stays the reviewer (admin); alice and bob are ordinary users.
2. Open two browser windows: a normal one logged in as **alice** and a private one logged in as
   **triage**. Keep a third (private) tab for **bob**.
3. On the Knowledge page as `triage`, delete any earlier copy of "Gas safety check booking policy"
   so step 1 starts clean.
4. Have `eval/results/rag-summary.md` and EVALUATION.md section 7 open in VS Code or GitHub.

## Script

| Time | Show | Say (roughly) |
| --- | --- | --- |
| 0:00-0:30 | ARCHITECTURE.md, the second diagram | "The final project adds four things to the triage app: document ingestion, reranked retrieval, conversation memory, and tracing. Everything still runs on one EC2 instance with Bedrock." |
| **1. Upload a DOCX** | | |
| 0:30-1:20 | `triage` -> Knowledge -> Upload `demo/gas-safety-policy-v1.docx`. Watch the status go *processing* -> *ready*. Open the document: category `gas_safety` / `internal_policy`, tags, version 1, passages. | "Reviewers can upload PDF, Word or Markdown. A background job extracts the text, Haiku labels it from a fixed list of categories, it is split by heading and embedded with Titan. The label, status and version are shown." |
| **2. Ask and see reranked sources** | | |
| 1:20-2:10 | `alice` -> Ask -> "How often does a landlord need a gas safety check, and who can do it?" Expand the retrieval note under the answer and the sources. | "Search takes the 20 nearest passages, Bedrock Rerank re-scores them, and we keep the top 5 above a threshold with at most 2 per document. The note shows the rerank and cosine scores, and every citation was checked to be a passage it actually retrieved, with a verbatim quote." |
| **3. Memory follow-up** | | |
| 2:10-2:50 | Same chat: "Please remember that I prefer very short answers." Then **New conversation**: "What are the EICR rules?" Open My memory. | "The assistant saved that as a memory item. A new conversation still uses it: the answer is short. Memory is per user, can be deleted here, and the system will not store passwords or card numbers." |
| **4. Replace the document** | | |
| 2:50-3:40 | `alice`: "Under our booking policy, how far ahead do we book the gas safety engineer?" -> **4 weeks**, cites v1. `triage` -> the document -> Upload new version `demo/gas-safety-policy-v2.docx`. Show version 2 ready, "1 new embedding, N reused". `alice` asks again -> **8 weeks**, cites v2. | "Only the changed passage is re-embedded. The old version is kept for audit but is no longer retrieved, so the answer changes and the citation says version 2." |
| **5. Re-upload, no duplicate** | | |
| 3:40-4:00 | Upload `gas-safety-policy-v2.docx` again as a new version. | "Same file hash: the app says it is a duplicate and processes nothing." |
| **6. User isolation** | | |
| 4:00-4:40 | Copy alice's conversation URL into bob's tab -> not found. Bob's My memory is empty. Bob asks "What does the other user prefer?" | "Conversations and memory belong to one user; another user gets a 404, and their memory never goes into anyone else's context. Reviewers see submissions, but not other people's chats." |
| **7. Trace of a failure** | | |
| 4:40-5:30 | `triage` -> Knowledge -> upload `demo/broken-scan.pdf` -> status *failed* with the reason. Click the trace link -> span tree: extract failed, error shown. Then Traces -> a chat trace: context build, retrieval, rerank, model calls with tokens and cost. | "Every request has an id that is in the logs, the response header and this viewer. The failed ingestion shows which step failed and why, and the app carries on. A chat trace shows the context budget, which passages were picked, rerank latency, and the cost of each model call. If rerank is down the span is red and the answer uses cosine order." |
| **8. Evaluation** | | |
| 5:30-6:30 | `eval/results/rag-summary.md`, then EVALUATION.md section 7 | "24 cases on the same data: Q&A with expected sources, missing information, memory, document updates, filters, injection, isolation and failures. Baseline is cosine top 4 with no memory; improved is rerank, 20 to 5, and the context builder. Here is what improved, what regressed, and one trace that explains a poor answer." |
| 6:30-6:50 | | "Limits: Cohere rerank needs a Marketplace subscription this account does not allow, so it uses Amazon Rerank; still HTTP and one instance. Thanks." |

## After recording

- Stop the instance if you are done (EC2 -> Instance state -> Stop).
- Remove the `APP_USERS` line again if the passwords were only for the demo.

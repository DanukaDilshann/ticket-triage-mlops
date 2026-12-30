# Technical Decision Note

**Project:** Ticket Triage — Applied AI Deployment CA
**Cloud:** AWS (SageMaker Model Registry/endpoint + Amazon Bedrock); runs locally for grading.

## 1. Architecture & implementation decisions
A small IT/HR ticket-triage workflow. A custom ML classifier routes each ticket to a team (`Ticket Type` from the Kaggle suraj520 dataset); a managed foundation model (Amazon Bedrock, Amazon Nova Micro) then writes an incident summary and handover note. The model is deliberately simple (TF-IDF + Logistic Regression) because model quality is not assessed — the focus is reliable, secure deployment. Training and deployment are kept as **two separate CI/CD workflows** so no model can reach the endpoint without passing controls.

## 2. Model registration & release criteria
A model is registered **only if it passes the evaluation gate**: `accuracy ≥ 0.70` **and** `macro-F1 ≥ 0.65`. Thresholds are stored in `src/config.py`. Rationale: with ~5 roughly balanced classes, a random baseline is ~0.20 accuracy, so 0.70 is a meaningful quality bar while staying realistic for a simple model; macro-F1 guards against a model that ignores minority classes. A model that fails is **not registered** — proven by the local failure test (`tests/test_gate.py`). On passing, the model is registered as a new version in the **SageMaker Model Registry** with `ApprovalStatus=PendingManualApproval`, then promoted to `Approved` by a human / GitHub environment reviewer before the deployment workflow will deploy it.

## 3. Foundation model safety controls
- **PII protection:** all ticket text is passed through `src/pii.py`, which masks emails, phones, IDs and known names with placeholders **before** the Bedrock call. Raw PII never leaves the service boundary.
- **Output validation:** `validate_output` rejects empty, over-length, or malformed (non-JSON when JSON expected) responses.
- **Output safety / guardrails:** `screen_output` blocks unsafe content, prompt-injection phrases, and any leaked redaction placeholder from reaching users or downstream systems. (Amazon Bedrock Guardrails can be layered on as an additional managed control.)

## 4. Failure handling
The FM is an external dependency, so every Bedrock call is wrapped with a **timeout, bounded retry with backoff, and a graceful fallback** (`src/foundation_model.py`). If Bedrock is unavailable, the ticket is still routed by the ML model and a degraded (but safe) response is returned — the workflow continues instead of crashing. Inference is **authenticated** (SageMaker endpoint uses IAM / SigV4; the local service uses an API key); unauthenticated requests are rejected.

## 5. Rollback — how to perform and verify
Each deployment records the live version. To roll back, point the SageMaker endpoint back to the **last-known-good approved version** (`update_endpoint` with that version's endpoint config in cloud, or `python -m src.rollback --to <v>` locally). Verification: confirm the serving version equals the target and that an authenticated smoke-test prediction succeeds. A live rollback is not required for this submission, but `src/rollback.py` performs and verifies it so evidence can be captured.

## 6. Security & cleanup
No credentials, API keys or secrets are committed — AWS auth is via IAM roles / GitHub OIDC, and secrets via AWS Secrets Manager / GitHub Actions secrets. Only synthetic or fabricated-PII public data is used. SageMaker endpoints and other provisioned resources are torn down after evidence is captured to control cost (endpoints bill while running).

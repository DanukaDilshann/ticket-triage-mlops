# Architecture (AWS)

```
                         ┌──────────────────────────────────────────────┐
                         │          TRAINING PIPELINE (SageMaker)         │
                         │          (.github/workflows/train.yml)         │
                         │                                                │
 Kaggle suraj520 CSV ──▶ │ data_prep ─▶ train ─▶ metrics.json             │
 (data/ → S3)            │                           │                    │
                         │                           ▼                    │
                         │                 EVALUATION GATE                 │
                         │          (acc ≥ 0.70 AND macroF1 ≥ 0.65)       │
                         │              fail ─▶ BLOCK (job stops)          │
                         │               pass ─▶ register                 │
                         └───────────────────────────┬────────────────────┘
                                                     ▼
                                   ┌──────────────────────────────┐
                                   │  SAGEMAKER MODEL REGISTRY     │
                                   │  Model Package Group          │
                                   │  new version +                │
                                   │  ApprovalStatus =             │
                                   │     PendingManualApproval     │
                                   └───────────┬──────────────────┘
                                               │  approve (status → Approved;
                                               │  GitHub env reviewer gate)
                                               ▼
                         ┌──────────────────────────────────────────────┐
                         │       DEPLOYMENT PIPELINE (SEPARATE)           │
                         │        (.github/workflows/deploy.yml)          │
                         │  create Model + EndpointConfig + Endpoint      │
                         │  ─▶ verify smoke test                          │
                         └───────────────────────────┬────────────────────┘
                                                     ▼
       client ──(IAM / API key)──▶ ┌─────────────────────────────────────┐
                                   │   SAGEMAKER ENDPOINT (authenticated)  │
                                   │   1. ML model → predicted team        │
                                   │   2. PII redact ─▶ Amazon Bedrock FM  │
                                   │   3. validate + safety screen output  │
                                   │   4. FM down? retry → safe fallback    │
                                   └─────────────────────────────────────┘
                                                     │
                                                     ▼
                                   predicted_team + safe incident summary

  Secrets: IAM roles / AWS Secrets Manager (never committed).
  Rollback: update endpoint to last-known-good APPROVED version → verify smoke test.
```

**Key design points**
- Training and deployment are **two separate workflows**; a model cannot reach the endpoint without passing the gate AND being `Approved` in the SageMaker Model Registry.
- The foundation model (Bedrock) only ever sees **PII-redacted** text; its output is **validated and safety-screened** before reaching the user.
- The Bedrock call is wrapped with timeout + retry + graceful fallback so a dependency outage degrades, not breaks, the workflow.

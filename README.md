# Ticket Triage — Applied AI Deployment (MLOps)

A small MLOps prototype for the **Applied AI Deployment** CA (MSc Data Science & AI, University of Moratuwa).

**Use case:** An IT/HR operations team. A **custom ML model** classifies incoming support tickets into the correct team/queue (`Ticket Type`), and a **managed foundation model** generates an incident summary + handover note for that team.

**Dataset:** Kaggle — [Customer Support Ticket Dataset (suraj520)](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset). Publicly available; the customer name/email fields are fabricated (e.g. `@example.org`), so they are used to demonstrate PII redaction, not as model features.

**Cloud platform:** AWS — **SageMaker** (pipeline, Model Registry, endpoint) and **Amazon Bedrock** (managed foundation model). The code also runs fully **offline/locally** so it can be graded without an AWS account.

---

## What maps to the marking rubric

| Rubric item | Where |
|---|---|
| Automated cloud ML pipeline | `pipelines/training/` + `src/data_prep.py`, `src/train.py` (SageMaker Pipelines in cloud) |
| Evaluation-based registration gate + failure test | `src/evaluate_gate.py`, `tests/test_gate.py` |
| Model registry, versioning, approval | `src/register.py`, `src/approve.py` (SageMaker Model Registry, PendingManualApproval → Approved) |
| Separate CI/CD deployment workflow | `.github/workflows/deploy.yml` (separate from `train.yml`) |
| Authenticated inference + deployed model verification | `src/inference.py` (local) / SageMaker endpoint (cloud) |
| Rollback strategy + verification | `src/rollback.py` + Technical Decision Note |
| Managed FM integration | `src/foundation_model.py` (Amazon Bedrock) |
| Output validation | `src/guardrails.py` (`validate_output`) |
| PII handling | `src/pii.py` |
| Output safety / guardrails | `src/guardrails.py` (`screen_output`) |
| Safe dependency failure handling | `src/foundation_model.py` (timeout + retry + fallback) |
| Architecture diagram | `docs/architecture.md` |

---

## Run it locally (no Azure needed)

```bash
pip install -r requirements.txt

# 1. Get data — either download the real Kaggle CSV into data/
#    kaggle datasets download -d suraj520/customer-support-ticket-dataset -p data --unzip
#    (expects data/customer_support_tickets.csv)
#    OR generate a same-schema sample to try the flow:
python -m src.make_sample_data

# 2. Prepare stratified train/test split
python -m src.data_prep

# 3. Train -> writes artifacts/model.joblib + artifacts/metrics.json
python -m src.train

# 4. Evaluation GATE (exits non-zero and blocks if criteria fail)
python -m src.evaluate_gate

# 5. Register (version + approval=pending) then approve
python -m src.register
python -m src.approve --version 1

# 6. Serve authenticated inference
export TRIAGE_API_KEY=secret123
uvicorn src.inference:app --port 8000
#   curl -H "x-api-key: secret123" -X POST localhost:8000/predict \
#     -H "content-type: application/json" \
#     -d '{"subject":"Payment issue","description":"My salary deduction is wrong","customer_name":"John Carter"}'

# 7. Foundation model safety demo (offline)
python -m src.foundation_model --demo

# 8. Rollback + verify
python -m src.rollback --to 1

# Tests (includes the REQUIRED gate failure test)
pytest -q
```

## Running against real AWS
Set these and the same code registers to SageMaker Model Registry / calls Bedrock:
```
AWS_REGION                 e.g. ap-south-1
MODEL_DATA_URL             s3://.../model.tar.gz        (for register)
INFERENCE_IMAGE            ECR sklearn inference image  (for register)
SAGEMAKER_EXEC_ROLE        IAM role ARN                 (for deploy)
```
Auth is via the AWS CLI / instance role / GitHub OIDC — no keys in code. Bedrock model id is set in `src/config.py` (`BEDROCK_MODEL_ID`, default **Amazon Nova Micro** `amazon.nova-micro-v1:0` — available in ap-south-1); enable model access in the Bedrock console first. The FM call uses the Bedrock **Converse API**, so switching models is just a config change.
**Secrets are never committed** — use IAM roles / AWS Secrets Manager / GitHub Actions secrets. Clean up SageMaker endpoints and other resources after capturing evidence (endpoints bill while running).

## Reused vs own code
- **Reused:** workshop pipeline scaffolding concepts; scikit-learn / FastAPI / boto3 SDK boilerplate.
- **Own contribution:** the triage use case, evaluation-gate logic, registry+approval flow, PII redaction, FM guardrails, resilience wrapper, rollback, and all tests.

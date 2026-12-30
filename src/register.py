"""
Model registration + versioning + approval (AWS SageMaker Model Registry).

Runs ONLY after the evaluation gate passes. Registers the model into a
SageMaker Model Package Group as a new model-package VERSION with
ApprovalStatus=PendingManualApproval. The approval step (src/approve.py)
flips it to Approved, which the separate deployment workflow requires.

Two modes:
  * AWS mode    — if boto3 + AWS creds/region are available, registers a
    SageMaker model package.
  * Local mode  — otherwise writes a local registry.json so the whole
    flow (and the failure test) is demonstrable offline.

Run:
    python -m src.register
"""
import json
import os
import shutil
from datetime import datetime, timezone

from src import config as C

LOCAL_REGISTRY = C.ARTIFACT_DIR / "registry.json"
LOCAL_MODEL_STORE = C.ARTIFACT_DIR / "registry_models"


def _aws_available() -> bool:
    try:
        import boto3  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
                or C.AWS_REGION)


def register_aws(metrics: dict) -> None:
    """
    Register a new model package version in SageMaker Model Registry.

    NOTE: In a full SageMaker setup the model artifact is uploaded to S3
    and referenced by a container image. Fill in MODEL_DATA_URL (S3) and
    INFERENCE_IMAGE (an ECR sklearn inference image) for your account.
    """
    import boto3
    sm = boto3.client("sagemaker", region_name=C.AWS_REGION)

    # Ensure the model package group exists (idempotent).
    try:
        sm.create_model_package_group(
            ModelPackageGroupName=C.MODEL_PACKAGE_GROUP,
            ModelPackageGroupDescription="Ticket triage classifiers",
        )
    except sm.exceptions.ClientError:
        pass  # already exists

    model_data_url = os.environ["MODEL_DATA_URL"]      # s3://.../model.tar.gz
    inference_image = os.environ["INFERENCE_IMAGE"]    # ECR sklearn image URI

    resp = sm.create_model_package(
        ModelPackageGroupName=C.MODEL_PACKAGE_GROUP,
        ModelApprovalStatus="PendingManualApproval",
        InferenceSpecification={
            "Containers": [{
                "Image": inference_image,
                "ModelDataUrl": model_data_url,
                # The custom entry-point script lives at code/inference.py INSIDE
                # the model tarball, which the container extracts to /opt/ml/model.
                # The submit directory must therefore be that LOCAL path, NOT the
                # S3 URI of the tar — pointing it at the S3 tar makes the container
                # look for inference.py at the tar root and crash the model process
                # with "No module named 'inference'".
                "Environment": {
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                },
            }],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
        },
        CustomerMetadataProperties={
            "accuracy": str(metrics["accuracy"]),
            "macro_f1": str(metrics["macro_f1"]),
            "gate": "passed",
        },
    )
    print(f"[register] SageMaker: {resp['ModelPackageArn']} "
          f"(ApprovalStatus=PendingManualApproval)")


def register_local(metrics: dict) -> None:
    LOCAL_MODEL_STORE.mkdir(parents=True, exist_ok=True)
    reg = json.loads(LOCAL_REGISTRY.read_text()) if LOCAL_REGISTRY.exists() else {"models": []}
    version = len(reg["models"]) + 1
    stored = LOCAL_MODEL_STORE / f"{C.MODEL_NAME}-v{version}.joblib"
    shutil.copy(C.MODEL_PATH, stored)
    reg["models"].append({
        "name": C.MODEL_NAME,
        "version": version,
        "path": str(stored),
        "approval": "pending",       # mirrors SageMaker PendingManualApproval
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "registered_at": datetime.now(timezone.utc).isoformat(),
    })
    LOCAL_REGISTRY.write_text(json.dumps(reg, indent=2))
    print(f"[register] Local registry: {C.MODEL_NAME} v{version} "
          f"(approval=pending) -> {LOCAL_REGISTRY}")


def main() -> None:
    metrics = json.loads(C.METRICS_PATH.read_text())
    # Use AWS only when explicitly configured with S3/ECR refs.
    if _aws_available() and os.getenv("MODEL_DATA_URL") and os.getenv("INFERENCE_IMAGE"):
        register_aws(metrics)
    else:
        print("[register] AWS not fully configured — using local registry.")
        register_local(metrics)


if __name__ == "__main__":
    main()

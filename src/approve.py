"""
Approval step — promotes a registered model version from pending to
approved.

AWS mode: updates the SageMaker model package's ApprovalStatus to
'Approved' (the gate the deployment workflow checks).
Local mode: flips approval in registry.json.

Run:
    python -m src.approve --version 1
"""
import argparse
import json
import os

from src import config as C
from src.register import LOCAL_REGISTRY


def approve_local(version: int) -> None:
    reg = json.loads(LOCAL_REGISTRY.read_text())
    for m in reg["models"]:
        if m["version"] == version:
            m["approval"] = "approved"
            LOCAL_REGISTRY.write_text(json.dumps(reg, indent=2))
            print(f"[approve] {C.MODEL_NAME} v{version} -> approved")
            return
    raise SystemExit(f"[approve] version {version} not found in registry")


def approve_aws(version: int) -> None:
    import boto3
    sm = boto3.client("sagemaker", region_name=C.AWS_REGION)
    # List versions in the group, pick the requested one.
    pkgs = sm.list_model_packages(
        ModelPackageGroupName=C.MODEL_PACKAGE_GROUP,
        SortBy="CreationTime", SortOrder="Ascending",
    )["ModelPackageSummaryList"]
    if not (1 <= version <= len(pkgs)):
        raise SystemExit(f"[approve] version {version} not found in group")
    arn = pkgs[version - 1]["ModelPackageArn"]
    sm.update_model_package(ModelPackageArn=arn, ModelApprovalStatus="Approved")
    print(f"[approve] SageMaker: {arn} -> Approved")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    args = ap.parse_args()
    try:
        import boto3  # noqa: F401
        aws = bool(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))
    except ImportError:
        aws = False
    if aws:
        approve_aws(args.version)
    else:
        approve_local(args.version)


if __name__ == "__main__":
    main()

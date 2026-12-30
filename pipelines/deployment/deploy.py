"""
Deployment step used by the SEPARATE deploy workflow.
Takes an APPROVED model version and deploys it.

AWS mode: creates a SageMaker Model from the approved model package,
then creates/updates an endpoint config + endpoint.
Local mode: marks the version 'live' in registry.json.

Run:
    python -m pipelines.deployment.deploy --version 1
"""
import argparse
import json
import os
import time

from src import config as C
from src.register import LOCAL_REGISTRY


def deploy_local(version: int) -> None:
    reg = json.loads(LOCAL_REGISTRY.read_text())
    m = next((x for x in reg["models"]
              if x["version"] == version and x["approval"] == "approved"), None)
    if not m:
        raise SystemExit(f"[deploy] v{version} is not approved — cannot deploy.")
    reg["live_version"] = version
    LOCAL_REGISTRY.write_text(json.dumps(reg, indent=2))
    print(f"[deploy] v{version} marked LIVE (local).")


def deploy_aws(version: int) -> None:
    import boto3
    sm = boto3.client("sagemaker", region_name=C.AWS_REGION)
    role = os.environ["SAGEMAKER_EXEC_ROLE"]   # IAM role ARN for SageMaker

    pkgs = sm.list_model_packages(
        ModelPackageGroupName=C.MODEL_PACKAGE_GROUP,
        SortBy="CreationTime", SortOrder="Ascending",
    )["ModelPackageSummaryList"]
    pkg = pkgs[version - 1]
    if pkg["ModelApprovalStatus"] != "Approved":
        raise SystemExit("[deploy] selected version is not Approved — refusing to deploy.")
    arn = pkg["ModelPackageArn"]

    model_name = f"{C.MODEL_NAME}-v{version}-{int(time.time())}"
    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={"ModelPackageName": arn},
        ExecutionRoleArn=role,
    )
    cfg_name = f"{model_name}-cfg"
    sm.create_endpoint_config(
        EndpointConfigName=cfg_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            # Serverless: no always-on instance, so no idle cost — you pay only
            # per request. Matches the endpoint config verified to work.
            "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2},
        }],
    )
    # create or update the endpoint
    existing = [e["EndpointName"] for e in
                sm.list_endpoints()["Endpoints"]]
    if C.SAGEMAKER_ENDPOINT in existing:
        sm.update_endpoint(EndpointName=C.SAGEMAKER_ENDPOINT, EndpointConfigName=cfg_name)
        print(f"[deploy] Updating endpoint {C.SAGEMAKER_ENDPOINT} -> v{version}")
    else:
        sm.create_endpoint(EndpointName=C.SAGEMAKER_ENDPOINT, EndpointConfigName=cfg_name)
        print(f"[deploy] Creating endpoint {C.SAGEMAKER_ENDPOINT} -> v{version}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    args = ap.parse_args()
    try:
        import boto3  # noqa: F401
        aws = bool(os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")) \
            and bool(os.getenv("SAGEMAKER_EXEC_ROLE"))
    except ImportError:
        aws = False
    if aws:
        deploy_aws(args.version)
    else:
        deploy_local(args.version)


if __name__ == "__main__":
    main()

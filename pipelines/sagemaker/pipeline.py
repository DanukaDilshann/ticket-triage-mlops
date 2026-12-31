"""
Native **SageMaker Pipeline** for ticket triage — the AWS-managed ML workflow
(a DAG that runs inside SageMaker and appears in SageMaker Studio > Pipelines).

DAG:
    TrainAndEvaluate (ProcessingStep)
            |
        AccuracyGate (ConditionStep: accuracy >= MIN_ACCURACY ?)
          |                         |
        true                      false
          |                         |
    RegisterModel (ModelStep,    GateFailed (FailStep)
    PendingManualApproval)

This is the evaluation-based registration gate expressed natively in SageMaker:
the model is registered into the Model Package Group ONLY if the gate passes;
otherwise the pipeline fails and nothing is registered.

NOTE ON SDK VERSION
-------------------
The native Pipelines authoring API lives in the *classic* SageMaker Python SDK
v2 (`sagemaker.workflow`), which the v3 SDK in the project venv does not expose.
Author/upsert this pipeline from an environment with:

    python -m venv .smv2 && .smv2/Scripts/pip install "sagemaker>=2.200,<3"
    .smv2/Scripts/python pipelines/sagemaker/pipeline.py --upsert

`--upsert` only registers the definition (free). `--run` starts an execution,
which launches a small Processing job (a few cents). Serving/CI elsewhere in
this repo stay on boto3 / v3 — only this authoring script needs v2.
"""
import argparse
import os

import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep

# ---- config (kept in step with src/config.py) ----
REGION = "ap-south-1"
ACCOUNT_ID = "635738235068"
ROLE = f"arn:aws:iam::{ACCOUNT_ID}:role/SageMakerExecutionRole-triage"
BUCKET = f"sagemaker-{REGION}-{ACCOUNT_ID}"
GROUP = "ticket-triage-classifier"
PIPELINE_NAME = "ticket-triage-pipeline"
MIN_ACCURACY = 0.70
PREFIX = "ticket-triage/pipeline"
# Processing instance. New accounts default most types to a quota of 0; request
# an increase in Service Quotas ("<type> for processing job usage") if needed.
PROC_INSTANCE = "ml.t3.medium"
SKLEARN_IMAGE = (f"720646828776.dkr.ecr.{REGION}.amazonaws.com/"
                 f"sagemaker-scikit-learn:1.2-1-cpu-py3")
# Relative path (forward slashes) — the SDK's URL parser mis-reads a Windows
# absolute path's "C:" drive letter as a url scheme, so keep it relative.
SCRIPT = os.path.relpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm_train_eval.py")
).replace("\\", "/")


def build_pipeline():
    boto_sess = boto3.Session(region_name=REGION)
    pipe_sess = PipelineSession(boto_session=boto_sess, default_bucket=BUCKET)
    # a plain session just to upload the input data
    up_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=BUCKET)

    data_s3 = up_sess.upload_data(
        "data/customer_support_tickets.csv", bucket=BUCKET,
        key_prefix=f"{PREFIX}/input")
    print("uploaded input data ->", data_s3)

    processor = SKLearnProcessor(
        framework_version="1.2-1", role=ROLE,
        instance_type=PROC_INSTANCE, instance_count=1,
        base_job_name="triage-train-eval", sagemaker_session=pipe_sess)

    eval_report = PropertyFile(name="EvaluationReport",
                               output_name="evaluation", path="evaluation.json")

    proc_args = processor.run(
        code=SCRIPT,
        inputs=[ProcessingInput(source=data_s3,
                                destination="/opt/ml/processing/input/data")],
        outputs=[
            ProcessingOutput(output_name="model",
                             source="/opt/ml/processing/output/model",
                             destination=f"s3://{BUCKET}/{PREFIX}/model"),
            ProcessingOutput(output_name="evaluation",
                             source="/opt/ml/processing/output/evaluation",
                             destination=f"s3://{BUCKET}/{PREFIX}/evaluation"),
        ],
    )
    step_process = ProcessingStep(
        name="TrainAndEvaluate", step_args=proc_args,
        property_files=[eval_report])

    # model artifact produced by the processing step
    model_data = Join(on="/", values=[
        step_process.properties.ProcessingOutputConfig
        .Outputs["model"].S3Output.S3Uri,
        "model.tar.gz"])

    model = Model(
        image_uri=SKLEARN_IMAGE, model_data=model_data, role=ROLE,
        sagemaker_session=pipe_sess,
        # custom pure-Python entry point bundled at code/inference.py
        env={"SAGEMAKER_PROGRAM": "inference.py",
             "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code"})

    register_args = model.register(
        content_types=["application/json", "text/csv"],
        response_types=["application/json", "text/csv"],
        inference_instances=["ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=GROUP,
        approval_status="PendingManualApproval",
        customer_metadata_properties={"gate": "passed",
                                      "pipeline": PIPELINE_NAME})
    step_register = ModelStep(name="RegisterModel", step_args=register_args)

    step_fail = FailStep(
        name="GateFailed",
        error_message=Join(on="", values=[
            "Evaluation gate FAILED: accuracy < ", str(MIN_ACCURACY),
            " — model NOT registered."]))

    gate = ConditionGreaterThanOrEqualTo(
        left=JsonGet(step_name=step_process.name, property_file=eval_report,
                     json_path="metrics.accuracy.value"),
        right=MIN_ACCURACY)
    step_gate = ConditionStep(
        name="AccuracyGate", conditions=[gate],
        if_steps=[step_register], else_steps=[step_fail])

    return Pipeline(name=PIPELINE_NAME, steps=[step_process, step_gate],
                    sagemaker_session=pipe_sess)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upsert", action="store_true",
                    help="create/update the pipeline definition (free)")
    ap.add_argument("--run", action="store_true",
                    help="start an execution (launches a Processing job, $)")
    args = ap.parse_args()

    pipeline = build_pipeline()
    if args.upsert or args.run:
        pipeline.upsert(role_arn=ROLE)
        print(f"[pipeline] upserted '{PIPELINE_NAME}' "
              f"(visible in SageMaker Studio > Pipelines)")
    else:
        # dry run: just print the definition so you can inspect it
        print(pipeline.definition())
        print("\n[pipeline] dry run only. Use --upsert to register, "
              "--run to execute.")
        return
    if args.run:
        execution = pipeline.start()
        print(f"[pipeline] started execution: {execution.arn}")


if __name__ == "__main__":
    main()

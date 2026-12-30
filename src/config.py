"""
Central configuration for the ticket-triage MLOps system.
All thresholds, paths and names live here so the evaluation gate,
pipelines and CI/CD stay in sync.
"""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "customer_support_tickets.csv"      # Kaggle suraj520 file
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

# ---- Dataset schema (Kaggle suraj520 column names) ----
TEXT_COLS = ["Ticket Subject", "Ticket Description"]
LABEL_COL = "Ticket Type"          # what the ML model predicts (team/queue)
PII_COLS = ["Customer Name", "Customer Email"]

# ---- Evaluation criteria (the "gate") ----
# A model may ONLY be registered if it meets BOTH thresholds.
# Justify these in the Technical Decision Note.
MIN_ACCURACY = 0.70
MIN_MACRO_F1 = 0.65

# ---- Model / registry naming ----
MODEL_NAME = "ticket-triage-classifier"
MODEL_PACKAGE_GROUP = "ticket-triage-classifier"   # SageMaker Model Package Group
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- AWS (cloud mode) ----
AWS_REGION = "ap-south-1"                 # Mumbai
BEDROCK_MODEL_ID = "apac.amazon.nova-micro-v1:0"  # managed FM (Amazon Nova Micro)
SAGEMAKER_ENDPOINT = "ticket-triage-endpoint"

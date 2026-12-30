"""
Load the Kaggle 'Customer Support Ticket Dataset' (suraj520) and produce
clean, stratified train/test splits for the triage classifier.

Label = 'Ticket Type'. Text features = Subject + Description.
PII columns (Customer Name/Email) are fabricated in this dataset
(e.g. names + @example.org emails) so they are safe to keep for the
PII-redaction demo, but they are NOT used as model features.

Run:
    python -m src.data_prep
"""
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


def load_raw() -> pd.DataFrame:
    if not C.RAW_CSV.exists():
        sys.exit(
            f"[data_prep] Missing {C.RAW_CSV}.\n"
            "Download it first:\n"
            "  kaggle datasets download -d suraj520/customer-support-ticket-dataset "
            f"-p {C.DATA_DIR} --unzip\n"
            "The CSV inside is usually 'customer_support_tickets.csv'."
        )
    df = pd.read_csv(C.RAW_CSV)
    print(f"[data_prep] Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df


def build_text(df: pd.DataFrame) -> pd.DataFrame:
    for col in C.TEXT_COLS + [C.LABEL_COL]:
        if col not in df.columns:
            sys.exit(f"[data_prep] Expected column '{col}' not found. "
                     f"Columns present: {list(df.columns)}")
    df = df.copy()
    df["text"] = (
        df[C.TEXT_COLS[0]].fillna("").astype(str) + ". " +
        df[C.TEXT_COLS[1]].fillna("").astype(str)
    ).str.strip()
    df["label"] = df[C.LABEL_COL].astype(str).str.strip()

    # Keep PII columns alongside (for the redaction demo), drop blank text/labels
    keep = ["text", "label"] + [c for c in C.PII_COLS if c in df.columns]
    df = df[keep]
    df = df[(df["text"].str.len() > 5) & (df["label"].notna())]
    df = df[df["label"].str.lower() != "nan"]
    return df.reset_index(drop=True)


def main() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = build_text(load_raw())

    print("[data_prep] Label distribution:")
    print(df["label"].value_counts())

    train, test = train_test_split(
        df,
        test_size=C.TEST_SIZE,
        random_state=C.RANDOM_STATE,
        stratify=df["label"],
    )
    train.to_csv(C.TRAIN_CSV, index=False)
    test.to_csv(C.TEST_CSV, index=False)
    print(f"[data_prep] Wrote {len(train):,} train / {len(test):,} test rows "
          f"to {C.DATA_DIR}")


if __name__ == "__main__":
    main()

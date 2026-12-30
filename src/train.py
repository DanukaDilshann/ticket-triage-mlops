"""
Train the ticket-triage classifier (TF-IDF + Logistic Regression).

Model quality is NOT assessed in this assessment, so the model is
deliberately simple. What matters is that training is reproducible,
produces a model artifact, and emits metrics.json that the evaluation
gate reads.

Run:
    python -m src.train
"""
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src import config as C


def train_model(train_df: pd.DataFrame) -> Pipeline:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=(1, 2), min_df=2, max_features=20000,
        )),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(train_df["text"], train_df["label"])
    return pipe


def evaluate(pipe: Pipeline, test_df: pd.DataFrame) -> dict:
    preds = pipe.predict(test_df["text"])
    acc = accuracy_score(test_df["label"], preds)
    macro_f1 = f1_score(test_df["label"], preds, average="macro")
    print("\n[train] Classification report:")
    print(classification_report(test_df["label"], preds, zero_division=0))
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_train": int(len(test_df)),  # informational
        "thresholds": {"min_accuracy": C.MIN_ACCURACY, "min_macro_f1": C.MIN_MACRO_F1},
    }


def main() -> None:
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(C.TRAIN_CSV)
    test_df = pd.read_csv(C.TEST_CSV)

    pipe = train_model(train_df)
    metrics = evaluate(pipe, test_df)

    joblib.dump(pipe, C.MODEL_PATH)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\n[train] Saved model -> {C.MODEL_PATH}")
    print(f"[train] Saved metrics -> {C.METRICS_PATH}")
    print(f"[train] accuracy={metrics['accuracy']}  macro_f1={metrics['macro_f1']}")


if __name__ == "__main__":
    main()

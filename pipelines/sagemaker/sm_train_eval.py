"""
Processing script that runs INSIDE SageMaker (scikit-learn 1.2 container,
Python 3.9) as the first step of the ticket-triage SageMaker Pipeline.

It does everything in one step so the DAG stays small and cheap:
  1. read the raw tickets CSV (mounted at /opt/ml/processing/input/data),
  2. train TF-IDF + LogisticRegression,
  3. evaluate on a hold-out split,
  4. EXPORT the fitted model to a plain model.json plus a pure-Python
     inference.py, and package them as model.tar.gz  (so serving needs NO
     scikit-learn -> no version-mismatch crash),
  5. write evaluation.json in the SageMaker model-quality schema so the
     pipeline's ConditionStep can read metrics.accuracy.value as the gate.

Outputs (uploaded to S3 by the ProcessingStep):
  /opt/ml/processing/output/model/model.tar.gz
  /opt/ml/processing/output/evaluation/evaluation.json
"""
import json
import os
import tarfile
import tempfile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

IN_DATA = "/opt/ml/processing/input/data"
OUT_MODEL = "/opt/ml/processing/output/model"
OUT_EVAL = "/opt/ml/processing/output/evaluation"

# Pure-Python inference handler written into the model artifact. It depends
# only on the standard library, so the serving container never imports
# scikit-learn and the local-vs-container version mismatch can't crash it.
INFERENCE_PY = r'''
import os, json, re, math

_B = None
_STOP = None
_TOK = re.compile(r"(?u)\b\w\w+\b")

def model_fn(model_dir):
    global _B, _STOP
    if _B is None:
        _B = json.load(open(os.path.join(model_dir, "model.json")))
        _STOP = set(_B["stop_words"])
    return _B

def _analyze(text):
    toks = [t for t in _TOK.findall(text.lower()) if t not in _STOP]
    lo, hi = _B["ngram_range"]; grams = []
    for n in range(lo, hi + 1):
        for i in range(len(toks) - n + 1):
            grams.append(" ".join(toks[i:i+n]))
    return grams

def _predict_one(text):
    counts = {}
    for g in _analyze(text):
        j = _B["vocabulary"].get(g)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    x = {j: c * _B["idf"][j] for j, c in counts.items()}
    nrm = math.sqrt(sum(v*v for v in x.values())) or 1.0
    best, best_s = None, None
    for k, cls in enumerate(_B["classes"]):
        s = _B["intercept"][k] + sum(_B["coef"][k][j] * (v/nrm) for j, v in x.items())
        if best_s is None or s > best_s:
            best_s, best = s, cls
    return best

def input_fn(request_body, content_type="text/csv"):
    body = request_body.decode() if isinstance(request_body, (bytes, bytearray)) else request_body
    if content_type == "application/json":
        data = json.loads(body)
        return [data["text"]] if isinstance(data, dict) else list(data)
    return [line for line in body.strip().splitlines() if line]

def predict_fn(inputs, model):
    return [_predict_one(t) for t in inputs]

def output_fn(prediction, accept="text/csv"):
    if accept == "application/json":
        return json.dumps({"predictions": prediction}), "application/json"
    return "\n".join(map(str, prediction)), "text/csv"
'''


def _find_csv(folder):
    for name in os.listdir(folder):
        if name.lower().endswith(".csv"):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"no CSV found in {folder}")


def main():
    os.makedirs(OUT_MODEL, exist_ok=True)
    os.makedirs(OUT_EVAL, exist_ok=True)

    df = pd.read_csv(_find_csv(IN_DATA))
    df["text"] = (df["Ticket Subject"].fillna("") + ". "
                  + df["Ticket Description"].fillna("")).str.strip()
    df["label"] = df["Ticket Type"].astype(str).str.strip()

    tr, te = train_test_split(df, test_size=0.2, random_state=42,
                              stratify=df["label"])
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, max_features=20000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(tr["text"], tr["label"])
    pred = pipe.predict(te["text"])
    acc = round(float(accuracy_score(te["label"], pred)), 4)
    macro_f1 = round(float(f1_score(te["label"], pred, average="macro")), 4)
    print(f"[sm_train_eval] accuracy={acc} macro_f1={macro_f1}")

    # ---- export learned parameters to plain JSON ----
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    bundle = {
        "vocabulary": {k: int(v) for k, v in vec.vocabulary_.items()},
        "idf": vec.idf_.tolist(),
        "ngram_range": list(vec.ngram_range),
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "classes": clf.classes_.tolist(),
    }

    # ---- package model.json + code/inference.py as model.tar.gz ----
    with tempfile.TemporaryDirectory() as tmp:
        code_dir = os.path.join(tmp, "code")
        os.makedirs(code_dir, exist_ok=True)
        json.dump(bundle, open(os.path.join(tmp, "model.json"), "w"))
        with open(os.path.join(code_dir, "inference.py"), "w") as f:
            f.write(INFERENCE_PY)
        tar_path = os.path.join(OUT_MODEL, "model.tar.gz")
        with tarfile.open(tar_path, "w:gz") as t:
            t.add(os.path.join(tmp, "model.json"), arcname="model.json")
            t.add(os.path.join(code_dir, "inference.py"), arcname="code/inference.py")
    print(f"[sm_train_eval] wrote {tar_path}")

    # ---- evaluation report (model-quality schema for the ConditionStep) ----
    report = {"metrics": {
        "accuracy": {"value": acc},
        "macro_f1": {"value": macro_f1},
    }}
    with open(os.path.join(OUT_EVAL, "evaluation.json"), "w") as f:
        json.dump(report, f)
    print("[sm_train_eval] wrote evaluation.json")


if __name__ == "__main__":
    main()

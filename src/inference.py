"""
Authenticated inference service for the DEPLOYED, APPROVED model.

- Loads the approved model version from the registry (local or Azure).
- Exposes a FastAPI endpoint that REQUIRES an API key (authenticated
  inference). Unauthenticated requests get 401.
- /predict returns the predicted team AND the FM-generated summary.

Run locally:
    export TRIAGE_API_KEY=secret123
    uvicorn src.inference:app --port 8000
Verify:
    curl -H "x-api-key: secret123" -X POST localhost:8000/predict \
         -H "content-type: application/json" \
         -d '{"subject":"Payment issue","description":"salary wrong","customer_name":"John Carter"}'
"""
import json
import os

import joblib
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from src import config as C
from src.register import LOCAL_REGISTRY
from src.foundation_model import summarise_ticket

app = FastAPI(title="Ticket Triage")
_model = None
_served_version = None


def _load_approved_model():
    """Load the highest approved version from the local registry."""
    if not LOCAL_REGISTRY.exists():
        raise RuntimeError("No registry found — register & approve a model first.")
    reg = json.loads(LOCAL_REGISTRY.read_text())
    approved = [m for m in reg["models"] if m.get("approval") == "approved"]
    if not approved:
        raise RuntimeError("No APPROVED model version available.")
    latest = max(approved, key=lambda m: m["version"])
    print(f"[inference] Serving {latest['name']} v{latest['version']}")
    return joblib.load(latest["path"]), latest["version"]


def _ensure_loaded():
    """Lazy-load so it works under both uvicorn startup and TestClient."""
    global _model, _served_version
    if _model is None:
        _model, _served_version = _load_approved_model()


@app.on_event("startup")
def _startup():
    _ensure_loaded()


def _auth(x_api_key: str | None):
    expected = os.getenv("TRIAGE_API_KEY")
    if not expected or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


class Ticket(BaseModel):
    subject: str
    description: str
    customer_name: str = ""


@app.get("/health")
def health():
    _ensure_loaded()
    return {"status": "ok", "model_version": _served_version}


@app.post("/predict")
def predict(ticket: Ticket, x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)                                   # authenticated inference
    _ensure_loaded()
    text = f"{ticket.subject}. {ticket.description}"
    team = _model.predict([text])[0]
    fm = summarise_ticket(ticket.subject, ticket.description,
                          ticket.customer_name, predicted_team=team)
    return {"predicted_team": team,
            "model_version": _served_version,
            "fm_status": fm["status"],
            "summary": fm["output"]}

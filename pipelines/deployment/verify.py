"""
Post-deploy verification — confirms the live/approved model loads and
responds (deployed-model verification). Exits non-zero if it fails, so
the deploy workflow goes red on a bad deployment.

Run:
    python -m pipelines.deployment.verify
"""
import json
import sys

import joblib

from src.register import LOCAL_REGISTRY

SMOKE = "Payment issue. My salary deduction looks wrong this month."


def main() -> None:
    if not LOCAL_REGISTRY.exists():
        sys.exit("[verify] no registry found.")
    reg = json.loads(LOCAL_REGISTRY.read_text())
    version = reg.get("live_version")
    if version is None:
        sys.exit("[verify] no live version set.")
    m = next(x for x in reg["models"] if x["version"] == version)
    model = joblib.load(m["path"])
    pred = model.predict([SMOKE])[0]
    print(f"[verify] live v{version} responded: '{pred}' — deployment OK.")


if __name__ == "__main__":
    main()

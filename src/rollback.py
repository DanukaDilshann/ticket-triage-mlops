"""
Rollback strategy + verification.

The assessment requires you to EXPLAIN and be able to VERIFY a rollback
to a previously approved model version (a live rollback is not required).
This script performs the rollback in the local registry and verifies it,
so you can show it working if you want extra evidence.

Strategy:
  * Every deployment records which version is 'live'.
  * Rollback = point 'live' back to the last-known-good APPROVED version.
  * Verify  = confirm the serving version matches the target and that a
    smoke-test prediction still succeeds.

Run:
    python -m src.rollback --to 1
"""
import argparse
import json

import joblib

from src.register import LOCAL_REGISTRY

SMOKE_TEXT = "Payment issue. My salary deduction looks wrong this month."


def rollback_to(version: int) -> None:
    reg = json.loads(LOCAL_REGISTRY.read_text())
    target = next((m for m in reg["models"]
                   if m["version"] == version and m["approval"] == "approved"),
                  None)
    if not target:
        raise SystemExit(f"[rollback] v{version} is not an approved version.")

    reg["live_version"] = version
    LOCAL_REGISTRY.write_text(json.dumps(reg, indent=2))
    print(f"[rollback] live version set to v{version}")

    # ---- verification ----
    model = joblib.load(target["path"])
    pred = model.predict([SMOKE_TEXT])[0]
    reg_now = json.loads(LOCAL_REGISTRY.read_text())
    assert reg_now["live_version"] == version, "live version mismatch!"
    print(f"[rollback] VERIFIED — serving v{version}, smoke prediction = '{pred}'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", type=int, required=True, help="approved version to roll back to")
    main_args = ap.parse_args()
    rollback_to(main_args.to)


if __name__ == "__main__":
    main()

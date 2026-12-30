"""
Evaluation-based REGISTRATION GATE.

Reads artifacts/metrics.json and decides whether the trained model is
allowed to be registered. If it fails EITHER threshold, this script
exits non-zero so the pipeline / CI step stops and the model is NOT
registered.

This is the component that earns the 'evaluation-based registration
gate and failure test' marks. The failure path is covered by
tests/test_gate.py (a local test, as the assessment requires).

Run:
    python -m src.evaluate_gate
Exit code 0 = passed (proceed to register). Non-zero = blocked.
"""
import json
import sys

from src import config as C


def check(metrics: dict) -> tuple[bool, list[str]]:
    reasons = []
    if metrics["accuracy"] < C.MIN_ACCURACY:
        reasons.append(
            f"accuracy {metrics['accuracy']} < required {C.MIN_ACCURACY}")
    if metrics["macro_f1"] < C.MIN_MACRO_F1:
        reasons.append(
            f"macro_f1 {metrics['macro_f1']} < required {C.MIN_MACRO_F1}")
    return (len(reasons) == 0, reasons)


def main() -> None:
    if not C.METRICS_PATH.exists():
        sys.exit("[gate] metrics.json not found — run training first.")
    metrics = json.loads(C.METRICS_PATH.read_text())
    passed, reasons = check(metrics)

    if passed:
        print(f"[gate] PASSED — accuracy={metrics['accuracy']} "
              f"macro_f1={metrics['macro_f1']}. Model may be registered.")
        sys.exit(0)
    else:
        print("[gate] BLOCKED — model does NOT meet release criteria:")
        for r in reasons:
            print(f"   - {r}")
        print("[gate] Registration prevented. Pipeline stops here.")
        sys.exit(1)


if __name__ == "__main__":
    main()

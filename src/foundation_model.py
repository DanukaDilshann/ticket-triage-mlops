"""
Managed Foundation Model integration (Amazon Bedrock).

Workflow role: given a ticket, generate an incident SUMMARY and a
HANDOVER NOTE for the assigned team. This is the FM half of the
assessment and wires together all four FM safety requirements:

  1. Successful managed FM invocation
  2. Output validation          -> guardrails.validate_output
  3. PII protection             -> pii.redact BEFORE the call
  4. Output safety / guardrails -> guardrails.screen_output
  5. Safe dependency failure    -> timeout + retry + graceful fallback

Run (offline demo, no Azure needed):
    python -m src.foundation_model --demo
"""
import argparse
import json
import os
import time

from src import config as C
from src import pii, guardrails

FM_TIMEOUT = 15      # seconds
FM_RETRIES = 2

SYSTEM_PROMPT = (
    "You summarise IT/HR support tickets. Never invent personal data. "
    "Return a short summary and a handover note. Redaction placeholders "
    "like [NAME_1] must be preserved exactly."
)


def _call_bedrock(prompt: str) -> str:
    """Real managed FM call to Amazon Bedrock (Amazon Nova via Converse API).
    Raises on dependency failure. Converse works uniformly across Bedrock
    models, so switching models later is just a config change."""
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-runtime",
        region_name=C.AWS_REGION,
        config=Config(read_timeout=FM_TIMEOUT, retries={"max_attempts": 0}),
    )
    resp = client.converse(
        modelId=C.BEDROCK_MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 400, "temperature": 0.2},
    )
    return resp["output"]["message"]["content"][0]["text"]


def _call_with_resilience(prompt: str) -> str:
    """Timeout + retry wrapper around the managed FM dependency."""
    last_err = None
    for attempt in range(1, FM_RETRIES + 2):
        try:
            return _call_bedrock(prompt)
        except Exception as e:          # dependency failure
            last_err = e
            print(f"[fm] attempt {attempt} failed: {e}")
            time.sleep(min(2 ** attempt, 5))
    raise RuntimeError(f"FM dependency unavailable after retries: {last_err}")


def summarise_ticket(subject: str, description: str,
                     customer_name: str = "",
                     predicted_team: str = "") -> dict:
    """
    End-to-end safe FM call. Returns a dict with status so the caller
    (and the demo) can show success and failure handling.
    """
    # 3) PII protection BEFORE anything leaves our boundary
    raw_text = f"Subject: {subject}\nDescription: {description}"
    redacted, mapping = pii.redact(raw_text, extra_terms=[customer_name])

    prompt = (
        f"Assigned team (from ML triage): {predicted_team or 'unknown'}\n"
        f"Ticket (PII redacted):\n{redacted}\n\n"
        "Produce:\n1) One-line summary.\n2) A 2-3 sentence handover note."
    )

    try:
        raw = _call_with_resilience(prompt)                 # 1) invocation
        validated = guardrails.validate_output(raw)          # 2) validation
        safe = guardrails.screen_output(validated)           # 4) safety screen
        return {"status": "ok", "output": safe, "redaction": mapping}
    except guardrails.OutputRejected as e:
        # 4) unsafe/malformed output never reaches the user
        return {"status": "blocked", "reason": str(e),
                "output": "Summary withheld: output failed safety checks."}
    except Exception as e:
        # 5) safe dependency-failure fallback — workflow still proceeds
        return {"status": "degraded", "reason": str(e),
                "output": "FM unavailable. Ticket routed by ML triage only; "
                          "summary will be generated on retry."}


# ---------------- Offline demo ----------------
def _demo() -> None:
    print("=== FM integration demo (offline, no Azure call) ===\n")

    sample = dict(
        subject="Payment issue",
        description="Hi, I'm John Carter (john.carter@example.org, EMP-000131). "
                    "My November salary PCB deduction looks wrong. Call me on "
                    "+94 77 123 4567.",
        customer_name="John Carter",
        predicted_team="Billing inquiry",
    )

    # Show redaction explicitly
    redacted, mapping = pii.redact(
        f"Subject: {sample['subject']}\nDescription: {sample['description']}",
        extra_terms=[sample["customer_name"]])
    print("PII-redacted text sent to FM:\n", redacted, "\n")
    print("Redaction map:", mapping, "\n")

    # Simulate each path without a live endpoint:
    print("[1] Validation path  ->",
          guardrails.safe_output("Summary: salary deduction query. Handover: route to payroll."))
    try:
        guardrails.safe_output("Here is the api key and password is 1234")
    except guardrails.OutputRejected as e:
        print("[2] Safety path      -> BLOCKED:", e)
    print("[3] Dependency path  -> degraded fallback returned when endpoint is down "
          "(see summarise_ticket's except branch).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        _demo()
    else:
        print("Set --demo for the offline walkthrough, or import summarise_ticket().")

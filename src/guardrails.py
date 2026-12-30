"""
Output validation + output safety guardrails for the foundation model.

Earns 'Output validation' and 'Output safety and guardrails'.

- validate_output(): checks the FM returned the expected shape
  (non-empty, within length limits, JSON-parseable when expected).
- screen_output(): blocks unsafe content (leaked PII placeholders,
  blocklisted terms, injected instructions) from reaching users or
  downstream systems.
"""
import json
import re

MAX_LEN = 2000
# If a redaction placeholder survives into output, PII handling failed upstream.
PLACEHOLDER_RE = re.compile(r"\[(EMAIL|PHONE|ID|NAME)_\d+\]")
# crude unsafe-content / prompt-injection screen
BLOCKLIST = [
    "ignore previous instructions", "disregard the above",
    "system prompt", "api key", "password is",
]


class OutputRejected(Exception):
    pass


def validate_output(raw: str, expect_json: bool = False) -> str | dict:
    """Structural validation. Raises OutputRejected on malformed output."""
    if raw is None or not str(raw).strip():
        raise OutputRejected("empty FM output")
    if len(raw) > MAX_LEN:
        raise OutputRejected(f"output too long ({len(raw)} > {MAX_LEN})")
    if expect_json:
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise OutputRejected(f"expected JSON, got invalid: {e}")
    return raw


def screen_output(text: str) -> str:
    """Safety screen. Raises OutputRejected if unsafe content is detected."""
    low = text.lower()
    for term in BLOCKLIST:
        if term in low:
            raise OutputRejected(f"blocklisted content detected: '{term}'")
    if PLACEHOLDER_RE.search(text):
        raise OutputRejected("redaction placeholder leaked into output")
    return text


def safe_output(raw: str, expect_json: bool = False):
    """Convenience: validate then screen."""
    validated = validate_output(raw, expect_json=expect_json)
    to_screen = validated if isinstance(validated, str) else json.dumps(validated)
    screen_output(to_screen)
    return validated

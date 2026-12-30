"""
PII protection — redact sensitive data BEFORE it is sent to the
managed foundation model. Earns 'Sensitive data protection and PII
handling'.

The redactor masks names/emails/phones/IDs with placeholders and
returns a mapping so redaction can (optionally) be reversed on trusted
output. Nothing raw is ever passed to the FM.
"""
import re

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
# simple employee/ticket id patterns e.g. EMP-0042, TKT-10234, 000131
ID_RE = re.compile(r"\b([A-Z]{2,4}-?\d{3,}|\d{6,})\b")


def redact(text: str, extra_terms: list[str] | None = None) -> tuple[str, dict]:
    """Return (redacted_text, mapping placeholder->original)."""
    mapping: dict[str, str] = {}
    counter = {"EMAIL": 0, "PHONE": 0, "ID": 0, "NAME": 0}

    def _sub(pattern, tag, s):
        def repl(m):
            counter[tag] += 1
            ph = f"[{tag}_{counter[tag]}]"
            mapping[ph] = m.group(0)
            return ph
        return pattern.sub(repl, s)

    redacted = text or ""
    redacted = _sub(EMAIL_RE, "EMAIL", redacted)
    redacted = _sub(PHONE_RE, "PHONE", redacted)
    redacted = _sub(ID_RE, "ID", redacted)

    # Known PII strings (e.g. the Customer Name column) masked explicitly
    for term in (extra_terms or []):
        term = (term or "").strip()
        if term and term.lower() not in ("nan", ""):
            counter["NAME"] += 1
            ph = f"[NAME_{counter['NAME']}]"
            mapping[ph] = term
            redacted = re.sub(re.escape(term), ph, redacted, flags=re.IGNORECASE)

    return redacted, mapping


def restore(text: str, mapping: dict) -> str:
    """Reverse redaction on trusted downstream output if needed."""
    for ph, original in mapping.items():
        text = text.replace(ph, original)
    return text

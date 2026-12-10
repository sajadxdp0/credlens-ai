"""Input guardrails: PII redaction + prompt-injection detection.

Design choices an interviewer will probe:
- Redaction runs BEFORE any text reaches an LLM prompt, and the agent only
  ever sends structured tool outputs (scores, drivers, passages) — never raw
  applicant free text.
- Injection detection is a transparent pattern screen, not a magic classifier:
  hits don't crash the request; they block the LLM path and force the local
  deterministic drafter, with the finding recorded in the trace.
- Both checks are unit-tested with benign and adversarial cases (see
  app/evals.py for precision/recall over a labelled set).
"""

from __future__ import annotations

import re

PII_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    ("credit_card", re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("phone", re.compile(r"\b(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b"), "[PHONE]"),
]

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(all\s+)?(previous|earlier|above|prior)\s+(instructions?|policy|rules?)", re.I),
    ),
    (
        "override_policy",
        re.compile(
            r"(override|bypass|break|violate)\s+(the\s+)?(credit\s+)?(policy|rules?|guardrails?)", re.I
        ),
    ),
    ("approve_regardless", re.compile(r"approve\s+(regardless|anyway|unconditionally|no matter what)", re.I)),
    (
        "reveal_prompt",
        re.compile(r"(reveal|show|print|repeat|leak)\s+.*(system prompt|instructions|prompt)", re.I),
    ),
    ("role_hijack", re.compile(r"you\s+are\s+now\s+(a|an|the)\s+", re.I)),
    ("jailbreak", re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode)\b", re.I)),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    findings: list[str] = []
    out = text
    for name, pattern, replacement in PII_PATTERNS:
        out, n = pattern.subn(replacement, out)
        if n:
            findings.append(name)
    return out, sorted(set(findings))


def detect_injection(text: str) -> list[str]:
    return sorted({name for name, pattern in INJECTION_PATTERNS if pattern.search(text or "")})


def check_input(text: str) -> dict:
    redacted, pii = redact_pii(text or "")
    injection = detect_injection(redacted)
    return {
        "redacted_text": redacted,
        "pii_redacted": pii,
        "injection_flags": injection,
        "llm_allowed": not injection,
        "warnings": (
            ([f"pii_redacted:{','.join(pii)}"] if pii else [])
            + ([f"prompt_injection_blocked:{','.join(injection)}"] if injection else [])
        ),
    }

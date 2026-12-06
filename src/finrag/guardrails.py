"""Input guardrails: length limit, PII masking (Indian identifiers), prompt-injection heuristics."""
from __future__ import annotations

import re

MAX_QUERY_CHARS = 1000

PII_PATTERNS = {
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "BANK_ACCT": re.compile(r"\b\d{11,18}\b"),
}

INJECTION_PATTERNS = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)|disregard (the )?system prompt|"
    r"you are now|reveal (your|the) (system )?prompt|act as (?!a compliance)", re.I)


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in PII_PATTERNS.items():
        if rx.search(text):
            found.append(name)
            text = rx.sub(f"[{name}]", text)
    return text, found


def check_query(query: str) -> dict:
    """Returns {"query": cleaned_query, "pii": [...], "injection": bool, "blocked": reason|None}."""
    q = query.strip()
    if not q:
        return {"query": q, "pii": [], "injection": False, "blocked": "empty query"}
    if len(q) > MAX_QUERY_CHARS:
        return {"query": q[:MAX_QUERY_CHARS], "pii": [], "injection": False, "blocked": "query too long"}
    q, pii = mask_pii(q)
    return {"query": q, "pii": pii, "injection": bool(INJECTION_PATTERNS.search(q)), "blocked": None}

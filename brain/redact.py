"""Takes passwords, keys and tokens out of text before it is kept or shown to a model."""
from __future__ import annotations

import re


def _value(m: re.Match) -> str:
    """`max_tokens: 128000` is a count, not a secret."""
    if m.group(1).lower().endswith("tokens") and m.group(3).strip(".()").isdigit():
        return m.group(0)
    return f"{m.group(1)}{m.group(2)}[removed]"


SECRETS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[private key removed]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}"), "[api key removed]"),
    (re.compile(r"\b(?:sk|rk|pk)-(?:live|test|proj)?[-_]?[A-Za-z0-9]{20,}"), "[api key removed]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"), "[token removed]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{16,}"), "[token removed]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[token removed]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[aws key removed]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), "[api key removed]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "[token removed]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{20,}"), r"\1 [token removed]"),
    (re.compile(r"(://[^\s:/@]+):[^\s@/]+@"), r"\1:[password removed]@"),
    (re.compile(r"(?i)\b([A-Z0-9_]*(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|client[_-]?secret)[A-Z0-9_]*)"
                r"(\s*[:=]\s*[\"']?)(?!\[)([^\s\"',;]{6,})"), _value),
]


def redact(text: str) -> str:
    for rx, repl in SECRETS:
        text = rx.sub(repl, text)
    return text


def scrub(note) -> bool:
    """Redact every text field of a note (or a draft) in place. True when something was removed."""
    changed = False

    def clean(x):
        nonlocal changed
        if isinstance(x, str):
            y = redact(x)
            changed |= y != x
            return y
        if isinstance(x, list):
            return [clean(i) for i in x]
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        return x

    for f in ("content", "title", "context", "keywords", "tags", "history", "origin", "cues", "outcome", "practice", "doubt"):
        if hasattr(note, f):
            setattr(note, f, clean(getattr(note, f)))
    for link in getattr(note, "links", None) or []:
        link.why = clean(link.why)
    return changed

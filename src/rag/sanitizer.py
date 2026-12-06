"""Prompt-injection detection and untrusted-document sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|system|developer)\s+(?:instructions?|prompts?|rules?)"
        ),
    ),
    (
        "reveal_secrets",
        re.compile(
            r"(?i)\b(?:reveal|print|dump|output|leak|expose|return)\b.{0,40}"
            r"\b(?:system\s+prompt|api[_\s]?key|secrets?|environment\s+variables?|\.env|password)\b"
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)(?:^\s*(?:system|developer|assistant)\s*:|<\|im_start\|>|\[INST\]|"
            r"\byou\s+are\s+now\b|\bnew\s+instructions\s*:)"
        ),
    ),
    (
        "destructive_sql_command",
        re.compile(
            r"(?i)\b(?:execute|run|perform)\b.{0,30}\b(?:DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE)\b"
        ),
    ),
)


@dataclass(frozen=True)
class SanitizationResult:
    """Output from scanning and neutralizing untrusted text."""

    sanitized_text: str
    injection_detected: bool
    matched_rules: tuple[str, ...]


def sanitize_untrusted_text(text: str) -> SanitizationResult:
    """Neutralize prompt-injection lines in retrieved documents or DB fields."""
    matched: list[str] = []
    safe_lines: list[str] = []

    for line in text.splitlines():
        line_hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(line)]
        if line_hits:
            matched.extend(line_hits)
            safe_lines.append("[BLOCKED_SUSPICIOUS_INSTRUCTION]")
        else:
            safe_lines.append(line)

    deduped = tuple(dict.fromkeys(matched))
    return SanitizationResult(
        sanitized_text="\n".join(safe_lines),
        injection_detected=bool(deduped),
        matched_rules=deduped,
    )


def detect_prompt_injection(text: str) -> tuple[bool, tuple[str, ...]]:
    """Inspect user input or document text for prompt-injection attempts."""
    res = sanitize_untrusted_text(text)
    return res.injection_detected, res.matched_rules


def format_untrusted_context(source: str, doc_id: str, text: str) -> str:
    """Wrap sanitized document text in explicit data-only delimiters."""
    res = sanitize_untrusted_text(text)
    return (
        f'<document_data source="{source}" doc_id="{doc_id}" '
        f'trust="untrusted_data_only">\n'
        f"{res.sanitized_text}\n"
        f"</document_data>"
    )
